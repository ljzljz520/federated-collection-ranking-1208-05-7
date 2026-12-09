"""验收场景：对抗性末批重排、断线重算撤展、慢馆压测。测试与脚本共用。"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .data import adversarial_repartition
from .queries import REPLAY_QUERIES
from .service import FederatedSearchService

ACCEPTANCE_THRESHOLD = 0.2
SHUFFLE_SEED = 20261209


def select_moved_items(
    service: FederatedSearchService,
    queries: list[str],
    threshold: float = ACCEPTANCE_THRESHOLD,
    n_top: int = 10,
    n_loser: int = 10,
) -> tuple[list[str], list[str], dict[str, set[int]]]:
    """挑 10 件真正的榜首藏品 + 10 件本来就该落榜的藏品（各问基准第 6 名），按馆分组。"""
    true_top: list[str] = []
    losers: list[str] = []
    for q in queries:
        if len(true_top) >= n_top and len(losers) >= n_loser:
            break
        top6 = service.baseline_top5(q, threshold, k=6)
        champion, sixth = top6[0][0], top6[5][0]
        if len(true_top) < n_top and champion not in true_top and champion not in losers:
            true_top.append(champion)
        if len(losers) < n_loser and sixth not in true_top and sixth not in losers:
            losers.append(sixth)
    if len(true_top) != n_top or len(losers) != n_loser:
        raise RuntimeError(f"可重放查询集不足以挑出 {n_top}+{n_loser} 件对抗藏品")
    moved: dict[str, set[int]] = {}
    for item in true_top + losers:
        mid, s = item.split("-")
        moved.setdefault(mid, set()).add(int(s))
    return true_top, losers, moved


def adversarial_report(
    service: FederatedSearchService,
    queries: list[str],
    threshold: float = ACCEPTANCE_THRESHOLD,
    seed: int = SHUFFLE_SEED,
) -> dict:
    """把 10+10 件藏品挪进末批、打乱各席返回次序后，联邦榜必须逐问等于参照基准。"""
    true_top, losers, moved = select_moved_items(service, queries, threshold)
    repartitions = {
        mid: adversarial_repartition(service.datasets[mid], seqs) for mid, seqs in moved.items()
    }

    moved_all_in_tail = True
    partition_integrity = True
    for mid, batches in repartitions.items():
        ds = service.datasets[mid]
        last = set(batches[-1].tolist())
        moved_all_in_tail &= moved[mid] <= last
        allseq = np.concatenate(batches).tolist()
        active = set(ds.active_seqs().tolist())
        partition_integrity &= len(allseq) == len(active) and set(allseq) == active

    per_query = []
    for q in queries:
        baseline = service.baseline_top5(q, threshold)
        sh = int.from_bytes(hashlib.sha256(f"shuffle::{q}".encode()).digest()[:4], "little") ^ seed
        session = service.run_federated_sync(q, threshold, repartitions=repartitions, shuffle_seed=sh)
        fed = session.board
        max_err = max((abs(fs - bs) for (_, fs), (_, bs) in zip(fed, baseline)), default=0.0)
        per_query.append(
            {
                "query": q,
                "baseline_ids": [i for i, _ in baseline],
                "federated_ids": [i for i, _ in fed],
                "ids_match": [i for i, _ in fed] == [i for i, _ in baseline],
                "max_score_err": max_err,
            }
        )
    return {
        "threshold": threshold,
        "seed": seed,
        "true_top_moved": true_top,
        "losers_moved": losers,
        "moved_by_museum": {k: sorted(v) for k, v in moved.items()},
        "moved_all_in_tail": moved_all_in_tail,
        "partition_integrity": partition_integrity,
        "tail_sizes_normal": {mid: len(ds.batches()[-1]) for mid, ds in service.datasets.items()},
        "repartition_tail_sizes": {mid: len(b[-1]) for mid, b in repartitions.items()},
        "per_query": per_query,
        "all_ids_match": all(r["ids_match"] for r in per_query),
        "max_score_err": max(r["max_score_err"] for r in per_query),
    }


def withdrawal_scenario(
    service: FederatedSearchService,
    query: str,
    threshold: float = ACCEPTANCE_THRESHOLD,
    artifact_dir: Path | None = None,
) -> dict:
    """断线重算验收：旧高分先上待定榜 → 断线撤展 → 重算 → 旧返回迟到被丢弃。"""
    qid = service.submit_query(query, threshold)
    s = service.get_session(qid)
    if not s.done_event.wait(10):
        raise TimeoutError("初次联合检索超时")

    baseline_pre = service.baseline_top5(query, threshold)
    pre_export = service.export_selection(qid)
    target_id = pre_export["selected"][0]["item_id"]  # 全局榜首，即将撤展
    mid, seq_s = target_id.split("-")
    seq = int(seq_s)
    stale = copy.deepcopy(s.contrib[mid])  # 旧代次返回，稍后让它迟到

    service.disconnect_seat(mid)
    evicted_immediately = target_id not in [i for i, _ in s.board]
    board_alive_during_recompute = len(s.board) > 0 and not s.done

    service.register_withdrawal(mid, seq)
    service.reconnect_seat(mid)
    if not s.done_event.wait(10):
        raise TimeoutError("断线重算超时")

    stale_accepted = s.submit(mid, stale)  # 旧返回迟到

    baseline_post = service.baseline_top5(query, threshold)
    post_export = service.export_selection(qid)

    if artifact_dir is not None:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "sealed_pre_withdrawal.json").write_text(
            json.dumps(
                {"query": query, "baseline_ids": [i for i, _ in baseline_pre], "result": pre_export},
                ensure_ascii=False, indent=2,
            )
        )
        (artifact_dir / "sealed_post_withdrawal.json").write_text(
            json.dumps(
                {"query": query, "baseline_ids": [i for i, _ in baseline_post], "result": post_export},
                ensure_ascii=False, indent=2,
            )
        )

    return {
        "query": query,
        "threshold": threshold,
        "target_item": target_id,
        "target_museum": mid,
        "baseline_pre_ids": [i for i, _ in baseline_pre],
        "baseline_post_ids": [i for i, _ in baseline_post],
        "pre_board_ids": [e["item_id"] for e in pre_export["selected"]],
        "post_board_ids": [e["item_id"] for e in post_export["selected"]],
        "evicted_immediately": evicted_immediately,
        "board_alive_during_recompute": board_alive_during_recompute,
        "stale_accepted": stale_accepted,
        "stale_dropped": s.stale_dropped[mid],
        "generations": {seat["seat_id"]: seat["generation"] for seat in post_export["seats"]},
        "compute_calls": {sid: seat.compute_calls for sid, seat in service.seats.items()},
        "pre_export": pre_export,
        "post_export": post_export,
    }


def perf_scenario(
    service: FederatedSearchService,
    queries: list[str],
    qps: int = 18,
    duration_s: float = 12.0,
    warmup: int = 18,
) -> dict:
    """四核（四席四工作线程）下按 qps 压入，统计完整榜单齐活的端到端耗时。"""
    try:
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(cpus[:4]))
    except (AttributeError, OSError):
        pass

    n = int(qps * duration_s)
    sessions = []
    start = time.perf_counter()
    for i in range(n):
        target = start + i / qps
        d = target - time.perf_counter()
        if d > 0:
            time.sleep(d)
        qid = service.submit_query(queries[i % len(queries)])
        sessions.append(service.get_session(qid))

    lat_ms = []
    for s in sessions:
        if not s.done_event.wait(10):
            raise TimeoutError(f"查询 {s.query_id} 超时未齐活")
        lat_ms.append((s.done_time - s.submit_time) * 1000.0)

    tail = lat_ms[warmup:]
    return {
        "qps": qps,
        "duration_s": duration_s,
        "queries": n,
        "warmup_dropped": warmup,
        "worker_threads": 4,
        "slow_seat_extra_delay_ms": 60.0,
        "p50_ms": float(np.percentile(tail, 50)),
        "p95_ms": float(np.percentile(tail, 95)),
        "max_ms": float(max(tail)),
        "all_completed": len(lat_ms) == n,
    }
