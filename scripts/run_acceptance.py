#!/usr/bin/env python3
"""一键验收：对抗性末批重排、断线重算撤展、慢馆压测，产物写入 acceptance_artifacts/。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from federated_ranking import acceptance
from federated_ranking.data import generate_datasets
from federated_ranking.queries import REPLAY_QUERIES
from federated_ranking.service import FederatedSearchService

OUT = Path("acceptance_artifacts")


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(f"  已写入 {OUT / name}")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    ok = True

    print("== 验收一：10 真榜首 + 10 落榜品挪进末批，各席返回次序打乱 ==")
    svc = FederatedSearchService(generate_datasets())
    rep = acceptance.adversarial_report(svc, REPLAY_QUERIES)
    dump("adversarial_report.json", rep)
    passed = rep["all_ids_match"] and rep["max_score_err"] < 0.0001
    print(f"  12 问联邦榜 vs 参照基准：藏号全一致={rep['all_ids_match']}，最大分数误差={rep['max_score_err']:.2e}")
    print(f"  末批正常尾量={rep['tail_sizes_normal']}，重排后尾量={rep['repartition_tail_sizes']}")
    ok &= passed
    svc.shutdown()

    print("== 验收二：馆席断线重算 + 撤展（封存撤展前后两份结果）==")
    svc2 = FederatedSearchService(generate_datasets())
    w = acceptance.withdrawal_scenario(svc2, REPLAY_QUERIES[0], artifact_dir=OUT)
    mid = w["target_museum"]
    checks = {
        "撤展前联邦榜==基准": w["pre_board_ids"] == w["baseline_pre_ids"],
        "撤件立即让位": w["evicted_immediately"],
        "重算期间待定榜不等待": w["board_alive_during_recompute"],
        "迟到旧返回被丢弃": (not w["stale_accepted"]) and w["stale_dropped"] >= 1,
        "撤展后联邦榜==基准": w["post_board_ids"] == w["baseline_post_ids"],
        "断线馆代次升到v2": w["generations"][mid] == 2,
        "其余馆未重跑": all(g == 1 for s, g in w["generations"].items() if s != mid)
        and all(c == 1 for s, c in w["compute_calls"].items() if s != mid),
    }
    dump("withdrawal_report.json", {k: v for k, v in w.items() if k not in ("pre_export", "post_export")} | {"checks": checks})
    for k, v in checks.items():
        print(f"  [{'通过' if v else '失败'}] {k}")
    ok &= all(checks.values())
    svc2.shutdown()

    print("== 验收三：四核 + 一馆额外延迟 60ms，18 问/秒，完整榜 P95 < 210ms ==")
    svc3 = FederatedSearchService(generate_datasets(), transport_delays_ms={"M4": 60.0})
    p = acceptance.perf_scenario(svc3, REPLAY_QUERIES, qps=18, duration_s=12, warmup=18)
    dump("perf_report.json", p)
    print(f"  P50={p['p50_ms']:.1f}ms  P95={p['p95_ms']:.1f}ms  最大={p['max_ms']:.1f}ms  完成={p['queries']} 问")
    ok &= p["all_completed"] and p["p95_ms"] < 210.0
    svc3.shutdown()

    print(f"\n总判定：{'全部通过' if ok else '存在失败项'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
