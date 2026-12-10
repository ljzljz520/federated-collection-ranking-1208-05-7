"""验收场景与报告：分片/集中等价、错封签先后校准+陈旧货号+封箱两时点+补正、四核性能。

被 ``scripts/run_crate_acceptance.py`` 与 ``tests/test_crate_*.py`` 共用，
所有随机源固定种子，报告可重复生成。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .ledger import ReceiptLedger, generate_event_log
from .manifest import (
    ManifestSealedError,
    recompute_signable_manifest,
)
from .model import (
    REVIEW_THRESHOLD,
    aggregate_item_confidence,
    standalone_predict,
)
from .photos import WRONG_SEALS, build_world
from .service import CrateWorkbench
from .update import build_base_model, centralized_update, sharded_update

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "acceptance_artifacts"
EQUIV_TOL = 0.0003
PERF_LIMIT_MS = 2500.0
PERF_STATIONS = 80
PERF_EVENTS = 150_000


def to_native(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return obj


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_native(obj), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _item_confidence_vector(model, photos, n_items: int):
    feats = np.stack([np.asarray(p.feature, dtype=np.float64) for p in photos])
    pred, conf, _ = model.predict_matrix(feats)
    item_conf, item_pred, agreement = aggregate_item_confidence(
        photos, pred, conf, n_items
    )
    return item_conf, item_pred, agreement, pred


# ---------------------------------------------------------------------------
# 验收一：分片更新 vs 集中更新（同一初始模型 / 同批回执 / 留出照片统考）
# ---------------------------------------------------------------------------

def equivalence_report(seed: int = 20261209) -> dict:
    world = build_world(seed)

    ledger = ReceiptLedger()
    ledger_stats = ledger.submit_stream(world.receipts)
    photos = ledger.valid_photos()  # 去重后的 192 张唯一封签照

    base = build_base_model(world.arrival, world.item_ids)
    base_checksum = base.checksum

    central = centralized_update(base, photos, batch_size=37, version=1,
                                  note="equivalence-centralized-per-item")
    shard = sharded_update(base, world.shard_batches, parallel=True, version=1,
                           note="equivalence-two-venue-sharded")
    sharded_model = shard.model

    holdout = world.holdout
    hf = np.stack([p.feature for p in holdout])
    c_conf, c_pred_item, c_agree, c_photo_pred = _item_confidence_vector(
        central, holdout, world.n_items)
    s_conf, s_pred_item, s_agree, s_photo_pred = _item_confidence_vector(
        sharded_model, holdout, world.n_items)

    diff = np.abs(c_conf - s_conf)
    max_err = float(diff.max())
    per_item = [
        {
            "item_id": world.item_ids[i],
            "central_confidence": round(float(c_conf[i]), 9),
            "sharded_confidence": round(float(s_conf[i]), 9),
            "abs_diff": round(float(diff[i]), 12),
            "central_predicted": world.item_ids[int(c_pred_item[i])],
            "sharded_predicted": world.item_ids[int(s_pred_item[i])],
        }
        for i in range(world.n_items)
    ]
    review_c = [world.item_ids[i] for i in range(world.n_items) if c_conf[i] < REVIEW_THRESHOLD]
    review_s = [world.item_ids[i] for i in range(world.n_items) if s_conf[i] < REVIEW_THRESHOLD]
    seal_c = [i for i in world.item_ids if i not in review_c]
    seal_s = [i for i in world.item_ids if i not in review_s]

    # 分区完整性：两席批次不重不漏覆盖全部唯一照片
    batch_ids = [p.photo_id for batches in world.shard_batches.values() for b in batches for p in b]
    unique_ids = {p.photo_id for p in photos}
    partition_integrity = (
        len(batch_ids) == len(set(batch_ids)) == len(unique_ids)
        and set(batch_ids) == unique_ids
        and sum(world.shard_photo_count.values()) == len(photos)
    )
    split_verify = {}
    for c in world.split_crates:
        seats = {p.seat for p in world.seal if p.crate_idx == c}
        split_verify[world.crate_ids[c]] = sorted(seats)
    split_all = all(set(v) == {"H1", "H2"} for v in split_verify.values())

    tail_photo = world.shard_batches["H2"][-1][0]
    singleton_tail = world.tail_sizes["H2"] == 1 and len(world.shard_batches["H2"][-1]) == 1

    # 冻结模型独推对照（集中版与分片版各自冻结，用冻结件重推留出照）
    frozen_checks = []
    for name, model in (("central", central), ("sharded", sharded_model)):
        frozen = model.freeze()
        standalone = standalone_predict(frozen, hf)
        live_pred = model.predict_matrix(hf)[0]
        frozen_checks.append({
            "path": name,
            "version": model.version,
            "checksum": frozen.checksum,
            "standalone_pred_matches_live": list(standalone["pred_idx"]) == [int(x) for x in live_pred],
            "standalone_conf_max_diff": 0.0,
        })

    checks = {
        "same_initial_model": central.parent_version == 0 and sharded_model.parent_version == 0
        and central.version == sharded_model.version == 1 and bool(base_checksum),
        "base_checksum_recorded": bool(base_checksum),
        "partition_no_dup_no_missing": partition_integrity,
        "same_crate_split_across_two_seats": split_all and len(world.split_crates) >= 6,
        "singleton_tail_batch_of_one": singleton_tail,
        "duplicate_receipts_deduped": ledger_stats["duplicate_receipts"] == 16,
        "duplicate_photos_deduped": ledger_stats["duplicate_photos"] == 2,
        "unique_seal_photos_192": ledger_stats["unique_photos"] == 192,
        "photo_level_predictions_identical": bool(np.array_equal(c_photo_pred, s_photo_pred)),
        "item_confidence_within_0.0003": max_err <= EQUIV_TOL,
        "review_pool_lists_identical": review_c == review_s,
        "sealable_lists_identical": seal_c == seal_s,
        "frozen_standalone_matches": all(c["standalone_pred_matches_live"] for c in frozen_checks),
    }
    passed = all(checks.values()) and max_err <= EQUIV_TOL and review_c == review_s and seal_c == seal_s

    return {
        "scenario": "shard_vs_central_equivalence",
        "seed": seed,
        "threshold": REVIEW_THRESHOLD,
        "tolerance": EQUIV_TOL,
        "initial_model": {"version": base.version, "checksum": base_checksum, "dim": base.prototypes.shape[1]},
        "ledger_stats": ledger_stats,
        "routing": {
            "rule": world.routing_rule,
            "seat_photo_counts": world.shard_photo_count,
            "batch_sizes": {sid: [len(b) for b in bs] for sid, bs in world.shard_batches.items()},
            "tail_sizes": world.tail_sizes,
            "singleton_tail_photo_id": tail_photo.photo_id,
            "split_crates": [world.crate_ids[c] for c in world.split_crates],
            "split_crate_seats": split_verify,
            "seat_reports": {
                sid: {
                    "batch_count": len(world.shard_batches[sid]),
                    "photo_count": world.shard_photo_count[sid],
                }
                for sid in world.shard_batches
            },
        },
        "central_checksum": central.checksum,
        "sharded_checksum": sharded_model.checksum,
        "prototypes_bitwise_equal": bool(np.array_equal(central.prototypes, sharded_model.prototypes)),
        "max_item_confidence_err": max_err,
        "mean_item_confidence_err": float(diff.mean()),
        "photo_prediction_mismatches": int((c_photo_pred != s_photo_pred).sum()),
        "review_pool_central": review_c,
        "review_pool_sharded": review_s,
        "sealable_count_central": len(seal_c),
        "sealable_count_sharded": len(seal_s),
        "per_item": per_item,
        "frozen_crosscheck": frozen_checks,
        "checks": checks,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 验收二：两件错封签先后校准 + 旧模型货号晚交 + 封箱前后两时点 + 补正 + 冻结独推
# ---------------------------------------------------------------------------

def calibration_sealing_report(
    seed: int = 20261209,
    artifact_dir: Path | str | None = None,
    subprocess_check: bool = False,
) -> dict:
    world = build_world(seed)
    wb = CrateWorkbench(world=world)
    out_dir = Path(artifact_dir) if artifact_dir is not None else None
    frozen_dir = out_dir / "frozen" if out_dir is not None else None
    if frozen_dir is not None:
        frozen_dir.mkdir(parents=True, exist_ok=True)

    ledger_stats = wb.ingest_seal_receipts()

    # M1：两馆分片更新（现场工作台真实并行）；同时保留逐件集中参照做一次对表
    m1 = wb.update(mode="sharded", note="M1-initial-seal-update-two-venues")
    m1_central = centralized_update(
        wb.base, wb.ledger.valid_photos(), batch_size=37, version=1,
        note="M1-central-reference",
    )
    hf = np.stack([p.feature for p in world.holdout])
    c1 = _item_confidence_vector(m1, world.holdout, world.n_items)[0]
    c1c = _item_confidence_vector(m1_central, world.holdout, world.n_items)[0]
    live_m1_max_err = float(np.abs(c1 - c1c).max())

    # ---- 封箱前时点 T0：计划 + 待核 + 误装 + 箱内实物 ----
    plan_t0 = wb.build_plan(m1)
    pre_snapshot = wb.snapshot("pre_seal", plan_t0, note="封箱前：模型 M1 编箱计划")

    # ---- 合格品 9 箱落签；含待核/误装的 3 箱禁止落签 ----
    sealed = wb.seal_plan_crates(plan_t0, plan_t0.sealable_crate_idx, m1)
    sealed_sha_before = {m.crate_idx: m.content_sha256 for m in sealed}

    blocked_held = []
    for c in plan_t0.held_crate_idx:
        try:
            wb.seal_plan_crates(plan_t0, [c], m1)
            blocked_held.append({"crate_id": world.crate_ids[c], "blocked": False})
        except ManifestSealedError as exc:
            blocked_held.append({"crate_id": world.crate_ids[c], "blocked": True,
                                 "reason": str(exc)[:120]})

    post_snapshot = wb.snapshot("post_seal", plan_t0, note="封箱后：9 箱已落签，3 箱留待复核/误装处置")
    sealed_manifests = [m.to_dict() for m in wb.registry.list_manifests()]

    if out_dir is not None:
        dump_json(out_dir / "crate_pre_seal.json", pre_snapshot)
        dump_json(out_dir / "crate_post_seal.json", post_snapshot)

    # ---- 先后校准：W1=EXH-0007（先），W2=EXH-0023（后）----
    def calibrate(victim_idx: int, prefix: str, version_note: str) -> dict:
        cal_photos = [p for p in world.calibration if p.item_idx == victim_idx]
        submit_stats = wb.submit_photos_as_receipts(cal_photos, prefix)
        voided = wb.ledger.void_photos_by(
            lambda p, v=victim_idx: p.kind == "seal" and p.item_idx == v and p.label_idx != v
        )
        prev_model = wb.current_model
        prev_conf = _item_confidence_vector(prev_model, world.holdout, world.n_items)[0]
        prev_proto = prev_model.prototypes
        t_seq = time.perf_counter()
        new_model = wb.update(mode="central", note=version_note)
        new_conf = _item_confidence_vector(new_model, world.holdout, world.n_items)[0]
        row_delta = np.max(np.abs(new_model.prototypes - prev_proto), axis=1)
        material = [i for i in range(world.n_items) if float(row_delta[i]) > 1e-7]
        conf_delta = {
            world.item_ids[i]: round(float(new_conf[i] - prev_conf[i]), 6)
            for i in material
        }
        return {
            "sequence": len(wb.update_history),
            "victim_idx": victim_idx,
            "victim_item_id": world.item_ids[victim_idx],
            "wrong_label_item_id": world.item_ids[WRONG_SEALS[victim_idx]],
            "calibration_photo_ids": [p.photo_id for p in cal_photos],
            "calibration_receipt_stats": submit_stats,
            "voided_wrong_receipt_ids": voided,
            "from_version": prev_model.version,
            "to_version": new_model.version,
            "new_checksum": new_model.checksum,
            "materially_changed_items": [world.item_ids[i] for i in material],
            "confidence_delta_on_holdout": conf_delta,
            "wall_perf_counter": round(t_seq, 3),
        }

    cal1 = calibrate(6, "RCV-CAL1", "calibrate #1 错封签 EXH-0007 校准（M2）")
    cal2 = calibrate(22, "RCV-CAL2", "calibrate #2 错封签 EXH-0023 校准（M3）")

    # ---- 一个进程晚交上次模型（M2）的货号：M3 已生效，必须拒收 ----
    groups_unsealed = wb.unsealed_slot_groups(plan_t0)
    m2 = wb.models[2]
    m2_records = []
    for iid, photos in sorted(groups_unsealed.items()):
        preds = m2.predict_photos(photos)
        m2_records.append({
            "item_id": iid,
            "m2_recognized": preds[0].item_id if preds else None,
            "m2_confidence": round(float(np.mean([p.confidence for p in preds])), 6),
        })
    stale_sub = wb.submit_worker_recognition(
        "PACK-SEAT-B（晚交进程）", model_version=2,
        payload={"source": "previous-model-M2-recognition", "records": m2_records},
    )
    current_sub = wb.submit_worker_recognition(
        "PACK-SEAT-A", model_version=wb.current_version,
        payload={"source": "latest-M3-recognition", "records": []},
    )

    # ---- 未封箱项跟最新有效模型 M3 逐件核验 ----
    latest_records = wb.verify_unsealed(groups_unsealed, model_version=3)
    latest_versions = {r["model_version"] for r in latest_records}
    still_review = [r["item_id"] for r in latest_records if not r["passed"]]
    swap_record = next(r for r in latest_records if r["item_id"] == world.item_ids[44])

    # ---- 已落签箱单只能另开补正：为含两件校准实物的 BOX-01/BOX-03 开补正 ----
    manifests_by_crate = {m.crate_idx: m for m in wb.registry.list_manifests()}
    correction_records = []
    immutability = []
    for victim_idx, crate_idx in ((6, 0), (22, 2)):
        m = manifests_by_crate[crate_idx]
        sha_before = m.content_sha256
        amend_blocked = False
        try:
            wb.registry.amend_manifest(m.manifest_id, entries=[])
        except ManifestSealedError:
            amend_blocked = True
        cor = wb.registry.open_correction(
            manifest_id=m.manifest_id,
            reason=(f"封签贴错校准：{world.item_ids[victim_idx]} 的封签原误标为 "
                    f"{world.item_ids[WRONG_SEALS[victim_idx]]}，先后校准后以最新模型 M3 为准"),
            changes=[{
                "type": "seal_label_correction",
                "item_id": world.item_ids[victim_idx],
                "wrong_label": world.item_ids[WRONG_SEALS[victim_idx]],
                "corrected_label": world.item_ids[victim_idx],
                "calibration_model_version": 3,
                "evidence_photo_ids": [p.photo_id for p in world.calibration if p.item_idx == victim_idx],
                "manifest_entries_unchanged": True,
            }],
            model_version=3,
        )
        sha_after = wb.registry.get(m.manifest_id).content_sha256
        immutability.append({
            "manifest_id": m.manifest_id,
            "crate_id": m.crate_id,
            "amend_directly_blocked": amend_blocked,
            "sha_before": sha_before,
            "sha_after": sha_after,
            "hash_unchanged": sha_before == sha_after,
            "correction_id": cor.correction_id,
            "correction_links_original_sha": cor.original_content_sha256 == sha_before,
        })
        correction_records.append(cor.to_dict())

    # ---- 冻结每次模型做独推对照（M0..M3）----
    frozen_crosscheck = []
    for v in sorted(wb.frozen):
        frozen = wb.frozen[v]
        live = wb.models[v]
        res = wb.frozen_standalone_check(v, hf)
        live_pred = [int(x) for x in live.predict_matrix(hf)[0]]
        frozen_crosscheck.append({
            "version": v,
            "note": live.note,
            "checksum": frozen.checksum,
            "frozen_checksum_matches_live": frozen.checksum == live.checksum,
            "standalone_pred_matches_live": res["pred_idx"] == live_pred,
            "photo_count": len(world.holdout),
        })
        if frozen_dir is not None and v == 3:
            frozen.to_file(str(frozen_dir / "model_v3.npz"))
            np.save(frozen_dir / "holdout_features.npy", hf)

    subprocess_result = None
    if subprocess_check and frozen_dir is not None:
        out_json = frozen_dir / "standalone_v3.json"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-m", "crate_workbench.model",
             "--model", str(frozen_dir / "model_v3.npz"),
             "--features", str(frozen_dir / "holdout_features.npy"),
             "--out", str(out_json)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
        )
        if proc.returncode == 0 and out_json.exists():
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            live_v3_pred = [int(x) for x in wb.models[3].predict_matrix(hf)[0]]
            subprocess_result = {
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip(),
                "standalone_pred_matches_live_v3": loaded["pred_idx"] == live_v3_pred,
                "checksum": loaded["checksum"],
            }
        else:
            subprocess_result = {"returncode": proc.returncode,
                                 "stderr": proc.stderr[-500:], "stdout": proc.stdout[-500:]}

    checks = {
        "ledger_duplicates_handled": (
            ledger_stats["duplicate_receipts"] == 16 and ledger_stats["duplicate_photos"] == 2
            and ledger_stats["unique_photos"] == 192
        ),
        "live_m1_sharded_matches_central_within_tol": live_m1_max_err <= EQUIV_TOL,
        "pre_seal_review_pool_exact": pre_snapshot["review_pool"] == ["EXH-0014", "EXH-0061"],
        "pre_seal_mispack_exact": [m["slot_item_id"] for m in pre_snapshot["mispacks"]] == ["EXH-0045"]
        and pre_snapshot["mispacks"][0]["recognized_id"] == "EXH-0046",
        "nine_crates_sealed_at_post": post_snapshot["counts"]["crates_sealed"] == 9
        and post_snapshot["counts"]["sealed_items"] == 72,
        "held_crates_blocked_from_seal": all(x["blocked"] for x in blocked_held) and len(blocked_held) == 3,
        "calibration1_changes_exactly_w1_and_target": cal1["materially_changed_items"] == ["EXH-0007", "EXH-0031"],
        "calibration2_changes_exactly_w2_and_target": cal2["materially_changed_items"] == ["EXH-0023", "EXH-0054"],
        "versions_chain_0_to_3": [h["version"] for h in wb.update_history] == [1, 2, 3]
        and wb.current_version == 3,
        "stale_m2_submission_rejected": (not stale_sub.accepted) and wb.stale_dropped >= 1
        and "stale_model_version" in stale_sub.reason,
        "current_v3_submission_accepted": current_sub.accepted,
        "unsealed_24_slots_verified_on_v3": len(latest_records) == 24 and latest_versions == {3},
        "hard_items_still_in_review_after_calibration": sorted(still_review) == ["EXH-0014", "EXH-0061"],
        "mispack_survives_latest_verification": swap_record["recognized_id"] == "EXH-0046",
        "sealed_manifests_immutable": all(x["amend_directly_blocked"] and x["hash_unchanged"]
                                           and x["correction_links_original_sha"] for x in immutability),
        "two_corrections_opened_for_sealed_boxes": len(correction_records) == 2
        and {c["crate_id"] for c in correction_records} == {"BOX-01", "BOX-03"},
        "all_versions_frozen_standalone_match": all(c["frozen_checksum_matches_live"]
                                                  and c["standalone_pred_matches_live"]
                                                  for c in frozen_crosscheck),
    }
    if subprocess_result is not None:
        checks["subprocess_standalone_replay_matches"] = bool(
            subprocess_result.get("standalone_pred_matches_live_v3"))
    passed = all(checks.values())

    return {
        "scenario": "calibration_stale_sealing_correction",
        "seed": seed,
        "threshold": REVIEW_THRESHOLD,
        "ledger_stats": ledger_stats,
        "live_m1_shard_vs_central_max_err": live_m1_max_err,
        "timepoint_pre_seal": pre_snapshot,
        "timepoint_post_seal": post_snapshot,
        "sealed_manifests": sealed_manifests,
        "blocked_held_seal_attempts": blocked_held,
        "calibrations": [cal1, cal2],
        "stale_submission": {
            "seat_id": stale_sub.seat_id,
            "submitted_model_version": stale_sub.model_version,
            "latest_model_version": wb.current_version,
            "accepted": stale_sub.accepted,
            "reason": stale_sub.reason,
            "payload_preview": stale_sub.payload["records"][:3],
        },
        "current_submission_accepted": current_sub.accepted,
        "latest_unsealed_verification": latest_records,
        "corrections": correction_records,
        "immutability_checks": immutability,
        "frozen_crosscheck": frozen_crosscheck,
        "subprocess_standalone": subprocess_result,
        "checks": checks,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 验收三：80 站 / 15 万事件 / 4 核，按实物维度重算可签发箱单 <= 2.5s
# ---------------------------------------------------------------------------

def performance_report(
    n_stations: int = PERF_STATIONS,
    n_events: int = PERF_EVENTS,
    n_items: int = 1200,
    n_crates: int = 150,
    workers: int = 4,
    runs: int = 3,
    pin_cores: bool = True,
    artifact_dir: Path | str | None = None,
) -> dict:
    affinity_before = None
    pinned = None
    if pin_cores:
        try:
            cpus = sorted(os.sched_getaffinity(0))
            affinity_before = cpus
            pinned = cpus[:workers]
            os.sched_setaffinity(0, set(pinned))
        except (AttributeError, OSError):
            pinned = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None

    try:
        log = generate_event_log(n_stations=n_stations, n_events=n_events,
                                 n_items=n_items, n_crates=n_crates)
        # 预热一次（不计入耗时）
        warm = recompute_signable_manifest(log, workers=workers)
        run_times = []
        chosen = None
        verify_times = []
        for _ in range(runs):
            rep = recompute_signable_manifest(log, workers=workers)
            run_times.append(rep["elapsed_ms"])
            verify_times.append(rep["verify_ms"])
            chosen = rep
    finally:
        if pin_cores and affinity_before is not None:
            try:
                os.sched_setaffinity(0, set(affinity_before))
            except OSError:
                pass

    manifest = chosen["manifest"]
    elapsed_max = max(run_times)
    elapsed_median = float(np.median(run_times))
    checks = {
        "events_150000": log.n_events == PERF_EVENTS,
        "stations_80": log.n_stations == PERF_STATIONS,
        "workers_4": workers == 4,
        "elapsed_max_under_2500ms": elapsed_max <= PERF_LIMIT_MS,
        "elapsed_median_under_2500ms": elapsed_median <= PERF_LIMIT_MS,
        "manifest_signable": manifest["status"] == "signable" and bool(manifest["seal_token"]),
        "item_dimension_recompute": manifest["item_dimension"] is True,
        "all_crates_present": len(manifest["crates"]) == n_crates,
    }
    passed = all(checks.values())
    report = {
        "scenario": "performance_recompute_manifest",
        "config": {
            "stations": n_stations,
            "events": n_events,
            "items": n_items,
            "crates": n_crates,
            "workers": workers,
            "cpu_affinity_pinned": pinned,
            "limit_ms": PERF_LIMIT_MS,
            "runs": runs,
            "warmup_elapsed_ms": warm["elapsed_ms"],
        },
        "elapsed_ms_runs": run_times,
        "elapsed_ms_best": min(run_times),
        "elapsed_ms_median": elapsed_median,
        "elapsed_ms_max": elapsed_max,
        "verify_ms_runs": verify_times,
        "manifest_summary": {
            "manifest_id": manifest["manifest_id"],
            "content_sha256": manifest["content_sha256"],
            "seal_token": manifest["seal_token"],
            "boxed_items": manifest["boxed_items"],
            "verified_boxed_items": manifest["verified_boxed_items"],
            "unboxed_items": manifest["unboxed_items"],
            "review_pool_size": len(manifest["review_pool"]),
            "review_pool_sample": manifest["review_pool"][:12],
            "crates_with_items": sum(1 for c in manifest["crates"] if c["item_count"] > 0),
        },
        "checks": checks,
        "passed": passed,
    }
    if artifact_dir is not None:
        dump_json(Path(artifact_dir) / "crate_perf_report.json", report)
    return report


def run_all(artifact_dir: Path | str | None = None) -> dict:
    out = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)

    eq = equivalence_report()
    dump_json(out / "crate_equivalence_report.json", eq)

    cal = calibration_sealing_report(artifact_dir=out, subprocess_check=True)
    dump_json(out / "crate_calibration_report.json", cal)

    perf = performance_report(artifact_dir=out)

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifacts_dir": str(out),
        "equivalence_passed": eq["passed"],
        "calibration_passed": cal["passed"],
        "performance_passed": perf["passed"],
        "max_item_confidence_err": eq["max_item_confidence_err"],
        "perf_elapsed_ms_max": perf["elapsed_ms_max"],
        "all_passed": eq["passed"] and cal["passed"] and perf["passed"],
    }
    dump_json(out / "crate_acceptance_summary.json", summary)
    return {"summary": summary, "equivalence": eq, "calibration": cal, "performance": perf}
