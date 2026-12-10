"""验收二：两件错封签先后校准、旧模型货号晚交拒收、封箱两时点、补正与冻结独推。"""
import pytest

from crate_workbench.acceptance import calibration_sealing_report
from crate_workbench.manifest import ManifestSealedError
from crate_workbench.photos import WRONG_SEALS, build_world
from crate_workbench.service import CrateWorkbench


def test_full_calibration_sealing_narrative():
    rep = calibration_sealing_report()  # 测试内不跑子进程 CLI
    assert rep["passed"] is True
    for name, ok in rep["checks"].items():
        assert ok is True, f"检查项失败: {name}"

    # 两次校准的行级影响集合严格对应两件错封签及其错标目标
    c1, c2 = rep["calibrations"]
    assert c1["victim_item_id"] == "EXH-0007"
    assert c1["wrong_label_item_id"] == "EXH-0031"
    assert c1["materially_changed_items"] == ["EXH-0007", "EXH-0031"]
    assert c1["to_version"] == 2
    assert c2["victim_item_id"] == "EXH-0023"
    assert c2["wrong_label_item_id"] == "EXH-0054"
    assert c2["materially_changed_items"] == ["EXH-0023", "EXH-0054"]
    assert c2["to_version"] == 3

    # 晚交的是上一版 M2 货号，M3 已生效
    stale = rep["stale_submission"]
    assert stale["submitted_model_version"] == 2
    assert stale["latest_model_version"] == 3
    assert stale["accepted"] is False
    assert "stale_model_version" in stale["reason"]

    pre, post = rep["timepoint_pre_seal"], rep["timepoint_post_seal"]
    assert pre["review_pool"] == ["EXH-0014", "EXH-0061"]
    assert pre["mispacks"][0]["slot_item_id"] == "EXH-0045"
    assert pre["mispacks"][0]["recognized_id"] == "EXH-0046"
    assert pre["counts"]["crates_sealed"] == 0
    assert post["counts"]["crates_sealed"] == 9
    assert post["counts"]["sealed_items"] == 72
    assert [x["blocked"] for x in rep["blocked_held_seal_attempts"]] == [True, True, True]

    # 24 个未封槽位全部按 M3 逐件核验；硬货仍在待核；误装仍被认出
    records = rep["latest_unsealed_verification"]
    assert len(records) == 24
    assert {r["model_version"] for r in records} == {3}
    assert sorted(r["item_id"] for r in records if not r["passed"]) == ["EXH-0014", "EXH-0061"]
    swap = next(r for r in records if r["item_id"] == "EXH-0045")
    assert swap["recognized_id"] == "EXH-0046"

    # 两张补正单挂在 BOX-01/BOX-03 的原箱单上，原哈希不变
    assert len(rep["corrections"]) == 2
    assert {c["crate_id"] for c in rep["corrections"]} == {"BOX-01", "BOX-03"}
    for imm in rep["immutability_checks"]:
        assert imm["amend_directly_blocked"] is True
        assert imm["hash_unchanged"] is True
        assert imm["correction_links_original_sha"] is True

    # M0..M3 每次冻结模型独推与在役模型一致
    assert [c["version"] for c in rep["frozen_crosscheck"]] == [0, 1, 2, 3]
    assert all(c["standalone_pred_matches_live"] and c["frozen_checksum_matches_live"]
               for c in rep["frozen_crosscheck"])


def test_sealed_manifest_direct_amend_always_blocked():
    wb = CrateWorkbench()
    wb.ingest_seal_receipts()
    wb.update(mode="sharded")
    plan = wb.build_plan()
    sealed = wb.seal_plan_crates(plan, [0])
    mid = sealed[0].manifest_id
    sha = wb.registry.get(mid).content_sha256
    with pytest.raises(ManifestSealedError):
        wb.registry.amend_manifest(mid, entries=[{"x": 1}])
    assert wb.registry.get(mid).content_sha256 == sha
    cor = wb.registry.open_correction(mid, reason="测试补正", changes=[{"a": 1}], model_version=1)
    assert cor.original_content_sha256 == sha
    assert cor.manifest_id == mid


def test_stale_guard_accepts_current_and_rejects_old():
    wb = CrateWorkbench()
    wb.ingest_seal_receipts()
    wb.update(mode="central")  # v1
    ok = wb.submit_worker_recognition("seat-A", 1, {"records": []})
    old = wb.submit_worker_recognition("seat-B", 0, {"records": []})
    assert ok.accepted is True
    assert old.accepted is False
    assert wb.stale_dropped == 1
    assert "v0 != latest v1" in old.reason


def test_wrong_seal_constants_target_two_sealed_crates():
    w = build_world()
    assert WRONG_SEALS == {6: 30, 22: 53}
    # 两件被错贴签的实物分别归属 BOX-01 与 BOX-03（首批可封箱）
    assert w.crate_ids[6 // 8] == "BOX-01"
    assert w.crate_ids[22 // 8] == "BOX-03"
