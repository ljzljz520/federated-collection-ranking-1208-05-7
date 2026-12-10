"""验收一：分片更新与集中更新的等价性契约。"""
import numpy as np
import pytest

from crate_workbench.acceptance import EQUIV_TOL, equivalence_report
from crate_workbench.ledger import ReceiptLedger
from crate_workbench.model import REVIEW_THRESHOLD
from crate_workbench.photos import build_world
from crate_workbench.update import build_base_model, centralized_update, sharded_update


def test_world_adversarial_routing_shape():
    w = build_world()
    assert w.n_items == 96 and w.n_crates == 12
    assert w.shard_photo_count == {"H1": 96, "H2": 96}
    assert [len(b) for b in w.shard_batches["H1"]] == [24, 24, 24, 24]
    assert [len(b) for b in w.shard_batches["H2"]] == [19, 19, 19, 19, 19, 1]
    assert w.tail_sizes["H2"] == 1
    assert len(w.shard_batches["H2"][-1]) == 1
    assert len(w.split_crates) == 12  # 同一箱照片被拆给两个席位
    assert len(w.receipts) == 210
    assert len(w.duplicate_receipt_ids) == 16
    assert len(w.content_retry_photo_ids) == 2


def test_ledger_deduplicates_two_levels():
    w = build_world()
    ledger = ReceiptLedger()
    stats = ledger.submit_stream(w.receipts)
    assert stats["submitted"] == 210
    assert stats["accepted_receipts"] == 192  # 192 首波；16 重复回执 + 2 同图重传均拒收
    assert stats["unique_photos"] == 192
    assert stats["duplicate_receipts"] == 16
    assert stats["duplicate_photos"] == 2
    assert len(ledger.valid_photos()) == 192


def test_equivalence_report_contract():
    rep = equivalence_report()
    assert rep["passed"] is True
    assert rep["max_item_confidence_err"] <= EQUIV_TOL
    assert rep["max_item_confidence_err"] == 0.0  # float64 可加累加 + 同序归约下逐位一致
    assert rep["photo_prediction_mismatches"] == 0
    assert rep["review_pool_central"] == ["EXH-0014", "EXH-0061"]
    assert rep["review_pool_sharded"] == rep["review_pool_central"]
    assert rep["sealable_count_central"] == 94
    assert rep["sealable_count_sharded"] == 94
    for name, ok in rep["checks"].items():
        assert ok is True, f"检查项失败: {name}"
    for row in rep["per_item"]:
        assert row["abs_diff"] <= EQUIV_TOL


def test_serial_and_parallel_shard_match_central():
    w = build_world()
    ledger = ReceiptLedger()
    ledger.submit_stream(w.receipts)
    photos = ledger.valid_photos()
    base = build_base_model(w.arrival, w.item_ids)
    central = centralized_update(base, photos, version=1)

    hf = np.stack([p.feature for p in w.holdout])
    c_pred, c_conf, _ = central.predict_matrix(hf)

    for parallel in (True, False):
        shard = sharded_update(base, w.shard_batches, parallel=parallel, version=1).model
        s_pred, s_conf, _ = shard.predict_matrix(hf)
        assert np.array_equal(c_pred, s_pred)
        assert float(np.abs(c_conf - s_conf).max()) <= 0.0003


def test_world_build_is_deterministic():
    a = build_world(seed=20261209)
    b = build_world(seed=20261209)
    fa = np.stack([p.feature for p in a.holdout])
    fb = np.stack([p.feature for p in b.holdout])
    assert np.array_equal(fa, fb)
    assert a.seal[0].content_sha == b.seal[0].content_sha


def test_threshold_constant_matches_contract():
    assert REVIEW_THRESHOLD == 0.85
    assert EQUIV_TOL == 0.0003
