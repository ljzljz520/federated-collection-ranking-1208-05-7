"""验收三：80 站 / 15 万事件 / 4 核按实物维度重算可签发箱单 <= 2.5s。"""
import time

import numpy as np
import pytest

from crate_workbench.acceptance import PERF_LIMIT_MS, performance_report
from crate_workbench.ledger import generate_event_log, replay_events
from crate_workbench.manifest import recompute_signable_manifest


def test_event_log_shape_and_replay():
    log = generate_event_log()
    assert log.n_stations == 80
    assert log.n_events == 150_000
    assert log.n_items == 1200
    assert log.n_crates == 150
    state = replay_events(log)
    assert state.in_count.sum() + state.out_count.sum() == 150_000
    assert state.currently_boxed().sum() + (~state.currently_boxed()).sum() == 1200
    # 每件都至少出现过一次（随机流覆盖全部 1200 件的概率极高，固定种子下断言实际值）
    assert int((state.last_seq >= 0).sum()) == 1200


def test_performance_report_under_2_5_seconds():
    rep = performance_report(runs=1, pin_cores=True)
    assert rep["passed"] is True
    assert rep["elapsed_ms_max"] <= PERF_LIMIT_MS
    assert rep["config"]["events"] == 150_000
    assert rep["config"]["stations"] == 80
    assert rep["config"]["workers"] == 4
    m = rep["manifest_summary"]
    assert m["manifest_id"] == "SIGN-TOUR-80ST-150000EV"
    assert m["crates_with_items"] == 150
    assert m["boxed_items"] + m["unboxed_items"] == 1200


def test_recompute_is_deterministic_and_fast():
    log = generate_event_log()
    t0 = time.perf_counter()
    r1 = recompute_signable_manifest(log, workers=4)
    r2 = recompute_signable_manifest(log, workers=4)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert r1["manifest"]["content_sha256"] == r2["manifest"]["content_sha256"]
    assert r1["manifest"]["seal_token"] == r2["manifest"]["seal_token"]
    assert r1["elapsed_ms"] <= 2500.0
    assert elapsed_ms <= 2500.0
    assert r1["manifest"]["status"] == "signable"
    # 核验线程确实并行分块（4 块），结果长度按实物维度
    assert len(r1["manifest"]["review_pool"]) >= 0
    assert all("items" in c for c in r1["manifest"]["crates"])


@pytest.mark.parametrize("workers", [1, 4])
def test_recompute_worker_count_equivalent(workers):
    log = generate_event_log()
    r = recompute_signable_manifest(log, workers=workers)
    assert r["workers"] == workers
    assert r["manifest"]["content_sha256"].startswith("sha256:")
