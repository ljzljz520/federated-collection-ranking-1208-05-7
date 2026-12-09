"""验收三：四核配置（四席四工作线程 + CPU 亲和），一家馆额外延迟 60ms，
按 18 问/秒压入，完整榜单齐活呈现的 P95 必须低于 210ms。"""
import pytest

from federated_ranking import acceptance
from federated_ranking.data import generate_datasets
from federated_ranking.queries import REPLAY_QUERIES
from federated_ranking.service import FederatedSearchService


@pytest.fixture(scope="module")
def perf_svc():
    s = FederatedSearchService(generate_datasets(), transport_delays_ms={"M4": 60.0})
    yield s
    s.shutdown()


def test_p95_complete_board_under_210ms(perf_svc):
    report = acceptance.perf_scenario(perf_svc, REPLAY_QUERIES, qps=18, duration_s=12, warmup=18)
    assert report["all_completed"]
    assert report["p95_ms"] < 210.0, report
