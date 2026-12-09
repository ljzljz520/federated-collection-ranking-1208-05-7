"""验收二：馆席断线重算 + 撤展。

旧局部高分已上待定榜 → 断线 → 撤展 → 重连重算 → 旧返回迟到被丢弃。
最终榜与导出的入选清单只用本次有效计算；高分撤件立即让位，不等全部馆重跑；
撤展前后两份结果按逐问基准分别封存，并核对最终使用的馆席代次。
"""
import json

import pytest

from federated_ranking import acceptance
from federated_ranking.data import generate_datasets
from federated_ranking.queries import REPLAY_QUERIES
from federated_ranking.service import FederatedSearchService


@pytest.fixture(scope="module")
def svc():
    s = FederatedSearchService(generate_datasets())
    yield s
    s.shutdown()


def test_disconnect_withdraw_recompute(svc, tmp_path):
    rep = acceptance.withdrawal_scenario(svc, REPLAY_QUERIES[0], artifact_dir=tmp_path)
    mid = rep["target_museum"]

    # 撤展前：联邦榜 == 逐问基准，且旧高分榜首已在榜上
    assert rep["pre_board_ids"] == rep["baseline_pre_ids"]
    assert rep["target_item"] in rep["pre_board_ids"]

    # 断线即让位：高分撤件立刻下榜，待定榜不等全部馆重跑仍在出
    assert rep["evicted_immediately"]
    assert rep["board_alive_during_recompute"]

    # 迟到的旧代次返回被丢弃
    assert not rep["stale_accepted"]
    assert rep["stale_dropped"] >= 1

    # 最终榜 == 撤展后的逐问基准，只用本次有效计算
    assert rep["post_board_ids"] == rep["baseline_post_ids"]
    assert rep["target_item"] not in rep["post_board_ids"]
    newcomer = [i for i in rep["post_board_ids"] if i not in rep["pre_board_ids"]]
    assert len(newcomer) == 1, "撤件让出的名额应由下一名补上"

    # 馆席代次：断线馆升到 v2，其余馆仍是 v1（没有全部重跑）
    assert rep["generations"][mid] == 2
    assert all(g == 1 for s, g in rep["generations"].items() if s != mid)
    assert rep["compute_calls"][mid] == 2
    assert all(c == 1 for s, c in rep["compute_calls"].items() if s != mid)

    # 封存的两份结果与逐问基准一致
    pre = json.loads((tmp_path / "sealed_pre_withdrawal.json").read_text())
    post = json.loads((tmp_path / "sealed_post_withdrawal.json").read_text())
    assert [e["item_id"] for e in pre["result"]["selected"]] == pre["baseline_ids"]
    assert [e["item_id"] for e in post["result"]["selected"]] == post["baseline_ids"]
    assert pre["result"]["complete"] and post["result"]["complete"]
    assert pre["baseline_ids"] == rep["baseline_pre_ids"]
    assert post["baseline_ids"] == rep["baseline_post_ids"]
