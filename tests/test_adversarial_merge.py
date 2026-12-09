"""验收一：10 件真榜首 + 10 件落榜品挪进孤零零的末批、各席返回次序全打乱，
最终拼出的五个藏号必须与不分馆的参照基准一模一样，模型分误差 < 0.0001。"""
from federated_ranking import acceptance
from federated_ranking.queries import REPLAY_QUERIES


def test_tail_batch_shrinks_to_one(datasets):
    tails = {mid: len(ds.batches()[-1]) for mid, ds in datasets.items()}
    assert tails["M4"] == 1
    assert min(tails.values()) == 1


def test_adversarial_tail_batch_and_shuffled_returns(service):
    report = acceptance.adversarial_report(service, REPLAY_QUERIES)

    assert len(report["true_top_moved"]) == 10
    assert len(report["losers_moved"]) == 10
    assert sum(len(v) for v in report["moved_by_museum"].values()) == 20
    assert report["tail_sizes_normal"]["M4"] == 1
    assert report["moved_all_in_tail"], "挪动的藏品必须全部落进末批"
    assert report["partition_integrity"], "重分批后必须不重不漏覆盖全部在展藏品"

    assert report["all_ids_match"], report["per_query"]
    assert report["max_score_err"] < 0.0001
    for r in report["per_query"]:
        assert r["ids_match"], r
        assert r["max_score_err"] < 0.0001
        # 本该落榜的藏品不得因进了末批而被抬上榜
        for loser in report["losers_moved"]:
            assert loser not in r["federated_ids"] or loser in r["baseline_ids"]
