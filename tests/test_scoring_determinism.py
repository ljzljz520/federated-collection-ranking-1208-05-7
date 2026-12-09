"""打分必须与分批方式无关（逐位一致），否则联邦榜与参照基准可能因浮点抖动而翻面。"""
import numpy as np

from federated_ranking.model import query_vector, row_scores


def test_query_vector_replayable():
    a = query_vector("宋代青瓷莲花盏")
    b = query_vector("宋代青瓷莲花盏")
    assert np.array_equal(a, b)


def test_chunked_scoring_bitwise_identical(datasets):
    ds = datasets["M1"]
    qv = query_vector("青铜饕餮纹鼎")
    full = row_scores(ds.matrix, qv)
    for bs in (1, 7, 272, 4096, 49999):
        chunked = np.concatenate(
            [row_scores(ds.matrix[i : i + bs], qv) for i in range(0, ds.n_items, bs)]
        )
        assert np.array_equal(full, chunked), f"批大小 {bs} 下打分不一致"
