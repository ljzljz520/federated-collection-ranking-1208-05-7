"""可重放检索模型：同一查询文本永远得到同一向量，打分与分批方式无关。

row_scores 对每一行独立计算（float32 逐元素乘 + float64 成对归约求和），
归约顺序只取决于行宽（64 维），与批次行数无关，因此任意切批结果逐位一致。
"""
from __future__ import annotations

import hashlib

import numpy as np

MODEL_DIM = 64
MODEL_NAME = "replay-embed-64d-v1"


def query_vector(text: str) -> np.ndarray:
    seed = int.from_bytes(
        hashlib.sha256(f"query::{text}".encode("utf-8")).digest()[:8], "little"
    )
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(MODEL_DIM).astype(np.float32)
    return vec / np.float32(np.linalg.norm(vec))


def row_scores(chunk: np.ndarray, qvec: np.ndarray) -> np.ndarray:
    """chunk: (n, 64) float32 归一化行向量；返回 (n,) float64 余弦分。"""
    return np.sum(chunk * qvec, axis=1, dtype=np.float64)


def topk_pairs(pairs: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """按 (分数降序, 藏号升序) 的全序取前 k，保证结果与到达次序无关。"""
    return sorted(pairs, key=lambda t: (-t[1], t[0]))[:k]
