"""可重放货照识别模型：确定性特征 + 归一化原型余弦分类 + softmax 置信度。

特征由 ``(种子, 实物序号, 照片序号)`` 派生，同一输入永远得到同一向量；
打分只做归一化行向量的逐元素乘与 float64 归约，归约顺序只取决于矩阵宽度，
与照片如何切批、如何在两个馆席之间分片无关，因此集中更新与分片更新逐件可比。

每次模型落版都生成不可变的 :class:`FrozenModel`（原型矩阵 + 货号表 + 校验和），
验收时用冻结件做独立推理（独推），与在役模型的预测逐项对照。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

MODEL_DIM = 64
MODEL_NAME = "photo-crate-proto-64d-v1"
CONFIDENCE_SCALE = 12.0
REVIEW_THRESHOLD = 0.85
SEED = 20261209


def stable_seed(*parts: Any) -> int:
    """由任意可哈希片段派生稳定的 64 位种子。"""
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def normalize_rows(v: np.ndarray, dtype: type = np.float64) -> np.ndarray:
    v = np.asarray(v, dtype=dtype)
    if v.ndim == 1:
        v = v[None, :]
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norm == 0.0, 1.0, norm)


def item_prototype(item_idx: int, dim: int = MODEL_DIM, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(stable_seed(seed, "prototype", dim, item_idx))
    return normalize_rows(rng.standard_normal(dim))[0]


def photo_feature(
    item_idx: int,
    photo_seq: int,
    noise: float,
    dim: int = MODEL_DIM,
    seed: int = SEED,
) -> np.ndarray:
    """生成一张货照的确定性特征：实物原型 + 受控角噪声后归一化。

    ``noise`` 是扰动向量的期望范数量级（按 ``1/sqrt(dim)`` 缩放到各维），
    因此 noise=0.15 时照片与原型夹角很小，noise>=2.5 时照片近乎噪声。
    """
    rng = np.random.default_rng(stable_seed(seed, "photo", dim, item_idx, photo_seq))
    proto = item_prototype(item_idx, dim, seed)
    eps = rng.standard_normal(dim) * (float(noise) / np.sqrt(dim))
    return normalize_rows(proto + eps)[0]


def checksum_prototypes(prototypes: np.ndarray, item_ids: Iterable[str]) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(prototypes, dtype=np.float64).tobytes())
    h.update("\n".join(item_ids).encode("utf-8"))
    return "sha256:" + h.hexdigest()


@dataclass(frozen=True)
class Prediction:
    photo_id: str
    pred_idx: int
    item_id: str
    confidence: float
    scores: tuple[float, ...] = ()


class PhotoModel:
    """在役原型模型（可变版本号，原型矩阵本身在更新时整体替换）。"""

    def __init__(
        self,
        item_ids: list[str],
        prototypes: np.ndarray,
        version: int = 0,
        scale: float = CONFIDENCE_SCALE,
        parent_version: int | None = None,
        note: str = "",
    ):
        self.item_ids = list(item_ids)
        self.prototypes = normalize_rows(np.asarray(prototypes, dtype=np.float64))
        self.version = version
        self.scale = float(scale)
        self.parent_version = parent_version
        self.note = note
        self.model_name = MODEL_NAME
        self.checksum = checksum_prototypes(self.prototypes, self.item_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def cosine_scores(self, features: np.ndarray) -> np.ndarray:
        """返回 (M, N) 余弦相似度（两侧均已归一化）。"""
        x = normalize_rows(features)
        return np.sum(x[:, None, :] * self.prototypes[None, :, :], axis=2, dtype=np.float64)

    def probs(self, features: np.ndarray) -> np.ndarray:
        logits = self.cosine_scores(features) * self.scale
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict_matrix(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.probs(features)
        pred = np.argmax(p, axis=1).astype(np.int64)
        conf = np.max(p, axis=1)
        return pred, conf, p

    def predict_photos(self, photos: list["PhotoLike"]) -> list[Prediction]:
        if not photos:
            return []
        feats = np.stack([np.asarray(p.feature, dtype=np.float64) for p in photos])
        pred, conf, _ = self.predict_matrix(feats)
        return [
            Prediction(
                photo_id=getattr(p, "photo_id", f"photo-{i}"),
                pred_idx=int(pred[i]),
                item_id=self.item_ids[int(pred[i])],
                confidence=float(conf[i]),
            )
            for i, p in enumerate(photos)
        ]

    def freeze(self) -> "FrozenModel":
        return FrozenModel(
            version=self.version,
            model_name=self.model_name,
            item_ids=list(self.item_ids),
            prototypes=self.prototypes.copy(),
            scale=self.scale,
            checksum=self.checksum,
            parent_version=self.parent_version,
            note=self.note,
        )


@dataclass(frozen=True)
class FrozenModel:
    """冻结模型：序列化后与在役对象彻底脱钩，专供独推对照与签发审计。"""

    version: int
    model_name: str
    item_ids: list[str]
    prototypes: np.ndarray
    scale: float
    checksum: str
    parent_version: int | None = None
    note: str = ""

    def to_npz_bytes(self) -> bytes:
        import io

        buf = io.BytesIO()
        np.savez(
            buf,
            prototypes=np.ascontiguousarray(self.prototypes, dtype=np.float64),
            item_ids=np.array(self.item_ids),
            meta=json.dumps(
                {
                    "version": self.version,
                    "model_name": self.model_name,
                    "scale": self.scale,
                    "checksum": self.checksum,
                    "parent_version": self.parent_version,
                    "note": self.note,
                },
                ensure_ascii=False,
            ),
        )
        return buf.getvalue()

    @classmethod
    def from_npz_bytes(cls, blob: bytes) -> "FrozenModel":
        import io

        z = np.load(io.BytesIO(blob), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        item_ids = [str(x) for x in z["item_ids"].tolist()]
        protos = np.asarray(z["prototypes"], dtype=np.float64)
        fm = cls(
            version=int(meta["version"]),
            model_name=meta["model_name"],
            item_ids=item_ids,
            prototypes=protos,
            scale=float(meta["scale"]),
            checksum=meta["checksum"],
            parent_version=meta.get("parent_version"),
            note=meta.get("note", ""),
        )
        if checksum_prototypes(fm.prototypes, fm.item_ids) != fm.checksum:
            raise ValueError("冻结模型校验和不符，模型件可能被篡改")
        return fm

    def to_file(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.to_npz_bytes())

    @classmethod
    def from_file(cls, path: str) -> "FrozenModel":
        with open(path, "rb") as f:
            return cls.from_npz_bytes(f.read())

    def predict_matrix(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = PhotoModel(self.item_ids, self.prototypes, version=self.version, scale=self.scale)
        pred, conf, _ = m.predict_matrix(features)
        return pred, conf


def standalone_predict(frozen: FrozenModel, features: np.ndarray) -> dict[str, Any]:
    """用冻结件独立推理，返回预测货号、置信度与完整概率（不接触在役服务）。"""
    pred, conf = frozen.predict_matrix(features)
    return {
        "model_version": frozen.version,
        "checksum": frozen.checksum,
        "pred_idx": [int(i) for i in pred],
        "item_ids": [frozen.item_ids[int(i)] for i in pred],
        "confidence": [float(c) for c in conf],
    }


def aggregate_item_confidence(
    photos: list["PhotoLike"],
    pred_idx: np.ndarray,
    conf: np.ndarray,
    n_items: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按实物（真实序号）聚合每张照片的识别结果。

    返回 (item_confidence[n], item_pred[n], item_agreement[n])：
    置信度取该实物全部照片最大类概率的均值；预测货号取多数投票（平票取序号小者）；
    一致性为得票最高预测占比。
    """
    conf_sum = np.zeros(n_items, dtype=np.float64)
    cnt = np.zeros(n_items, dtype=np.int64)
    votes = np.zeros((n_items, n_items), dtype=np.int64)
    for p, pi, c in zip(photos, pred_idx, conf):
        i = int(p.item_idx)
        conf_sum[i] += float(c)
        cnt[i] += 1
        votes[i, int(pi)] += 1
    item_conf = np.divide(conf_sum, np.maximum(cnt, 1), dtype=np.float64)
    item_pred = np.zeros(n_items, dtype=np.int64)
    agreement = np.zeros(n_items, dtype=np.float64)
    for i in range(n_items):
        if cnt[i] == 0:
            item_pred[i] = -1
            continue
        row = votes[i]
        best = int(np.argmax(row))  # 平票时 argmax 取最小序号
        item_pred[i] = best
        agreement[i] = float(row[best] / cnt[i])
    return item_conf, item_pred, agreement


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="冻结模型独推对照 CLI")
    parser.add_argument("--model", required=True, help="FrozenModel npz 路径")
    parser.add_argument("--features", required=True, help="照片特征 npy 路径 (M,D)")
    parser.add_argument("--out", required=True, help="推理结果 JSON 输出路径")
    args = parser.parse_args(argv)
    frozen = FrozenModel.from_file(args.model)
    features = np.load(args.features)
    result = standalone_predict(frozen, features)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"frozen v{frozen.version} {frozen.checksum[:25]}... -> {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli_main())


class PhotoLike:  # 类型提示占位，实际结构在 photos.py
    photo_id: str
    item_idx: int
    feature: np.ndarray
