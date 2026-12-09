"""四家馆的示例藏品数据：每馆 5 万件，分批计算，北辰馆尾批只剩 1 条。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import MODEL_DIM

ITEMS_PER_MUSEUM = 50000
DATASET_SEED = 20261209

# (馆席 ID, 馆名, 批大小)；M4: 50000 = 49999 + 1，尾批孤零零只剩 1 条
MUSEUMS = [
    ("M1", "东华博物馆", 4096),
    ("M2", "西泠博物馆", 2048),
    ("M3", "南华博物馆", 6250),
    ("M4", "北辰博物馆", 49999),
]

_DYNASTIES = ["汉代", "唐代", "宋代", "元代", "明代", "清代", "战国", "隋代"]
_CATEGORIES = [
    "青瓷盏", "青铜鼎", "三彩马", "山水画轴", "玉雕佩", "漆耳杯",
    "鎏金佛像", "珐琅彩碗", "玉璧", "拓片册", "缠枝莲纹瓶",
]


@dataclass
class MuseumDataset:
    museum_id: str
    name: str
    batch_size: int
    n_items: int
    item_ids: np.ndarray  # (n,) 形如 "M1-00001"
    titles: list[str]
    matrix: np.ndarray  # (n, 64) float32 归一化
    withdrawn: set[int] = field(default_factory=set)
    version: int = 0
    _active_cache: tuple[int, np.ndarray] | None = None

    def active_seqs(self) -> np.ndarray:
        """未撤展藏品的序号，按 version 缓存。"""
        if self._active_cache is None or self._active_cache[0] != self.version:
            if self.withdrawn:
                seqs = np.fromiter(
                    (s for s in range(self.n_items) if s not in self.withdrawn),
                    dtype=np.int64,
                    count=self.n_items - len(self.withdrawn),
                )
            else:
                seqs = np.arange(self.n_items, dtype=np.int64)
            self._active_cache = (self.version, seqs)
        return self._active_cache[1]

    def withdraw(self, seq: int) -> None:
        self.withdrawn.add(seq)
        self.version += 1

    def batches(self) -> list[np.ndarray]:
        seqs = self.active_seqs()
        return [seqs[i : i + self.batch_size] for i in range(0, len(seqs), self.batch_size)]


def _title(seq: int) -> str:
    return f"{_DYNASTIES[seq % len(_DYNASTIES)]}{_CATEGORIES[seq % len(_CATEGORIES)]}·{seq:05d}"


def generate_museum(
    museum_id: str, name: str, batch_size: int, seed: int, n: int = ITEMS_PER_MUSEUM
) -> MuseumDataset:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, MODEL_DIM)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    item_ids = np.array([f"{museum_id}-{s:05d}" for s in range(n)])
    return MuseumDataset(
        museum_id=museum_id,
        name=name,
        batch_size=batch_size,
        n_items=n,
        item_ids=item_ids,
        titles=[_title(s) for s in range(n)],
        matrix=matrix,
    )


def generate_datasets(seed: int = DATASET_SEED) -> dict[str, MuseumDataset]:
    return {
        mid: generate_museum(mid, name, bs, seed + i + 1)
        for i, (mid, name, bs) in enumerate(MUSEUMS)
    }


def adversarial_repartition(ds: MuseumDataset, moved_seqs: set[int]) -> list[np.ndarray]:
    """对抗性重分批：把指定藏品从原批次剔除，统统挪进孤零零的末批。"""
    moved_seqs = set(moved_seqs) - ds.withdrawn
    active = ds.active_seqs()
    kept = np.array([s for s in active if s not in moved_seqs], dtype=np.int64)
    batches = [kept[i : i + ds.batch_size] for i in range(0, len(kept), ds.batch_size)]
    if moved_seqs:
        batches[-1] = np.concatenate([batches[-1], np.array(sorted(moved_seqs), dtype=np.int64)])
    return batches
