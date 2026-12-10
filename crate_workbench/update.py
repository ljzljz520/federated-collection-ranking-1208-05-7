"""模型更新算子：封签照的逐件特征累加 -> 原型融合。

等价性的关键：更新是**可加累加**。集中版按规范序逐件累加全部照片；
分片版由两个馆席各自按批累加本席分片，协调器把两份 ``(S, n)`` 逐元素相加。
float64 归约顺序差异只在 1e-15 量级，远小于验收容差 0.0003；
任何切批方式（含最后只剩 1 张的尾批）都不改变数学结果。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .model import MODEL_DIM, PhotoModel, normalize_rows
from .photos import Photo

UPDATE_BLEND = 0.6  # 封签照片均值相对初始原型的融合权重


def build_base_model(
    arrival_photos: Sequence[Photo],
    item_ids: list[str],
    dim: int = MODEL_DIM,
    version: int = 0,
) -> PhotoModel:
    """用标好实物号的到站照片逐件均值构建完全一致的初始模型 M0。

    某件没有到站照时回退到确定性种子原型（本世界每件都有 3 张）。
    """
    n = len(item_ids)
    sums = np.zeros((n, dim), dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)
    for p in arrival_photos:
        sums[p.item_idx] += np.asarray(p.feature, dtype=np.float64)
        counts[p.item_idx] += 1
    prototypes = np.zeros((n, dim), dtype=np.float64)
    for i in range(n):
        if counts[i] > 0:
            prototypes[i] = sums[i] / counts[i]
        else:
            from .model import item_prototype

            prototypes[i] = item_prototype(i, dim)
    return PhotoModel(item_ids, normalize_rows(prototypes), version=version,
                       note="base-from-arrival")


def accumulate_photos(photos: Sequence[Photo], n_items: int, dim: int = MODEL_DIM
                      ) -> tuple[np.ndarray, np.ndarray]:
    """规范序逐照片累加（集中更新使用）。"""
    S = np.zeros((n_items, dim), dtype=np.float64)
    n = np.zeros(n_items, dtype=np.int64)
    for p in sorted(photos, key=lambda q: q.photo_id):
        S[p.label_idx] += np.asarray(p.feature, dtype=np.float64)
        n[p.label_idx] += 1
    return S, n


def accumulate_batches(batches: Sequence[Sequence[Photo]], n_items: int,
                      dim: int = MODEL_DIM) -> tuple[np.ndarray, np.ndarray, int]:
    """按批累加：每批先做 float64 行求和，再并入累加器（分片席使用）。"""
    S = np.zeros((n_items, dim), dtype=np.float64)
    n = np.zeros(n_items, dtype=np.int64)
    batch_count = 0
    for batch in batches:
        if not batch:
            continue
        feats = np.stack([np.asarray(p.feature, dtype=np.float64) for p in batch])
        labels = np.array([p.label_idx for p in batch], dtype=np.int64)
        for lab in np.unique(labels):
            rows = feats[labels == lab]
            S[lab] += rows.sum(axis=0, dtype=np.float64)
            n[lab] += int(len(rows))
        batch_count += 1
    return S, n, batch_count


def merge_accumulators(parts: Sequence[tuple[np.ndarray, np.ndarray]]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """合并各馆席的部分累加器：逐元素求和，不依赖席次返回顺序。"""
    S = sum((p[0] for p in parts), start=np.zeros_like(parts[0][0]))
    n = sum((p[1] for p in parts), start=np.zeros_like(parts[0][1]))
    return S, n


def model_from_accumulator(
    base: PhotoModel,
    S: np.ndarray,
    n: np.ndarray,
    blend: float = UPDATE_BLEND,
    version: int | None = None,
    parent_version: int | None = None,
    note: str = "",
) -> PhotoModel:
    """把累加器融合进初始原型，得到更新版模型。

    ``mu_i' = normalize(mu0_i + blend * mean(seal_i))``；
    没有封签证据的货号保持 M0 原型不变。
    """
    dim = base.prototypes.shape[1]
    mean = np.zeros_like(S)
    active = n > 0
    mean[active] = S[active] / n[active, None]
    updated = base.prototypes + float(blend) * mean
    return PhotoModel(
        base.item_ids,
        normalize_rows(updated),
        version=base.version + 1 if version is None else version,
        scale=base.scale,
        parent_version=base.version if parent_version is None else parent_version,
        note=note,
    )


def centralized_update(
    base: PhotoModel,
    photos: Sequence[Photo],
    batch_size: int = 37,
    blend: float = UPDATE_BLEND,
    version: int | None = None,
    note: str = "centralized-per-item-update",
) -> PhotoModel:
    """逐件集中更新：全部照片按规范序切批，单进程逐件累加后一次融合。"""
    ordered = sorted(photos, key=lambda p: p.photo_id)
    batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    S, n, _ = accumulate_batches(batches, base.n_items, base.prototypes.shape[1])
    return model_from_accumulator(base, S, n, blend=blend, version=version, note=note)


@dataclass
class SeatReport:
    seat_id: str
    batch_count: int
    photo_count: int
    tail_size: int
    compute_calls: int = 0
    elapsed_ms: float = 0.0
    thread_name: str = ""


@dataclass
class ShardResult:
    model: PhotoModel
    accumulator: tuple[np.ndarray, np.ndarray]
    seats: dict[str, SeatReport] = field(default_factory=dict)
    parallel: bool = True


class ShardSeat:
    """一个馆席：独占单工作线程，处理本席批次并产出局部累加器。"""

    def __init__(self, seat_id: str):
        self.seat_id = seat_id
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"seat-{seat_id}")
        self.compute_calls = 0

    def run(self, batches: Sequence[Sequence[Photo]], n_items: int, dim: int
            ) -> tuple[np.ndarray, np.ndarray, SeatReport]:
        self.compute_calls += 1
        t0 = time.perf_counter()
        S, n, bc = accumulate_batches(batches, n_items, dim)
        report = SeatReport(
            seat_id=self.seat_id,
            batch_count=bc,
            photo_count=sum(len(b) for b in batches),
            tail_size=len(batches[-1]) if batches else 0,
            compute_calls=self.compute_calls,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            thread_name=threading.current_thread().name,
        )
        return S, n, report

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False)


def sharded_update(
    base: PhotoModel,
    batches_by_seat: dict[str, Sequence[Sequence[Photo]]],
    blend: float = UPDATE_BLEND,
    parallel: bool = True,
    version: int | None = None,
    note: str = "two-venue-sharded-update",
) -> ShardResult:
    """两馆分片更新：各席并行（或串行重放）算局部累加器，协调器合并出模。"""
    n_items = base.n_items
    dim = base.prototypes.shape[1]
    seats = {sid: ShardSeat(sid) for sid in batches_by_seat}
    parts: dict[str, tuple[np.ndarray, np.ndarray, SeatReport]] = {}
    try:
        if parallel and len(seats) > 1:
            with ThreadPoolExecutor(max_workers=len(seats),
                                    thread_name_prefix="shard-coord") as pool:
                futs = {}
                for sid in batches_by_seat:
                    futs[sid] = pool.submit(
                        seats[sid].run, list(batches_by_seat[sid]), n_items, dim
                    )
                for sid, fut in futs.items():
                    parts[sid] = fut.result()
        else:
            for sid, seat in seats.items():
                parts[sid] = seat.run(batches_by_seat[sid], n_items, dim)
    finally:
        for seat in seats.values():
            seat.shutdown()

    S, n = merge_accumulators([(parts[sid][0], parts[sid][1]) for sid in batches_by_seat])
    reports = {sid: parts[sid][2] for sid in batches_by_seat}
    model = model_from_accumulator(base, S, n, blend=blend, version=version, note=note)
    return ShardResult(model=model, accumulator=(S, n), seats=reports, parallel=parallel)
