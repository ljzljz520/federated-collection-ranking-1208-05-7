"""回执幂等账本 + 巡展进出箱事件日志（80 站 / 15 万事件规模）。

回执去重两级：同一 ``receipt_id`` 的重复投递直接丢弃；
换新回执号但 ``content_sha`` 相同的同图重传按内容去重。
事件日志为 append-only 列式数组，重放按实物维度汇总当前箱位与进出计数。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .photos import Receipt


@dataclass
class SubmitResult:
    receipt_id: str
    accepted: bool
    reason: str  # accepted / duplicate_receipt / duplicate_photo


class ReceiptLedger:
    def __init__(self) -> None:
        self._receipt_ids: set[str] = set()
        self._content_sha: dict[str, str] = {}  # content_sha -> receipt_id
        self.results: list[SubmitResult] = []
        self.accepted: list[Receipt] = []
        self.voided_receipts: dict[str, str] = {}
        self.duplicate_receipt_count = 0
        self.duplicate_photo_count = 0

    def submit(self, receipt: Receipt) -> SubmitResult:
        rid = receipt.receipt_id
        if rid in self._receipt_ids:
            self.duplicate_receipt_count += 1
            res = SubmitResult(rid, False, "duplicate_receipt")
            self.results.append(res)
            return res
        sha = receipt.photo.content_sha
        if sha in self._content_sha:
            self.duplicate_photo_count += 1
            res = SubmitResult(rid, False, "duplicate_photo")
            self.results.append(res)
            return res
        self._receipt_ids.add(rid)
        self._content_sha[sha] = rid
        self.accepted.append(receipt)
        res = SubmitResult(rid, True, "accepted")
        self.results.append(res)
        return res

    def submit_stream(self, receipts: list[Receipt]) -> dict:
        for r in receipts:
            self.submit(r)
        return self.stats()

    def stats(self) -> dict:
        return {
            "submitted": len(self.results),
            "accepted_receipts": len(self.accepted),
            "unique_photos": len({r.photo.content_sha for r in self.accepted}),
            "duplicate_receipts": self.duplicate_receipt_count,
            "duplicate_photos": self.duplicate_photo_count,
            "voided_receipts": len(self.voided_receipts),
        }

    def void_receipt(self, receipt_id: str, reason: str) -> bool:
        """校准/勘误：把一条已受理回执作废（其照片不再进入后续模型更新）。"""
        if receipt_id not in self._receipt_ids:
            return False
        self.voided_receipts[receipt_id] = reason
        return True

    def void_photos_by(self, predicate) -> list[str]:
        ids = []
        for r in self.accepted:
            if r.receipt_id in self.voided_receipts:
                continue
            if predicate(r.photo):
                self.voided_receipts[r.receipt_id] = "calibration-correction"
                ids.append(r.receipt_id)
        return ids

    def valid_photos(self, kinds: Optional[set[str]] = None) -> list:
        out = []
        for r in self.accepted:
            if r.receipt_id in self.voided_receipts:
                continue
            if kinds is not None and r.photo.kind not in kinds:
                continue
            out.append(r.photo)
        return out


EVENT_IN = 0   # 进箱
EVENT_OUT = 1  # 出箱


@dataclass
class EventLog:
    n_stations: int
    n_items: int
    n_crates: int
    station: np.ndarray   # (E,) int64
    item: np.ndarray      # (E,) int64
    crate: np.ndarray     # (E,) int64
    kind: np.ndarray      # (E,) 0=进箱 1=出箱
    seq: np.ndarray       # (E,) 逻辑序号，等于行号
    seed: int

    @property
    def n_events(self) -> int:
        return int(self.item.shape[0])

    def station_id(self, idx: int) -> str:
        return f"ST-{idx + 1:03d}"

    def item_id(self, idx: int) -> str:
        return f"TOUR-{idx + 1:05d}"

    def crate_id(self, idx: int) -> str:
        return f"TBOX-{idx + 1:03d}"


def generate_event_log(
    n_stations: int = 80,
    n_events: int = 150_000,
    n_items: int = 1200,
    n_crates: int = 150,
    items_per_crate: int = 8,
    seed: int = 20261209,
) -> EventLog:
    """生成 80 站、15 万次进出箱事件。

    实物按每箱 8 件固定归属箱号区间（``crate = item // 8``），
    事件在各站随机发生进/出箱，形成可重放的物流流水。
    """
    assert n_items == n_crates * items_per_crate
    rng = np.random.default_rng(seed + 777)
    seq = np.arange(n_events, dtype=np.int64)
    station = rng.integers(0, n_stations, size=n_events, dtype=np.int64)
    crate = rng.integers(0, n_crates, size=n_events, dtype=np.int64)
    offset = rng.integers(0, items_per_crate, size=n_events, dtype=np.int64)
    item = crate * items_per_crate + offset
    kind = rng.integers(0, 2, size=n_events, dtype=np.int64)
    return EventLog(
        n_stations=n_stations, n_items=n_items, n_crates=n_crates,
        station=station, item=item, crate=crate, kind=kind, seq=seq, seed=seed,
    )


@dataclass
class ItemFlowState:
    in_count: np.ndarray       # 每件进箱次数
    out_count: np.ndarray      # 每件出箱次数
    last_kind: np.ndarray      # 最后一次事件类型
    last_crate: np.ndarray     # 最后一次事件的箱号（未发生为 -1）
    last_station: np.ndarray
    last_seq: np.ndarray

    def currently_boxed(self) -> np.ndarray:
        """最后动作是进箱即认为当前在箱内。"""
        return self.last_kind == EVENT_IN


def replay_events(log: EventLog) -> ItemFlowState:
    """单遍向量化重放：计数用 bincount，末状态取每件最大 seq 所在行。"""
    e = log.n_events
    in_mask = log.kind == EVENT_IN
    out_mask = ~in_mask
    in_count = np.bincount(log.item[in_mask], minlength=log.n_items).astype(np.int64)
    out_count = np.bincount(log.item[out_mask], minlength=log.n_items).astype(np.int64)

    last_seq = np.full(log.n_items, -1, dtype=np.int64)
    np.maximum.at(last_seq, log.item, log.seq)
    last_row = last_seq  # seq 即行号
    has_last = last_row >= 0
    last_kind = np.full(log.n_items, -1, dtype=np.int64)
    last_crate = np.full(log.n_items, -1, dtype=np.int64)
    last_station = np.full(log.n_items, -1, dtype=np.int64)
    last_kind[has_last] = log.kind[last_row[has_last]]
    last_crate[has_last] = log.crate[last_row[has_last]]
    last_station[has_last] = log.station[last_row[has_last]]
    return ItemFlowState(in_count, out_count, last_kind, last_crate, last_station, last_seq)
