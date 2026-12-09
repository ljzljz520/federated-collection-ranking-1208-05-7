"""查询会话：馆席状态机、代次（generation）守卫、增量合并的全局榜。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum

TOP_K = 5


class SeatStatus(str, Enum):
    PENDING = "pending"  # 还在路上，没返回
    RECOMPUTING = "recomputing"  # 断线重算中
    DONE = "done"  # 已返回，有匹配
    DONE_EMPTY = "done_empty"  # 已查完，确实无匹配


STATUS_LABELS = {
    SeatStatus.PENDING: "等待返回",
    SeatStatus.RECOMPUTING: "断线重算中",
    SeatStatus.DONE: "已返回",
    SeatStatus.DONE_EMPTY: "已查完·无匹配",
}


@dataclass
class LocalResult:
    generation: int
    top: list[tuple[str, float]]  # 局部前五 (藏号, 分数)
    match_count: int


class QuerySession:
    """一次联合检索的聚合状态。

    代次守卫：每个馆席的返回都带代次号，与当前代次不符的迟到返回直接丢弃；
    断线/撤展时代次 +1，旧贡献立即作废出榜，不等待其它馆重跑。
    """

    def __init__(self, query_id: str, text: str, seat_ids: list[str], threshold: float):
        self.query_id = query_id
        self.text = text
        self.threshold = threshold
        self.lock = threading.RLock()
        self.generations = {s: 1 for s in seat_ids}
        self.status = {s: SeatStatus.PENDING for s in seat_ids}
        self.contrib: dict[str, LocalResult] = {}
        self.stale_dropped = {s: 0 for s in seat_ids}
        self.board: list[tuple[str, float]] = []
        self.version = 0
        self.submit_time = time.perf_counter()
        self.done_time: float | None = None
        self.done_event = threading.Event()

    @property
    def done(self) -> bool:
        return self.done_event.is_set()

    def submit(self, seat_id: str, result: LocalResult) -> bool:
        """接受一份馆席返回；代次不符（迟到的旧返回）则丢弃并计数。"""
        with self.lock:
            if result.generation != self.generations[seat_id]:
                self.stale_dropped[seat_id] += 1
                return False
            self.contrib[seat_id] = result
            self.status[seat_id] = SeatStatus.DONE if result.top else SeatStatus.DONE_EMPTY
            self._remerge_locked()
            return True

    def invalidate(self, seat_id: str) -> int:
        """馆席断线/数据变更：代次 +1，旧贡献立即下榜，返回新代次。"""
        with self.lock:
            self.generations[seat_id] += 1
            self.contrib.pop(seat_id, None)
            self.status[seat_id] = SeatStatus.RECOMPUTING
            self.done_event.clear()
            self.done_time = None
            self._remerge_locked()
            return self.generations[seat_id]

    def _remerge_locked(self) -> None:
        merged: list[tuple[str, float]] = []
        for r in self.contrib.values():
            merged.extend(r.top)
        merged.sort(key=lambda t: (-t[1], t[0]))
        self.board = merged[:TOP_K]
        self.version += 1
        if all(st in (SeatStatus.DONE, SeatStatus.DONE_EMPTY) for st in self.status.values()):
            self.done_time = time.perf_counter()
            self.done_event.set()
