"""馆席执行、延迟投递调度、联合检索服务、基准计算与入选清单导出。"""
from __future__ import annotations

import heapq
import itertools
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import MuseumDataset, generate_datasets
from .model import query_vector, row_scores
from .session import STATUS_LABELS, TOP_K, LocalResult, QuerySession, SeatStatus

DEFAULT_THRESHOLD = 0.2


class MuseumSeat:
    """一个馆席：独占一个工作线程（四席四线程，对应四核配置）。"""

    def __init__(self, dataset: MuseumDataset, transport_delay_ms: float = 0.0):
        self.dataset = dataset
        self.transport_delay_ms = transport_delay_ms
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"seat-{dataset.museum_id}"
        )
        self.online = True
        self.compute_calls = 0

    @property
    def seat_id(self) -> str:
        return self.dataset.museum_id

    def compute_local(
        self,
        qvec: np.ndarray,
        threshold: float,
        generation: int,
        batches: list[np.ndarray] | None = None,
        batch_order: list[int] | None = None,
    ) -> LocalResult:
        """分批扫描本馆藏品，每批取局部前五再归并，得到本馆前五与匹配总数。"""
        self.compute_calls += 1
        ds = self.dataset
        if batches is None:
            batches = ds.batches()
        if batch_order is not None:
            batches = [batches[i] for i in batch_order]
        candidates: list[tuple[str, float]] = []
        match_count = 0
        for seqs in batches:
            scores = row_scores(ds.matrix[seqs], qvec)
            mask = scores >= threshold
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            match_count += cnt
            idx = np.nonzero(mask)[0]
            hit = scores[idx]
            k = min(TOP_K, len(idx))
            part = np.arange(len(idx)) if k == len(idx) else np.argpartition(hit, -k)[-k:]
            for p in part:
                candidates.append((str(ds.item_ids[seqs[idx[p]]]), float(hit[p])))
        top = sorted(candidates, key=lambda t: (-t[1], t[0]))[:TOP_K]
        return LocalResult(generation=generation, top=top, match_count=match_count)


class _DelayScheduler(threading.Thread):
    """运输延迟调度：结果算完后按馆席延迟投递，工作线程不被阻塞。"""

    def __init__(self):
        super().__init__(daemon=True, name="transport-scheduler")
        self._cv = threading.Condition()
        self._heap: list[tuple[float, int, object]] = []
        self._seq = itertools.count()
        self.start()

    def schedule(self, delay_ms: float, fn) -> None:
        with self._cv:
            due = time.perf_counter() + delay_ms / 1000.0
            heapq.heappush(self._heap, (due, next(self._seq), fn))
            self._cv.notify()

    def run(self) -> None:
        while True:
            with self._cv:
                while not self._heap:
                    self._cv.wait()
                due, _, fn = self._heap[0]
                wait = due - time.perf_counter()
                if wait > 0:
                    self._cv.wait(wait)
                    continue
                heapq.heappop(self._heap)
            fn()


class FederatedSearchService:
    def __init__(
        self,
        datasets: dict[str, MuseumDataset] | None = None,
        transport_delays_ms: dict[str, float] | None = None,
        default_threshold: float = DEFAULT_THRESHOLD,
    ):
        self.datasets = datasets or generate_datasets()
        delays = transport_delays_ms or {}
        self.seats = {
            mid: MuseumSeat(ds, delays.get(mid, 0.0)) for mid, ds in self.datasets.items()
        }
        self.scheduler = _DelayScheduler()
        self.default_threshold = default_threshold
        self.sessions: dict[str, QuerySession] = {}
        self._lock = threading.Lock()

    def shutdown(self) -> None:
        for seat in self.seats.values():
            seat.executor.shutdown(wait=False)

    # ---- 查询 ----

    def submit_query(self, text: str, threshold: float | None = None) -> str:
        threshold = self.default_threshold if threshold is None else threshold
        qid = uuid.uuid4().hex[:12]
        session = QuerySession(qid, text, list(self.seats), threshold)
        with self._lock:
            self.sessions[qid] = session
        qvec = query_vector(text)
        for seat in self.seats.values():
            self._dispatch(session, seat, qvec, session.generations[seat.seat_id])
        return qid

    def _dispatch(self, session: QuerySession, seat: MuseumSeat, qvec, generation: int) -> None:
        def job():
            result = seat.compute_local(qvec, session.threshold, generation)

            def deliver():
                session.submit(seat.seat_id, result)

            if seat.transport_delay_ms > 0:
                self.scheduler.schedule(seat.transport_delay_ms, deliver)
            else:
                deliver()

        seat.executor.submit(job)

    def get_session(self, qid: str) -> QuerySession:
        return self.sessions[qid]

    # ---- 断线 / 重连 / 撤展 ----

    def disconnect_seat(self, seat_id: str) -> None:
        seat = self.seats[seat_id]
        seat.online = False
        for s in list(self.sessions.values()):
            if s.status[seat_id] in (SeatStatus.DONE, SeatStatus.DONE_EMPTY, SeatStatus.PENDING):
                s.invalidate(seat_id)

    def reconnect_seat(self, seat_id: str) -> None:
        seat = self.seats[seat_id]
        seat.online = True
        for s in list(self.sessions.values()):
            if s.status[seat_id] == SeatStatus.RECOMPUTING:
                self._dispatch(s, seat, query_vector(s.text), s.generations[seat_id])

    def register_withdrawal(self, museum_id: str, item_seq: int) -> None:
        """登记撤展：旧代次结果立即作废，只重算该馆席，不等全部馆重跑。"""
        ds = self.datasets[museum_id]
        ds.withdraw(item_seq)
        seat = self.seats[museum_id]
        for s in list(self.sessions.values()):
            if s.status[museum_id] in (SeatStatus.DONE, SeatStatus.DONE_EMPTY, SeatStatus.PENDING):
                gen = s.invalidate(museum_id)
                if seat.online:
                    self._dispatch(s, seat, query_vector(s.text), gen)

    # ---- 参照基准：不分馆，全量扫描逐问单独算 ----

    def baseline_top5(
        self,
        text: str,
        threshold: float | None = None,
        k: int = TOP_K,
        apply_withdrawals: bool = True,
    ) -> list[tuple[str, float]]:
        threshold = self.default_threshold if threshold is None else threshold
        qvec = query_vector(text)
        pairs: list[tuple[str, float]] = []
        for ds in self.datasets.values():
            seqs = ds.active_seqs() if apply_withdrawals else np.arange(ds.n_items)
            scores = row_scores(ds.matrix[seqs], qvec)
            for i in np.nonzero(scores >= threshold)[0]:
                pairs.append((str(ds.item_ids[seqs[i]]), float(scores[i])))
        pairs.sort(key=lambda t: (-t[1], t[0]))
        return pairs[:k]

    # ---- 快照 / 导出 ----

    def item_meta(self, item_id: str) -> dict:
        mid, s = item_id.split("-")
        ds = self.datasets[mid]
        seq = int(s)
        return {
            "item_id": item_id,
            "museum_id": mid,
            "museum": ds.name,
            "seq": seq,
            "title": ds.titles[seq],
        }

    def snapshot(self, qid: str) -> dict:
        s = self.sessions[qid]
        with s.lock:
            now = time.perf_counter()
            return {
                "query_id": s.query_id,
                "text": s.text,
                "threshold": s.threshold,
                "done": s.done,
                "version": s.version,
                "elapsed_ms": round(((s.done_time or now) - s.submit_time) * 1000, 2),
                "board": [dict(self.item_meta(i), score=sc) for i, sc in s.board],
                "seats": [
                    {
                        "seat_id": sid,
                        "name": self.datasets[sid].name,
                        "status": s.status[sid].value,
                        "status_label": STATUS_LABELS[s.status[sid]],
                        "generation": s.generations[sid],
                        "match_count": s.contrib[sid].match_count if sid in s.contrib else None,
                        "stale_dropped": s.stale_dropped[sid],
                        "top5": [
                            dict(self.item_meta(i), score=sc)
                            for i, sc in (s.contrib[sid].top if sid in s.contrib else [])
                        ],
                    }
                    for sid in self.seats
                ],
            }

    def export_selection(self, qid: str) -> dict:
        """导出的入选清单：只含本次有效计算（当前代次）的结果。"""
        snap = self.snapshot(qid)
        return {
            "query_id": snap["query_id"],
            "text": snap["text"],
            "threshold": snap["threshold"],
            "complete": snap["done"],
            "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "selected": snap["board"],
            "seats": [
                {k: seat[k] for k in ("seat_id", "name", "status", "generation", "match_count", "stale_dropped")}
                for seat in snap["seats"]
            ],
        }

    # ---- 同步联邦执行（验收用：批次与馆席返回次序均可打乱重放） ----

    def run_federated_sync(
        self,
        text: str,
        threshold: float | None = None,
        repartitions: dict[str, list[np.ndarray]] | None = None,
        shuffle_seed: int | None = None,
    ) -> QuerySession:
        threshold = self.default_threshold if threshold is None else threshold
        session = QuerySession("sync-" + uuid.uuid4().hex[:8], text, list(self.seats), threshold)
        qvec = query_vector(text)
        rng = np.random.default_rng(shuffle_seed)
        results: list[tuple[str, LocalResult]] = []
        for seat in self.seats.values():
            batches = repartitions.get(seat.seat_id) if repartitions else None
            n_batches = len(batches) if batches is not None else len(seat.dataset.batches())
            order = rng.permutation(n_batches).tolist()
            res = seat.compute_local(qvec, threshold, generation=1, batches=batches, batch_order=order)
            results.append((seat.seat_id, res))
        for i in rng.permutation(len(results)):  # 各席返回次序全打乱
            sid, res = results[i]
            session.submit(sid, res)
        return session
