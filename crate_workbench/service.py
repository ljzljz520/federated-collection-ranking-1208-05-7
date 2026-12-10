"""按货照编箱工作台：把导入、更新、识别、核验、封箱、补正串成一个带版本守卫的服务。

关键纪律：

* 模型每次更新都登记为不可变冻结版本；在役模型始终是 ``current_version``；
* 席位进程晚交旧模型货号时，提交带旧 ``model_version`` 的结果一律拒收并计数，
  未封箱项必须用最新有效模型重新逐件核验；
* 已落签箱单走 :class:`ManifestRegistry` 冻结，任何改写被拒，只能另开补正单。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .ledger import ReceiptLedger
from .manifest import ManifestRegistry, build_timepoint_snapshot
from .model import (
    REVIEW_THRESHOLD,
    FrozenModel,
    PhotoModel,
    standalone_predict,
)
from .photos import CrateWorld, Photo, build_world
from .packing import PackingPlan, build_packing_plan, verify_groups_against_latest
from .update import (
    ShardResult,
    build_base_model,
    centralized_update,
    sharded_update,
)


@dataclass
class WorkerSubmission:
    seat_id: str
    model_version: int
    payload: dict
    accepted: bool
    reason: str
    submitted_at: float = field(default_factory=time.perf_counter)


class CrateWorkbench:
    def __init__(
        self,
        world: Optional[CrateWorld] = None,
        threshold: float = REVIEW_THRESHOLD,
        signer: str = "收货人·编箱工作台",
    ):
        self.world = world or build_world()
        self.threshold = threshold
        self.ledger = ReceiptLedger()
        self.registry = ManifestRegistry(signer=signer)
        self._lock = threading.RLock()
        self.models: dict[int, PhotoModel] = {}
        self.frozen: dict[int, FrozenModel] = {}
        self.submissions: list[WorkerSubmission] = []
        self.verification_log: list[dict] = []
        self.stale_dropped = 0
        self.update_history: list[dict] = []

        self.base = build_base_model(self.world.arrival, self.world.item_ids)
        self._register(self.base, frozen=True)

    # ---- 模型版本 ----

    def _register(self, model: PhotoModel, frozen: bool = True) -> PhotoModel:
        with self._lock:
            self.models[model.version] = model
            if frozen:
                self.frozen[model.version] = model.freeze()
        return model

    @property
    def current_version(self) -> int:
        return max(self.models)

    @property
    def current_model(self) -> PhotoModel:
        return self.models[self.current_version]

    def ingest_seal_receipts(self, receipts: Optional[list] = None) -> dict:
        return self.ledger.submit_stream(
            self.world.receipts if receipts is None else receipts
        )

    def submit_photos_as_receipts(self, photos: Sequence[Photo], prefix: str) -> dict:
        from .photos import Receipt

        receipts = [
            Receipt(receipt_id=f"{prefix}-{i + 1:04d}", photo=p, wave=1)
            for i, p in enumerate(photos)
        ]
        return self.ledger.submit_stream(receipts)

    def update(
        self,
        mode: str = "central",
        batches_by_seat: Optional[dict] = None,
        note: str = "",
        blend: float = 0.6,
    ) -> PhotoModel:
        """用账本中当前有效照片（封签 + 已提交校准照，已作废错标回执除外）重算下一版。"""
        with self._lock:
            next_version = self.current_version + 1
            photos = self.ledger.valid_photos()
            if mode == "sharded":
                batches = batches_by_seat or self.world.shard_batches
                result: ShardResult = sharded_update(
                    self.base, batches, blend=blend, parallel=True,
                    version=next_version, note=note or "live-two-venue-sharded",
                )
                model = result.model
                seat_info = {
                    sid: {
                        "batch_count": r.batch_count,
                        "photo_count": r.photo_count,
                        "tail_size": r.tail_size,
                        "elapsed_ms": round(r.elapsed_ms, 4),
                        "thread_name": r.thread_name,
                    }
                    for sid, r in result.seats.items()
                }
            else:
                model = centralized_update(
                    self.base, photos, blend=blend,
                    version=next_version, note=note or "live-centralized",
                )
                seat_info = {}
            self._register(model)
            self.update_history.append({
                "version": next_version,
                "mode": mode,
                "valid_photos": len(photos),
                "ledger_stats": self.ledger.stats(),
                "note": model.note,
                "checksum": model.checksum,
                "seats": seat_info,
            })
            return model

    def frozen_standalone_check(self, version: int, features: np.ndarray) -> dict:
        frozen = self.frozen[version]
        return standalone_predict(frozen, np.asarray(features, dtype=np.float64))

    # ---- 识别与陈旧提交守卫 ----

    def recognize(self, photos: Sequence[Photo], model_version: Optional[int] = None):
        model = self.models[model_version] if model_version is not None else self.current_model
        return model.predict_photos(photos)

    def submit_worker_recognition(
        self,
        seat_id: str,
        model_version: int,
        payload: dict,
    ) -> WorkerSubmission:
        """席位进程交回识别货号；版本落后于最新有效模型则拒收（晚交旧模型货号）。"""
        with self._lock:
            accepted = model_version == self.current_version
            if accepted:
                sub = WorkerSubmission(seat_id, model_version, payload, True, "accepted")
            else:
                self.stale_dropped += 1
                sub = WorkerSubmission(
                    seat_id, model_version, payload, False,
                    f"stale_model_version: submitted v{model_version} != latest v{self.current_version}",
                )
            self.submissions.append(sub)
            return sub

    def verify_unsealed(self, groups: dict[str, list[Photo]],
                        model_version: Optional[int] = None) -> list[dict]:
        """未封箱项逐件跟最新有效模型核验，并留痕。"""
        model = self.models[model_version] if model_version is not None else self.current_model
        records = verify_groups_against_latest(model, groups, self.threshold)
        with self._lock:
            self.verification_log.extend(records)
        return records

    # ---- 装箱计划 / 封箱 / 快照 ----

    def build_plan(self, model: Optional[PhotoModel] = None) -> PackingPlan:
        model = model or self.current_model
        return build_packing_plan(
            model, self.world.packing_slots, self.threshold,
            crate_id_fn=self.world.crate_ids.__getitem__,
        )

    def seal_plan_crates(self, plan: PackingPlan, crate_idxs: Sequence[int],
                         model: Optional[PhotoModel] = None) -> list:
        model = model or self.current_model
        sealed = []
        for c in crate_idxs:
            verdicts = [v for v in plan.verdicts if v.crate_idx == c]
            m = self.registry.seal_crate(
                c, self.world.crate_ids[c], verdicts, model, self.threshold,
            )
            sealed.append(m)
        return sealed

    def snapshot(self, timepoint: str, plan: PackingPlan, note: str = "") -> dict:
        return build_timepoint_snapshot(
            timepoint, self.world, plan, self.registry,
            self.current_version, note=note,
        )

    def unsealed_slot_groups(self, plan: PackingPlan) -> dict[str, list[Photo]]:
        """把未封箱槽位的照片按“箱单应装实物号”分组，供逐件核验。"""
        groups: dict[str, list[Photo]] = {}
        sealed_crates = {m.crate_idx for m in self.registry.list_manifests()}
        for slot in self.world.packing_slots:
            if slot.crate_idx in sealed_crates:
                continue
            iid = self.world.item_ids[slot.expected_idx]
            groups[iid] = list(slot.photos)
        return groups
