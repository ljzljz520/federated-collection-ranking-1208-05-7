"""已落签箱单的不可变台账、补正单、封箱前后快照，以及 80 站/15 万事件的按实物重算。

治理规则（对应验收口径）：

* 箱单一旦落签（sealed），其内容与哈希冻结，任何直接改写都抛
  :class:`ManifestSealedError`；
* 事后校准/核验发现问题只能另开 :class:`CorrectionOrder`（补正单），
  引用原箱单号与原内容哈希，记录变更前后；
* 封箱前（pre_seal）与封箱后（post_seal）各出一份时点快照，
  分别核查误装、待核与箱内实物；
* ``recompute_signable_manifest`` 从事件流水按实物维度重算可签发箱单，
  4 线程分片核验 + 向量化重放，预算 2.5 秒。
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .ledger import EventLog, replay_events
from .model import MODEL_DIM, PhotoModel, REVIEW_THRESHOLD, item_prototype, photo_feature


class ManifestSealedError(RuntimeError):
    """已落签箱单不可直接修改，必须另开补正单。"""


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


@dataclass
class CrateManifest:
    manifest_id: str
    crate_id: str
    crate_idx: int
    model_version: int
    model_checksum: str
    threshold: float
    signer: str
    entries: list[dict]
    sealed_seq: int
    sealed_at: str
    content_sha256: str
    seal_token: str
    status: str = "sealed"

    def to_dict(self) -> dict:
        return {
            "manifest_id": self.manifest_id,
            "crate_id": self.crate_id,
            "crate_idx": self.crate_idx,
            "status": self.status,
            "model_version": self.model_version,
            "model_checksum": self.model_checksum,
            "threshold": self.threshold,
            "signer": self.signer,
            "sealed_seq": self.sealed_seq,
            "sealed_at": self.sealed_at,
            "content_sha256": self.content_sha256,
            "seal_token": self.seal_token,
            "entries": self.entries,
        }


@dataclass
class CorrectionOrder:
    correction_id: str
    manifest_id: str
    crate_id: str
    original_content_sha256: str
    reason: str
    changes: list[dict]
    model_version: int
    opened_at: str
    status: str = "issued"

    def to_dict(self) -> dict:
        return {
            "correction_id": self.correction_id,
            "manifest_id": self.manifest_id,
            "crate_id": self.crate_id,
            "original_content_sha256": self.original_content_sha256,
            "reason": self.reason,
            "changes": self.changes,
            "model_version": self.model_version,
            "opened_at": self.opened_at,
            "status": self.status,
        }


class ManifestRegistry:
    """箱单与补正的 append-only 台账（带锁，供并行席位安全访问）。"""

    def __init__(self, signer: str = "收货人·编箱工作台"):
        self.signer = signer
        self._lock = threading.RLock()
        self.manifests: dict[str, CrateManifest] = {}
        self.corrections: list[CorrectionOrder] = []
        self._sealed_seq = 0

    def seal_crate(
        self,
        crate_idx: int,
        crate_id: str,
        verdicts: list,
        model: PhotoModel,
        threshold: float = REVIEW_THRESHOLD,
        sealed_at: Optional[str] = None,
    ) -> CrateManifest:
        """仅当该箱所有槽位 verified 时落签；落签后内容冻结。"""
        with self._lock:
            bad = [v for v in verdicts if v.status != "verified"]
            if bad:
                raise ManifestSealedError(
                    f"{crate_id} 仍有 {len(bad)} 个未核验槽位（{[v.item_id for v in bad]}），禁止落签"
                )
            self._sealed_seq += 1
            entries = [
                {
                    "slot_item_id": v.item_id,
                    "recognized_id": v.recognized_id,
                    "confidence": round(v.confidence, 6),
                    "agreement": round(v.agreement, 6),
                    "photo_ids": v.photo_ids,
                }
                for v in sorted(verdicts, key=lambda v: v.expected_idx)
            ]
            body = {
                "crate_id": crate_id,
                "crate_idx": crate_idx,
                "model_version": model.version,
                "model_checksum": model.checksum,
                "threshold": threshold,
                "signer": self.signer,
                "sealed_seq": self._sealed_seq,
                "entries": entries,
            }
            content_sha = sha256_bytes(canonical_json(body))
            manifest_id = f"MAN-{crate_id}-V{model.version}-{self._sealed_seq:03d}"
            seal_token = sha256_bytes(
                canonical_json({"content": content_sha, "model": model.checksum,
                               "signer": self.signer, "manifest": manifest_id})
            )
            m = CrateManifest(
                manifest_id=manifest_id,
                crate_id=crate_id,
                crate_idx=crate_idx,
                model_version=model.version,
                model_checksum=model.checksum,
                threshold=threshold,
                signer=self.signer,
                entries=entries,
                sealed_seq=self._sealed_seq,
                sealed_at=sealed_at or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                content_sha256=content_sha,
                seal_token=seal_token,
            )
            self.manifests[manifest_id] = m
            return m

    def get(self, manifest_id: str) -> CrateManifest:
        return self.manifests[manifest_id]

    def assert_unchanged(self, manifest_id: str, expected_sha: str) -> None:
        m = self.manifests[manifest_id]
        if m.content_sha256 != expected_sha:
            raise ManifestSealedError(f"{manifest_id} 内容哈希已变，违反落签冻结")

    def amend_manifest(self, manifest_id: str, **_kwargs) -> None:
        """显式拒绝直接改箱单——补正必须另开单子。"""
        if manifest_id not in self.manifests:
            raise KeyError(manifest_id)
        raise ManifestSealedError(
            f"{manifest_id} 已落签，箱单不可直接修改；请另开补正单 CorrectionOrder"
        )

    def open_correction(
        self,
        manifest_id: str,
        reason: str,
        changes: list[dict],
        model_version: int,
        opened_at: Optional[str] = None,
    ) -> CorrectionOrder:
        with self._lock:
            m = self.manifests.get(manifest_id)
            if m is None:
                raise KeyError(manifest_id)
            cor = CorrectionOrder(
                correction_id=f"COR-{len(self.corrections) + 1:04d}-{uuid.uuid4().hex[:6]}",
                manifest_id=manifest_id,
                crate_id=m.crate_id,
                original_content_sha256=m.content_sha256,
                reason=reason,
                changes=changes,
                model_version=model_version,
                opened_at=opened_at or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            )
            self.corrections.append(cor)
            return cor

    def list_manifests(self) -> list[CrateManifest]:
        return [self.manifests[k] for k in sorted(self.manifests, key=lambda mid: self.manifests[mid].sealed_seq)]


def build_timepoint_snapshot(
    timepoint: str,
    world,
    plan,
    registry: ManifestRegistry,
    model_version: int,
    note: str = "",
) -> dict:
    """封箱前后时点快照：逐箱列出箱内实物、误装、待核与落签状态。"""
    crate_rows = []
    sealed_by_crate = {m.crate_idx: m for m in registry.list_manifests()}
    for c in range(world.n_crates):
        verdicts = [v for v in plan.verdicts if v.crate_idx == c]
        m = sealed_by_crate.get(c)
        crate_rows.append({
            "crate_id": world.crate_ids[c],
            "planned_items": [world.item_ids[i] for i in world.crate_items[c]],
            "slots": [
                {
                    "slot_item_id": v.item_id,
                    "recognized_id": v.recognized_id,
                    "confidence": round(v.confidence, 6),
                    "status": v.status,
                }
                for v in sorted(verdicts, key=lambda v: v.expected_idx)
            ],
            "sealed": m is not None,
            "manifest_id": m.manifest_id if m else None,
            "manifest_sha256": m.content_sha256 if m else None,
            "sealed_items": [e["slot_item_id"] for e in m.entries] if m else [],
        })
    return {
        "timepoint": timepoint,
        "note": note,
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_version": model_version,
        "threshold": plan.threshold,
        "review_pool": list(plan.review_item_ids),
        "mispacks": plan.mispacks,
        "crates": crate_rows,
        "sealed_manifest_ids": [m.manifest_id for m in registry.list_manifests()],
        "correction_ids": [c.correction_id for c in registry.corrections],
        "counts": {
            "crates_total": world.n_crates,
            "crates_sealed": len(sealed_by_crate),
            "review_items": len(plan.review_item_ids),
            "mispack_slots": len(plan.mispacks),
            "sealed_items": sum(len(m.entries) for m in sealed_by_crate.values()),
            "corrections": len(registry.corrections),
        },
    }


# ---------------------------------------------------------------------------
# 性能场景：80 站 / 15 万事件 / 4 核，按实物维度重算可签发箱单
# ---------------------------------------------------------------------------

PERF_SEED = 20261209 + 31337
PERF_HARD_EVERY = 50  # 每 50 件一个低置信硬货，共 24 件进待复核


def build_perf_model(n_items: int = 1200, dim: int = MODEL_DIM, seed: int = PERF_SEED
                     ) -> PhotoModel:
    protos = np.stack([item_prototype(i, dim, seed) for i in range(n_items)])
    return PhotoModel([f"TOUR-{i + 1:05d}" for i in range(n_items)], protos,
                      version=1, note="perf-tour-model")


def _perf_item_features(n_items: int, dim: int, seed: int) -> np.ndarray:
    feats = np.zeros((n_items, dim), dtype=np.float64)
    for i in range(n_items):
        noise = 2.6 if i % PERF_HARD_EVERY == 0 else 0.14
        feats[i] = photo_feature(i, 999_000 + i, noise, dim=dim, seed=seed)
    return feats


def _chunk_verify(model: PhotoModel, feats: np.ndarray, lo: int, hi: int
                  ) -> tuple[np.ndarray, np.ndarray]:
    pred, conf, _ = model.predict_matrix(feats[lo:hi])
    return pred, conf


def recompute_signable_manifest(
    log: EventLog,
    model: Optional[PhotoModel] = None,
    threshold: float = REVIEW_THRESHOLD,
    workers: int = 4,
    signer: str = "巡展收货人·四核重算",
) -> dict:
    """从事件流水按实物维度重算一份可签发箱单，返回报告（含自身耗时）。"""
    t_start = time.perf_counter()
    model = model or build_perf_model(log.n_items)
    state = replay_events(log)

    feats = _perf_item_features(log.n_items, model.prototypes.shape[1], PERF_SEED)

    # 4 线程按实物分块做模型核验（矩阵乘释放 GIL）
    pred_all = np.zeros(log.n_items, dtype=np.int64)
    conf_all = np.zeros(log.n_items, dtype=np.float64)
    bounds = np.linspace(0, log.n_items, workers + 1, dtype=np.int64)
    t_verify0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="manifest-verify") as pool:
        futs = [pool.submit(_chunk_verify, model, feats, int(bounds[k]), int(bounds[k + 1]))
                for k in range(workers)]
        for k, fut in enumerate(futs):
            p, c = fut.result()
            pred_all[int(bounds[k]):int(bounds[k + 1])] = p
            conf_all[int(bounds[k]):int(bounds[k + 1])] = c
    verify_ms = (time.perf_counter() - t_verify0) * 1000.0

    boxed = state.currently_boxed()
    crate_rows: dict[int, list[dict]] = {c: [] for c in range(log.n_crates)}
    review_pool: list[str] = []
    verified_boxed = 0
    for i in range(log.n_items):
        iid = log.item_id(i)
        recognized = model.item_ids[int(pred_all[i])]
        conf = float(conf_all[i])
        passed = conf >= threshold
        entry = {
            "item_id": iid,
            "recognized_id": recognized,
            "confidence": round(conf, 6),
            "verified": bool(passed),
            "in_count": int(state.in_count[i]),
            "out_count": int(state.out_count[i]),
            "last_station": log.station_id(int(state.last_station[i])) if state.last_station[i] >= 0 else None,
        }
        if boxed[i] and state.last_crate[i] >= 0:
            crate_rows[int(state.last_crate[i])].append(entry)
            if passed:
                verified_boxed += 1
            else:
                review_pool.append(iid)

    crates_out = []
    for c in range(log.n_crates):
        items = sorted(crate_rows[c], key=lambda e: e["item_id"])
        crates_out.append({
            "crate_id": log.crate_id(c),
            "item_count": len(items),
            "all_verified": all(e["verified"] for e in items) if items else True,
            "items": items,
        })

    body = {
        "manifest_kind": "touring-exhibition-signable-manifest",
        "stations": log.n_stations,
        "events": log.n_events,
        "item_dimension": True,
        "model_version": model.version,
        "model_checksum": model.checksum,
        "threshold": threshold,
        "signer": signer,
        "crates": crates_out,
        "review_pool": sorted(review_pool),
        "boxed_items": int(boxed.sum()),
        "verified_boxed_items": verified_boxed,
        "unboxed_items": int((~boxed).sum()),
    }
    content_sha = sha256_bytes(canonical_json(body))
    seal_token = sha256_bytes(canonical_json(
        {"content": content_sha, "model": model.checksum, "signer": signer}))
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "manifest": {
            **body,
            "manifest_id": f"SIGN-TOUR-{log.n_stations}ST-{log.n_events}EV",
            "content_sha256": content_sha,
            "seal_token": seal_token,
            "status": "signable",
        },
        "elapsed_ms": round(elapsed_ms, 3),
        "verify_ms": round(verify_ms, 3),
        "workers": workers,
    }
