"""FastAPI 工作台：浏览器看板 + 验收场景触发 + 实时编箱流程接口。

启动：
    uvicorn crate_workbench.api:create_app --factory --port 8001
或：
    python -m crate_workbench.api

进程内默认持有一个 :class:`CrateWorkbench`（固定种子世界），
测试可通过 ``create_app(service=...)`` 注入独立实例。
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .acceptance import (
    ARTIFACT_DIR,
    calibration_sealing_report,
    equivalence_report,
    performance_report,
    run_all,
    to_native,
)
from .manifest import ManifestSealedError
from .photos import WRONG_SEALS, build_world
from .service import CrateWorkbench

STATIC_DIR = Path(__file__).parent / "static"


class UpdateIn(BaseModel):
    mode: str = "sharded"  # sharded | central


class SealIn(BaseModel):
    crate_idxs: Optional[list[int]] = None  # 缺省：封全部可封箱


class CorrectionIn(BaseModel):
    manifest_id: str
    reason: str
    changes: Optional[list[dict]] = None
    model_version: Optional[int] = None


class StaleSubmitIn(BaseModel):
    seat_id: str = "PACK-SEAT-B"
    model_version: int
    records: list[dict] = []


def _plan_summary(plan) -> dict:
    return {
        "model_version": plan.model_version,
        "threshold": plan.threshold,
        "review_pool": plan.review_item_ids,
        "mispacks": plan.mispacks,
        "sealable_crate_idx": plan.sealable_crate_idx,
        "sealable_crates": [f"BOX-{c + 1:02d}" for c in plan.sealable_crate_idx],
        "held_crate_idx": plan.held_crate_idx,
        "held_crates": [f"BOX-{c + 1:02d}" for c in plan.held_crate_idx],
        "verdicts": [asdict(v) for v in plan.verdicts],
    }


def create_app(service: Optional[CrateWorkbench] = None) -> FastAPI:
    svc = service or CrateWorkbench()
    app = FastAPI(title="巡展按货照编箱工作台")
    app.state.svc = svc
    app.state.plan = None

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health():
        return {"ok": True, "package": "crate_workbench", "current_model": svc.current_version}

    @app.get("/api/world")
    def world_info():
        w = svc.world
        return {
            "seed": w.seed,
            "n_items": w.n_items,
            "n_crates": w.n_crates,
            "item_ids": w.item_ids,
            "crate_ids": w.crate_ids,
            "crate_items": {w.crate_ids[c]: [w.item_ids[i] for i in w.crate_items[c]]
                            for c in range(w.n_crates)},
            "hard_items": [w.item_ids[i] for i in (13, 60)],
            "wrong_seals": {w.item_ids[k]: w.item_ids[v] for k, v in WRONG_SEALS.items()},
            "routing": {
                "rule": w.routing_rule,
                "seat_photo_counts": w.shard_photo_count,
                "batch_sizes": {sid: [len(b) for b in bs] for sid, bs in w.shard_batches.items()},
                "tail_sizes": w.tail_sizes,
                "split_crates": [w.crate_ids[c] for c in w.split_crates],
            },
            "receipt_stream_size": len(w.receipts),
            "duplicate_receipt_ids": w.duplicate_receipt_ids,
            "content_retry_photo_ids": w.content_retry_photo_ids,
        }

    # ---- 实时工作台流程 ----

    @app.post("/api/receipts/ingest")
    def ingest():
        stats = svc.ingest_seal_receipts()
        return {"ledger_stats": stats, "current_model": svc.current_version}

    @app.post("/api/model/update")
    def update(body: UpdateIn):
        if body.mode not in ("sharded", "central"):
            raise HTTPException(400, "mode 只能是 sharded 或 central")
        model = svc.update(mode=body.mode, note=f"api-{body.mode}-update")
        return {
            "version": model.version,
            "mode": body.mode,
            "checksum": model.checksum,
            "note": model.note,
            "ledger_stats": svc.ledger.stats(),
            "history_tail": svc.update_history[-1],
        }

    @app.get("/api/model/versions")
    def versions():
        return {
            "current_version": svc.current_version,
            "versions": [
                {
                    "version": m.version,
                    "checksum": m.checksum,
                    "note": m.note,
                    "parent_version": m.parent_version,
                    "frozen_checksum": svc.frozen[m.version].checksum,
                }
                for m in (svc.models[v] for v in sorted(svc.models))
            ],
            "stale_dropped": svc.stale_dropped,
        }

    @app.post("/api/plan")
    def plan():
        p = svc.build_plan()
        app.state.plan = p
        return to_native(_plan_summary(p))

    @app.post("/api/crates/seal")
    def seal(body: SealIn):
        p = app.state.plan or svc.build_plan()
        app.state.plan = p
        idxs = body.crate_idxs if body.crate_idxs is not None else p.sealable_crate_idx
        bad = [c for c in idxs if c in p.held_crate_idx]
        if bad:
            raise HTTPException(
                status_code=409,
                detail=f"箱 {[svc.world.crate_ids[c] for c in bad]} 含待核/误装槽位，禁止落签；"
                       f"请先人工复核或走校准/补正流程",
            )
        try:
            manifests = svc.seal_plan_crates(p, idxs)
        except ManifestSealedError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"sealed": [m.to_dict() for m in manifests],
                "manifest_ids": [m.manifest_id for m in manifests]}

    @app.post("/api/corrections")
    def correction(body: CorrectionIn):
        try:
            cor = svc.registry.open_correction(
                body.manifest_id, reason=body.reason,
                changes=body.changes or [{"note": "人工补正"}],
                model_version=body.model_version or svc.current_version,
            )
        except KeyError as exc:
            raise HTTPException(404, f"未知箱单 {body.manifest_id}") from exc
        return cor.to_dict()

    @app.post("/api/worker/stale-submit")
    def stale_submit(body: StaleSubmitIn):
        sub = svc.submit_worker_recognition(
            body.seat_id, body.model_version, {"records": body.records})
        return {"accepted": sub.accepted, "reason": sub.reason,
                "stale_dropped": svc.stale_dropped, "current_version": svc.current_version}

    @app.get("/api/snapshot/{timepoint}")
    def snapshot(timepoint: str):
        p = app.state.plan or svc.build_plan()
        return to_native(svc.snapshot(timepoint, p))

    @app.get("/api/manifests")
    def manifests():
        return {"manifests": [m.to_dict() for m in svc.registry.list_manifests()],
                "corrections": [c.to_dict() for c in svc.registry.corrections]}

    # ---- 验收场景（每个报告自包含、固定种子）----

    @app.post("/api/acceptance/equivalence")
    def acc_equivalence():
        return to_native(equivalence_report())

    @app.post("/api/acceptance/calibration")
    def acc_calibration():
        return to_native(calibration_sealing_report())

    @app.post("/api/acceptance/performance")
    def acc_performance():
        return to_native(performance_report())

    @app.post("/api/acceptance/all")
    def acc_all():
        result = run_all(ARTIFACT_DIR)
        return to_native({"summary": result["summary"],
                          "equivalence_passed": result["equivalence"]["passed"],
                          "calibration_passed": result["calibration"]["passed"],
                          "performance_passed": result["performance"]["passed"]})

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8001)
