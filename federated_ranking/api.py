"""HTTP API：联合检索、榜单快照、入选清单导出、断线/重连/撤展演示入口。

启动：uvicorn federated_ranking.api:create_app --factory --port 8000
或：  python -m federated_ranking.api
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .queries import REPLAY_QUERIES
from .service import FederatedSearchService

STATIC_DIR = Path(__file__).parent / "static"


class QueryIn(BaseModel):
    text: str
    threshold: float | None = None


class WithdrawIn(BaseModel):
    item_id: str


def create_app(service: FederatedSearchService | None = None) -> FastAPI:
    svc = service or FederatedSearchService()
    app = FastAPI(title="联合检索榜")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/queries")
    def queries():
        return {"queries": REPLAY_QUERIES}

    @app.get("/api/seats")
    def seats():
        out = []
        for sid, seat in svc.seats.items():
            ds = seat.dataset
            batches = ds.batches()
            out.append(
                {
                    "seat_id": sid,
                    "name": ds.name,
                    "items": ds.n_items,
                    "batch_size": ds.batch_size,
                    "batch_count": len(batches),
                    "tail_size": len(batches[-1]),
                    "online": seat.online,
                    "transport_delay_ms": seat.transport_delay_ms,
                    "withdrawn_count": len(ds.withdrawn),
                }
            )
        return {"seats": out}

    @app.post("/api/query")
    def submit(body: QueryIn):
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "查询词不能为空")
        return {"query_id": svc.submit_query(text, body.threshold)}

    @app.get("/api/query/{qid}")
    def snapshot(qid: str):
        if qid not in svc.sessions:
            raise HTTPException(404, "未知查询")
        return svc.snapshot(qid)

    @app.get("/api/export/{qid}")
    def export(qid: str):
        if qid not in svc.sessions:
            raise HTTPException(404, "未知查询")
        return svc.export_selection(qid)

    @app.post("/api/seats/{sid}/disconnect")
    def disconnect(sid: str):
        if sid not in svc.seats:
            raise HTTPException(404, "未知馆席")
        svc.disconnect_seat(sid)
        return {"ok": True}

    @app.post("/api/seats/{sid}/reconnect")
    def reconnect(sid: str):
        if sid not in svc.seats:
            raise HTTPException(404, "未知馆席")
        svc.reconnect_seat(sid)
        return {"ok": True}

    @app.post("/api/withdraw")
    def withdraw(body: WithdrawIn):
        try:
            mid, s = body.item_id.split("-")
            seq = int(s)
            ds = svc.datasets[mid]
            if not 0 <= seq < ds.n_items:
                raise ValueError
        except (KeyError, ValueError):
            raise HTTPException(400, "藏号格式应为 M1-00001")
        svc.register_withdrawal(mid, seq)
        return {"ok": True, "withdrawn_count": len(ds.withdrawn)}

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
