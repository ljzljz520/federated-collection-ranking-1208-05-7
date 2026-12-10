"""FastAPI 工作台冒烟与实时流程接口测试。"""
from fastapi.testclient import TestClient

from crate_workbench.api import create_app


def test_index_and_health():
    with TestClient(create_app()) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "按货照编箱工作台" in r.text
        h = client.get("/api/health").json()
        assert h["ok"] is True and h["current_model"] == 0


def test_world_endpoint():
    with TestClient(create_app()) as client:
        w = client.get("/api/world").json()
        assert w["n_items"] == 96 and w["n_crates"] == 12
        assert w["hard_items"] == ["EXH-0014", "EXH-0061"]
        assert w["wrong_seals"] == {"EXH-0007": "EXH-0031", "EXH-0023": "EXH-0054"}
        assert w["routing"]["tail_sizes"] == {"H1": 24, "H2": 1}
        assert len(w["routing"]["split_crates"]) == 12


def test_live_flow_ingest_update_plan_seal_snapshot():
    with TestClient(create_app()) as client:
        stats = client.post("/api/receipts/ingest").json()["ledger_stats"]
        assert stats["unique_photos"] == 192
        assert stats["duplicate_receipts"] == 16

        up = client.post("/api/model/update", json={"mode": "sharded"}).json()
        assert up["version"] == 1 and up["checksum"].startswith("sha256:")

        versions = client.get("/api/model/versions").json()
        assert versions["current_version"] == 1
        assert len(versions["versions"]) == 2

        plan = client.post("/api/plan").json()
        assert plan["review_pool"] == ["EXH-0014", "EXH-0061"]
        assert [m["slot_item_id"] for m in plan["mispacks"]] == ["EXH-0045"]
        assert len(plan["sealable_crates"]) == 9

        pre = client.get("/api/snapshot/pre_seal").json()
        assert pre["counts"]["crates_sealed"] == 0

        # 强封留箱必须 409
        r = client.post("/api/crates/seal", json={"crate_idxs": [1, 5, 7]})
        assert r.status_code == 409

        sealed = client.post("/api/crates/seal", json={}).json()
        assert len(sealed["sealed"]) == 9

        post = client.get("/api/snapshot/post_seal").json()
        assert post["counts"]["crates_sealed"] == 9
        assert post["counts"]["sealed_items"] == 72

        # 直接改箱单在 HTTP 层没有接口，但补正接口可用且原单仍在
        corr = client.post("/api/corrections", json={
            "manifest_id": sealed["manifest_ids"][0],
            "reason": "测试补正",
            "changes": [{"type": "seal_label_correction"}],
            "model_version": 1,
        }).json()
        assert corr["manifest_id"] == sealed["manifest_ids"][0]
        mans = client.get("/api/manifests").json()
        assert len(mans["manifests"]) == 9 and len(mans["corrections"]) == 1

        # 旧版本货号晚交被守卫拒收
        stale = client.post("/api/worker/stale-submit",
                            json={"seat_id": "late", "model_version": 0, "records": []}).json()
        assert stale["accepted"] is False
        assert stale["stale_dropped"] == 1


def test_equivalence_endpoint():
    with TestClient(create_app()) as client:
        r = client.post("/api/acceptance/equivalence")
        assert r.status_code == 200
        rep = r.json()
        assert rep["passed"] is True
        assert rep["max_item_confidence_err"] <= 0.0003
        assert rep["review_pool_central"] == ["EXH-0014", "EXH-0061"]


def test_invalid_update_mode():
    with TestClient(create_app()) as client:
        client.post("/api/receipts/ingest")
        r = client.post("/api/model/update", json={"mode": "bogus"})
        assert r.status_code == 400
