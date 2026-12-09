"""馆席状态机（等待返回 / 断线重算中 / 已返回 / 已查完·无匹配）与 HTTP API 冒烟。"""
import time

from fastapi.testclient import TestClient

from federated_ranking.api import create_app
from federated_ranking.queries import REPLAY_QUERIES
from federated_ranking.session import LocalResult, QuerySession, SeatStatus


def test_session_status_machine():
    s = QuerySession("t1", "q", ["A", "B"], 0.5)
    assert s.status["A"] == SeatStatus.PENDING and not s.done

    assert s.submit("A", LocalResult(1, [], 0))  # 查完但无匹配
    assert s.status["A"] == SeatStatus.DONE_EMPTY and not s.done

    assert s.submit("B", LocalResult(1, [("B-00001", 0.9)], 1))
    assert s.status["B"] == SeatStatus.DONE and s.done
    assert s.board == [("B-00001", 0.9)]

    s.invalidate("B")  # 断线：旧贡献立即下榜
    assert s.status["B"] == SeatStatus.RECOMPUTING
    assert not s.done and s.board == []

    assert not s.submit("B", LocalResult(1, [("B-00002", 0.8)], 1))  # 旧代次迟到
    assert s.stale_dropped["B"] == 1

    assert s.submit("B", LocalResult(2, [("B-00003", 0.7)], 1))
    assert s.done and s.board == [("B-00003", 0.7)]


def _wait_done(client, qid, timeout=10.0):
    deadline = time.time() + timeout
    while True:
        snap = client.get(f"/api/query/{qid}").json()
        if snap["done"]:
            return snap
        assert time.time() < deadline, "等待榜单齐活超时"
        time.sleep(0.05)


def test_api_end_to_end(service):
    client = TestClient(create_app(service))

    seats = client.get("/api/seats").json()["seats"]
    assert len(seats) == 4
    assert {s["seat_id"]: s["tail_size"] for s in seats}["M4"] == 1

    qid = client.post("/api/query", json={"text": REPLAY_QUERIES[1], "threshold": 0.2}).json()["query_id"]
    snap = _wait_done(client, qid)
    assert len(snap["board"]) == 5
    assert {s["status"] for s in snap["seats"]} <= {"done", "done_empty"}
    assert all(len(s["top5"]) <= 5 for s in snap["seats"])
    assert all(s["status_label"] in ("已返回", "已查完·无匹配") for s in snap["seats"])

    exp = client.get(f"/api/export/{qid}").json()
    assert exp["complete"] and len(exp["selected"]) == 5
    assert [e["item_id"] for e in exp["selected"]] == [e["item_id"] for e in snap["board"]]

    # 阈值拉到 0.99：四馆全部「已查完·无匹配」，与「等待返回」明确区分
    qid2 = client.post("/api/query", json={"text": "绝版孤本青铜器", "threshold": 0.99}).json()["query_id"]
    snap2 = _wait_done(client, qid2)
    assert snap2["board"] == []
    assert all(s["status"] == "done_empty" for s in snap2["seats"])
    assert all(s["status_label"] == "已查完·无匹配" for s in snap2["seats"])
