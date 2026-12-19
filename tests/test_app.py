from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.app import EXAMPLE_DESCRIPTIONS, TicketStore, create_app
from src.config import CATEGORY_NAMES, SEVERITY_NAMES

VALID_TICKET = {
    "text": "第一食堂一楼洗手池下水道堵了",
    "location": "第一食堂一楼",
    "facility": "下水道",
    "category": "水管维修",
    "severity": "normal",
    "reporter": "张三",
    "phone": "13800000000",
}


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_error"] is None


def test_extract_returns_prediction(client, fake_extractor):
    response = client.post("/api/extract", json={"text": "第一食堂一楼的下水道堵了"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["category"] == "水管维修"
    assert payload["severity_key"] == "normal"
    assert payload["location"] == "第一食堂一楼"
    assert fake_extractor.calls == ["第一食堂一楼的下水道堵了"]


def test_extract_validates_text_length(client):
    assert client.post("/api/extract", json={"text": ""}).status_code == 422
    assert client.post("/api/extract", json={"text": "   "}).status_code == 422
    assert client.post("/api/extract", json={"text": "长" * 129}).status_code == 422
    assert client.post("/api/extract", json={}).status_code == 422


def test_extract_without_model_returns_503(tmp_path):
    app = create_app(extractor=None, tickets_file=tmp_path / "tickets.json")
    # Pretend loading already failed so the lifespan does not read a checkpoint.
    app.state.model_error = "checkpoint missing"
    with TestClient(app) as client:
        response = client.post("/api/extract", json={"text": "灯管坏了"})
    assert response.status_code == 503
    assert "模型尚未加载" in response.json()["detail"]


def test_examples_endpoint(client):
    response = client.get("/api/examples")
    assert response.status_code == 200
    assert response.json() == EXAMPLE_DESCRIPTIONS
    assert len(response.json()) >= 5


def test_frontend_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "校园智能报修系统" in response.text
    assert "app.js" in response.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200


def test_submit_creates_ticket_and_persists(client, tmp_path):
    response = client.post("/api/submit", json=VALID_TICKET)
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["id"]) == 8
    assert payload["status"] == "pending"
    assert payload["message"] == "报修提交成功！"
    assert payload["category"] == "水管维修"
    assert payload["severity"] == "普通"
    assert payload["reporter"] == "张三"

    tickets = client.get("/api/tickets").json()
    assert len(tickets) == 1
    assert tickets[0]["id"] == payload["id"]

    stats = client.get("/api/stats").json()
    assert stats["total"] == 1
    assert stats["by_category"]["水管维修"] == 1
    assert stats["by_severity"]["普通"] == 1

    store = TicketStore(tmp_path / "tickets.json")
    assert store.recent()[0]["id"] == payload["id"]


def test_submit_twice_is_newest_first_and_stats_accumulate(client):
    first = client.post("/api/submit", json=VALID_TICKET).json()
    second = client.post(
        "/api/submit",
        json={**VALID_TICKET, "category": "电力维修", "severity": "紧急"},
    ).json()
    assert first["id"] != second["id"]
    tickets = client.get("/api/tickets").json()
    assert [ticket["id"] for ticket in tickets] == [second["id"], first["id"]]
    stats = client.get("/api/stats").json()
    assert stats["total"] == 2
    assert stats["by_category"]["水管维修"] == 1
    assert stats["by_category"]["电力维修"] == 1
    assert stats["by_severity"]["紧急"] == 1
    assert stats["by_severity"]["普通"] == 1
    assert client.get("/api/tickets?limit=1").json()[0]["id"] == second["id"]


def test_submit_accepts_keys_and_trims_strings(client):
    payload = {
        **VALID_TICKET,
        "text": "  第一食堂一楼洗手池下水道堵了  ",
        "location": "  第一食堂一楼  ",
        "facility": "  下水道  ",
        "category": "plumbing",
        "severity": "urgent",
    }
    response = client.post("/api/submit", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["location"] == "第一食堂一楼"
    assert body["facility"] == "下水道"
    assert body["text"] == "第一食堂一楼洗手池下水道堵了"
    assert body["category"] == "水管维修"
    assert body["severity"] == "紧急"


@pytest.mark.parametrize(
    "patch",
    [
        {"text": ""},
        {"text": "长" * 129},
        {"location": ""},
        {"facility": ""},
        {"location": "长" * 65},
        {"category": "不存在的分类"},
        {"severity": "很着急"},
        {"reporter": "名" * 33},
        {"phone": "1" * 33},
    ],
)
def test_submit_validation_errors(client, patch):
    response = client.post("/api/submit", json={**VALID_TICKET, **patch})
    assert response.status_code == 422


def test_stats_initial_shape(client):
    stats = client.get("/api/stats").json()
    assert stats["total"] == 0
    assert list(stats["by_category"]) == CATEGORY_NAMES
    assert list(stats["by_severity"]) == SEVERITY_NAMES
    assert all(value == 0 for value in stats["by_category"].values())
    assert all(value == 0 for value in stats["by_severity"].values())


def test_tickets_limit_validation(client):
    assert client.get("/api/tickets?limit=0").status_code == 422
    assert client.get("/api/tickets?limit=101").status_code == 422
    assert client.get("/api/tickets?limit=100").status_code == 200
