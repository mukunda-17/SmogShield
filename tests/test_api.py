import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import BASE_PROFILE, make_upstream


@pytest.fixture
def make_client():
    clients = []

    def factory(**overrides):
        settings = Settings(**{"rate_limit_per_minute": 100, **overrides})
        client = TestClient(create_app(settings, http=httpx.AsyncClient(transport=make_upstream())))
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.__exit__(None, None, None)


def body(**profile):
    return {"run_id": str(uuid.uuid4()), "profile": {**BASE_PROFILE, **profile}}


def test_health_reports_mode(make_client):
    data = make_client().get("/api/health").json()
    assert data["status"] == "ok"
    assert data["agent_enabled"] is True
    assert data["llm"] == "rule-based"


def test_index_and_security_headers(make_client):
    res = make_client().get("/")
    assert res.status_code == 200
    assert "SmogShield" in res.text
    assert "default-src 'self'" in res.headers["content-security-policy"]
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert "object-src 'none'" in res.headers["content-security-policy"]
    assert res.headers["cross-origin-resource-policy"] == "same-origin"
    assert res.headers["strict-transport-security"].startswith("max-age=")
    assert "camera=()" in res.headers["permissions-policy"]


def test_api_responses_are_not_cached(make_client):
    assert make_client().get("/api/health").headers["cache-control"] == "no-store"


def test_geocode(make_client):
    res = make_client().get("/api/geocode", params={"q": "Delhi"})
    assert res.status_code == 200
    assert res.json()["results"][0]["country"] == "India"
    assert res.headers["cache-control"] == "no-store"


def test_geocode_validates_query(make_client):
    assert make_client().get("/api/geocode", params={"q": "x"}).status_code == 422


def test_agent_run_returns_plan(make_client):
    res = make_client().post("/api/agent/run", json=body())
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert len(data["actions"]) >= 5
    assert data["myths"]


@pytest.mark.parametrize(
    "bad",
    [
        {"latitude": 999},
        {"commute": "rocket"},
        {"members": ["alien"]},
        {"notes": "x" * 400},
        {"evil": "extra"},
    ],
)
def test_agent_run_rejects_invalid_profiles(make_client, bad):
    assert make_client().post("/api/agent/run", json=body(**bad)).status_code == 422


def test_agent_run_rejects_non_uuid_run_id(make_client):
    payload = body()
    payload["run_id"] = "../../etc"
    assert make_client().post("/api/agent/run", json=payload).status_code == 422


def test_cancel_endpoint(make_client):
    run_id = str(uuid.uuid4())
    res = make_client().post(f"/api/agent/runs/{run_id}/cancel")
    assert res.json() == {"run_id": run_id, "cancelled": True}


def test_admin_kill_switch_hidden_without_token(make_client):
    assert make_client().post("/api/admin/kill-switch", json={"enabled": False}).status_code == 404


def test_admin_kill_switch_requires_valid_token_and_halts_agent(make_client):
    client = make_client(admin_token="s3cret")
    url = "/api/admin/kill-switch"
    assert client.post(url, json={"enabled": False}, headers={"X-Admin-Token": "nope"}).status_code == 401
    assert client.post(url, json={"enabled": False}, headers={"X-Admin-Token": "s3cret"}).json() == {
        "agent_enabled": False
    }
    assert client.post("/api/agent/run", json=body()).json()["status"] == "disabled"
    assert client.get("/api/health").json()["agent_enabled"] is False


def test_rate_limit(make_client):
    client = make_client(rate_limit_per_minute=2)
    codes = [client.post(f"/api/agent/runs/{uuid.uuid4()}/cancel").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_oversized_body_rejected(make_client):
    res = make_client().post(
        "/api/agent/run", content=b"{" + b" " * 9000 + b"}", headers={"content-type": "application/json"}
    )
    assert res.status_code == 413
