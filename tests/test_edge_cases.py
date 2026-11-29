"""Edge cases and failure paths: degraded upstreams, budgets, caches, config parsing."""

import asyncio
import os
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent import AgentState, Toolbox, fallback_narrative
from app.air_quality import AirDataError, AirQualityClient, AirSnapshot, HourPoint
from app.cache import TTLCache
from app.config import Settings, _load_dotenv
from app.health import household_risk, next_hours, smog_trap
from app.llm import GeminiClient, LLMError
from app.main import create_app
from app.models import Member, Profile
from app.planner import plan_actions
from tests.conftest import BASE_PROFILE, _hourly, make_upstream
from tests.test_agent import ScriptedLLM, build, call, run, text


def _snapshot(points: list[HourPoint]) -> AirSnapshot:
    return AirSnapshot(28.6, 77.2, "GMT", 0, 120, 50, 80, 30, 20, hourly=points)


def _now_hour() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:00")


# ------------------------------------------------------------------ agent loop
def test_toolbox_lists_only_allow_listed_tools():
    tools = Toolbox(AirQualityClient(httpx.AsyncClient(transport=make_upstream())))
    assert tools.names == ["get_air_quality", "find_clean_air_windows", "assess_household_risk", "plan_actions"]


def test_loop_ends_cleanly_when_iterations_run_out():
    # Every LLM call fails, so the agent degrades and the rule policy gets the remaining step.
    result = run(build(llm=ScriptedLLM(LLMError("down")), max_steps=1))
    assert result["status"] == "degraded"
    assert result["actions"]  # completeness pass still produced a plan
    assert any(step["kind"] == "auto" for step in result["trace"])


def test_global_kill_switch_halts_a_run_in_flight():
    agent = build(llm=ScriptedLLM(text("never used"), delay=2))

    async def scenario():
        task = asyncio.create_task(agent.run(str(uuid.uuid4()), Profile(**BASE_PROFILE)))
        await asyncio.sleep(0.3)
        agent._kill.set(enabled=False, reason="maintenance")  # simulate the admin endpoint
        return await task

    result = asyncio.run(scenario())
    assert result["status"] == "killed"
    assert "maintenance" in result["narrative"]


def test_timeout_with_failing_upstream_still_returns_guidance():
    agent = build(llm=ScriptedLLM(text("slow"), delay=3), timeout=0.4, upstream=make_upstream(fail=True))
    result = run(agent)
    assert result["status"] == "timeout"
    assert any(step["kind"] == "error" for step in result["trace"])
    assert "unavailable" in result["narrative"]


def test_unknown_tool_is_blocked():
    result = run(build(llm=ScriptedLLM(call("delete_everything"))))
    assert result["status"] == "blocked"


# ------------------------------------------------------------- narrative text
def _state(air=None, risk=None, actions=None) -> AgentState:
    state = AgentState(profile=Profile(**BASE_PROFILE))
    state.obs.update({k: v for k, v in {"air": air, "risk": risk, "actions": actions}.items() if v is not None})
    return state


def test_fallback_narrative_without_data():
    assert "unavailable" in fallback_narrative(_state())


def test_fallback_narrative_with_unknown_aqi_and_mixed_impacts():
    actions = [
        {"title": "Carpool", "cigarettes_avoided_week": 0, "co2_saved_kg_week": 4.2},
        {"title": "Medicines ready", "cigarettes_avoided_week": 0, "co2_saved_kg_week": 0},
    ]
    story = fallback_narrative(_state({"us_aqi": None}, {"most_vulnerable": "child"}, actions))
    assert "general guidance" in story
    assert "4.2 kg CO₂" in story
    assert "reduces risk" in story


# --------------------------------------------------------------- health logic
def test_next_hours_skips_malformed_timestamps():
    snap = _snapshot([HourPoint("not-a-time", 10, 40), HourPoint(_now_hour(), 12, 45)])
    assert [p.pm2_5 for p in next_hours(snap)] == [12]


@pytest.mark.parametrize(
    ("trapped", "expected"),
    [(5, "Partly stagnant"), (0, "mixing well")],
)
def test_smog_trap_explanations(trapped, expected):
    start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    points = [
        HourPoint(t, 50, 100, boundary_layer_m=150 if i < trapped else 900, wind_kmh=3)
        for i, t in enumerate(_hourly(start, 24))
    ]
    result = smog_trap(_snapshot(points))
    assert expected in result["explanation"]
    assert result["trapped_hours"] == trapped


def test_unknown_aqi_gives_moderate_caution():
    risk = household_risk(None, [Member.child])
    assert risk["level"] == "moderate"
    assert risk["aqi_band"]["key"] == "unknown"


def test_medical_plan_for_heart_and_lung_conditions():
    profile = Profile(**{**BASE_PROFILE, "members": ["respiratory"]})
    ids = [a["id"] for a in plan_actions(profile, 160, 60, 220, household_risk(225, profile.members), limit=20)]
    assert "medical_plan" in ids


# ------------------------------------------------------------- upstream client
def _client(handler) -> AirQualityClient:
    return AirQualityClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_snapshot_is_cached_and_weather_is_optional():
    calls = []
    upstream = make_upstream()

    def handler(request):
        calls.append(request.url.host)
        if request.url.host.startswith("api.open-meteo"):
            return httpx.Response(500)  # weather down: smog-trap data becomes unavailable, AQI still works
        return upstream.handle_request(request)

    client = _client(handler)
    first = asyncio.run(client.snapshot(28.611, 77.209))
    second = asyncio.run(client.snapshot(28.612, 77.208))  # same ~1 km cell
    assert first is second
    assert first.hourly[0].boundary_layer_m is None
    assert len(calls) == 2


def test_geocode_cache_and_failure():
    client = AirQualityClient(httpx.AsyncClient(transport=make_upstream()))
    first = asyncio.run(client.geocode("Delhi"))
    assert asyncio.run(client.geocode("delhi")) is first
    with pytest.raises(AirDataError):
        asyncio.run(_client(lambda r: httpx.Response(503)).geocode("Delhi"))


def test_geocode_endpoint_reports_upstream_outage():
    settings = Settings(rate_limit_per_minute=100)
    app = create_app(settings, http=httpx.AsyncClient(transport=make_upstream(fail=True)))
    with TestClient(app) as client:
        assert client.get("/api/geocode", params={"q": "Delhi"}).status_code == 503


def test_app_creates_and_closes_its_own_http_client():
    with TestClient(create_app(Settings())) as client:
        assert client.get("/api/health").json()["status"] == "ok"


# ----------------------------------------------------------------- llm client
def test_llm_timeout_is_retried_then_reported(monkeypatch):
    monkeypatch.setattr("app.llm.RETRY_DELAY_SECONDS", 0)
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    llm = GeminiClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "k", "m")
    with pytest.raises(LLMError, match="timed out"):
        asyncio.run(llm.generate("sys", [], []))
    assert len(calls) == 2


# ------------------------------------------------------------ cache and config
def test_cache_hit_refreshes_recency():
    cache = TTLCache(max_items=2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # "a" becomes most recent
    cache.set("c", 3)  # evicts "b", not "a"
    assert cache.get("a") == 1
    assert cache.get("b") is None


def test_dotenv_loader_ignores_comments_and_missing_files(tmp_path, monkeypatch):
    _load_dotenv(tmp_path / "missing.env")  # no error
    env = tmp_path / ".env"
    env.write_text("# comment\n\nnot-a-pair\nsmog_test_key='value' # trailing\n", encoding="utf-8")
    monkeypatch.delenv("SMOG_TEST_KEY", raising=False)
    _load_dotenv(env)
    assert os.environ.pop("SMOG_TEST_KEY") == "value"
