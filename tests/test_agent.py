"""Agent loop + kill-switch behaviour, with fake LLMs and a fake upstream."""

import asyncio
import uuid

import httpx
import pytest

from app.agent import SmogAgent
from app.air_quality import AirQualityClient
from app.llm import LLMError
from app.models import Profile
from app.safety import KillSwitch, RunRegistry
from tests.conftest import BASE_PROFILE, make_upstream


def call(name, **args):
    return {"role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]}


def text(t):
    return {"role": "model", "parts": [{"text": t}]}


class ScriptedLLM:
    """Returns scripted contents in order; repeats the last one when exhausted."""

    def __init__(self, *responses, delay=0.0):
        self.responses = list(responses)
        self.delay = delay
        self.calls = 0

    async def generate(self, system, contents, tools):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        item = self.responses[min(self.calls - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


def build(llm=None, enabled=True, timeout=10, max_steps=6, upstream=None, runs=None):
    http = httpx.AsyncClient(transport=upstream or make_upstream())
    return SmogAgent(
        AirQualityClient(http),
        KillSwitch(enabled=enabled),
        runs or RunRegistry(),
        max_steps=max_steps,
        timeout_seconds=timeout,
        llm=llm,
    )


def run(agent, profile=None, run_id=None):
    return asyncio.run(agent.run(run_id or str(uuid.uuid4()), Profile(**(profile or BASE_PROFILE))))


def tools_called(result):
    return [s["detail"].split("(")[0] for s in result["trace"] if s["kind"] == "tool"]


def test_rule_policy_completes_full_plan():
    result = run(build())
    assert result["status"] == "completed"
    assert tools_called(result) == [
        "get_air_quality",
        "assess_household_risk",
        "find_clean_air_windows",
        "plan_actions",
    ]
    assert result["air"]["us_aqi"] == 225
    assert result["actions"]
    assert result["narrative"]
    assert result["impact"]["cigarettes_avoided_week"] > 0


def test_rule_policy_skips_forecast_when_air_is_good():
    result = run(build(upstream=make_upstream(pm_profile=[8] * 48, aqi=30)))
    assert "find_clean_air_windows" not in tools_called(result)
    assert result["risk"]["level"] == "low"


def test_global_kill_switch_blocks_run():
    result = run(build(enabled=False))
    assert result["status"] == "disabled"
    assert result["trace"] == []
    assert result["actions"] == []


def test_emergency_guardrail_halts_before_any_tool():
    result = run(build(), {**BASE_PROFILE, "notes": "my daughter can't breathe"})
    assert result["status"] == "emergency"
    assert "emergency" in result["narrative"].lower()
    assert tools_called(result) == []


def test_user_stop_cancels_mid_llm_call():
    runs = RunRegistry()
    agent = build(llm=ScriptedLLM(call("get_air_quality"), delay=5), runs=runs)
    run_id = str(uuid.uuid4())

    async def scenario():
        task = asyncio.create_task(agent.run(run_id, Profile(**BASE_PROFILE)))
        await asyncio.sleep(0.3)
        runs.cancel(run_id)
        return await asyncio.wait_for(task, timeout=2)  # must stop well before the 5 s LLM call

    result = asyncio.run(scenario())
    assert result["status"] == "cancelled"


def test_deadline_stops_slow_llm_but_still_returns_plan():
    result = run(build(llm=ScriptedLLM(call("get_air_quality"), delay=3), timeout=0.5))
    assert result["status"] == "timeout"
    assert result["actions"]  # completeness fallback ran


def test_loop_guard_blocks_repeated_tool():
    result = run(build(llm=ScriptedLLM(call("get_air_quality"))))
    assert result["status"] == "loop_guard"
    assert tools_called(result).count("get_air_quality") == 2


def test_step_budget_enforced():
    llm = ScriptedLLM(call("get_air_quality"), call("assess_household_risk"), call("find_clean_air_windows"))
    result = run(build(llm=llm, max_steps=2))
    assert result["status"] == "step_limit"
    assert len(tools_called(result)) == 2


def test_unknown_tool_is_blocked():
    result = run(build(llm=ScriptedLLM(call("delete_everything"))))
    assert result["status"] == "blocked"
    assert result["actions"]  # still gives the family a plan


def test_llm_failure_degrades_to_rules():
    result = run(build(llm=ScriptedLLM(LLMError("boom"))))
    assert result["status"] == "degraded"
    assert "plan_actions" in tools_called(result)


def test_llm_must_ground_answer_in_plan_actions():
    llm = ScriptedLLM(
        call("get_air_quality"),
        text("ungrounded answer"),
        call("plan_actions", focus=["indoor"]),
        text("Grounded answer"),
    )
    result = run(build(llm=llm))
    assert result["status"] == "completed"
    assert result["narrative"] == "Grounded answer"
    assert result["actions"][0]["category"] == "indoor"
    assert any(s["kind"] == "guardrail" for s in result["trace"])


def test_upstream_outage_reported_cleanly():
    result = run(build(upstream=make_upstream(fail=True)))
    assert result["status"] == "data_unavailable"
    assert "unavailable" in result["narrative"].lower()


@pytest.mark.parametrize("lang", ["hi", "es"])
def test_language_reaches_llm_prompt(lang):
    seen = {}

    class Spy(ScriptedLLM):
        async def generate(self, system, contents, tools):
            seen["system"] = system
            return await super().generate(system, contents, tools)

    run(build(llm=Spy(text("ok"))), {**BASE_PROFILE, "language": lang})
    assert {"hi": "Hindi", "es": "Spanish"}[lang] in seen["system"]
