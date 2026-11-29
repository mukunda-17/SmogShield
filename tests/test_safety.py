import pytest
from pydantic import ValidationError

from app.cache import TTLCache
from app.config import Settings
from app.models import Profile
from app.safety import KillSwitch, RateLimiter, RunRegistry, detect_emergency


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize("text", ["my son can't breathe", "Chest pain since morning", "दादी बेहोश हो गईं"])
def test_emergency_detected(text):
    assert detect_emergency(text)


@pytest.mark.parametrize("text", ["", "my kid coughs a bit", "we live near a highway"])
def test_non_emergency_ignored(text):
    assert not detect_emergency(text)


def test_kill_switch_toggles_with_reason():
    ks = KillSwitch(enabled=True)
    ks.set(enabled=False, reason="maintenance")
    assert not ks.enabled
    assert ks.reason == "maintenance"
    ks.set(enabled=True)
    assert ks.enabled
    assert ks.reason == ""


def test_run_registry_is_bounded():
    reg = RunRegistry(max_runs=3)
    for i in range(5):
        reg.cancel(str(i))
    assert not reg.is_cancelled("0")
    assert reg.is_cancelled("4")
    reg.clear("4")
    assert not reg.is_cancelled("4")


def test_rate_limiter_window():
    clock = FakeClock()
    rl = RateLimiter(limit=2, window_seconds=60, clock=clock)
    assert rl.allow("a")
    assert rl.allow("a")
    assert not rl.allow("a")
    assert rl.allow("b")
    clock.now = 61
    assert rl.allow("a")


def test_rate_limiter_bounds_clients():
    rl = RateLimiter(limit=1, max_clients=2)
    for key in "abc":
        rl.allow(key)
    assert len(rl._hits) == 2


def test_ttl_cache_expiry_and_eviction():
    clock = FakeClock()
    cache = TTLCache(max_items=2, ttl_seconds=10, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    assert cache.get("a") is None
    assert len(cache) == 2
    clock.now = 11
    assert cache.get("b") is None


def test_profile_rejects_bad_input():
    with pytest.raises(ValidationError):
        Profile(latitude=200, longitude=0)
    with pytest.raises(ValidationError):
        Profile(latitude=0, longitude=0, notes="x" * 301)
    with pytest.raises(ValidationError):
        Profile(latitude=0, longitude=0, unexpected="field")


def test_profile_sanitises_text_and_dedupes_members():
    p = Profile(latitude=0, longitude=0, notes="hi\x00\x1b there", members=["child", "child"])
    assert p.notes == "hi there"
    assert [m.value for m in p.members] == ["child"]


def test_settings_clamp_and_parse(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_STEPS", "999")
    monkeypatch.setenv("AGENT_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "abc")
    s = Settings.from_env(env_file=None)
    assert s.agent_max_steps == 12
    assert s.agent_enabled is False
    assert s.rate_limit_per_minute == 20
