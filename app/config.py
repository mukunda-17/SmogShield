"""Application settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, never overrides real env vars."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip().upper(), value.strip().strip("'\""))


def _bool(value: str | None, *, default: bool) -> bool:
    """Parse a truthy env value."""
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(value: str | None, default: int, low: int, high: int) -> int:
    """Parse an int env value and clamp it to [low, high]."""
    try:
        parsed = int(value) if value else default
    except ValueError:
        parsed = default
    return max(low, min(high, parsed))


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    agent_enabled: bool = True
    agent_max_steps: int = 6
    agent_timeout_seconds: int = 30
    admin_token: str = ""
    rate_limit_per_minute: int = 20

    @property
    def llm_available(self) -> bool:
        """Whether a Gemini key is configured."""
        return bool(self.gemini_api_key)

    @classmethod
    def from_env(cls, env_file: Path | None = Path(".env")) -> Settings:
        """Read settings from the environment, after loading `env_file` if present."""
        if env_file is not None:
            _load_dotenv(env_file)
        env = os.environ
        return cls(
            gemini_api_key=env.get("GEMINI_API_KEY") or env.get("GEMINI_KEY", ""),
            gemini_model=env.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            agent_enabled=_bool(env.get("AGENT_ENABLED"), default=True),
            agent_max_steps=_int(env.get("AGENT_MAX_STEPS"), 6, 1, 12),
            agent_timeout_seconds=_int(env.get("AGENT_TIMEOUT_SECONDS"), 30, 5, 60),
            admin_token=env.get("ADMIN_TOKEN", ""),
            rate_limit_per_minute=_int(env.get("RATE_LIMIT_PER_MINUTE"), 20, 1, 600),
        )
