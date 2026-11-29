"""Validated request/response schemas. All user input passes through these models."""

from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Commute(StrEnum):
    """Main way the household gets around."""

    car = "car"
    motorbike = "motorbike"
    bus = "bus"
    metro = "metro"
    cycle = "cycle"
    walk = "walk"
    work_from_home = "work_from_home"


class Member(StrEnum):
    """Household member types, used to judge sensitivity to smog."""

    child = "child"
    elderly = "elderly"
    respiratory = "respiratory"  # asthma / COPD
    heart = "heart"
    pregnant = "pregnant"
    outdoor_worker = "outdoor_worker"
    healthy_adult = "healthy_adult"


class Language(StrEnum):
    """Languages the agent can answer in."""

    en = "en"
    hi = "hi"
    bn = "bn"
    ta = "ta"
    mr = "mr"
    ur = "ur"
    es = "es"
    zh = "zh"


class Profile(BaseModel):
    """Household / lifestyle context the agent tailors advice to."""

    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    place_name: str = Field(default="", max_length=80)
    members: list[Member] = Field(default_factory=lambda: [Member.healthy_adult], max_length=7)
    commute: Commute = Commute.car
    commute_km: float = Field(default=10, ge=0, le=200)
    has_purifier: bool = False
    budget_low: bool = True
    language: Language = Language.en
    simple_language: bool = False
    notes: str = Field(default="", max_length=300)

    @field_validator("place_name", "notes")
    @classmethod
    def _strip_control_chars(cls, value: str) -> str:
        """Drop control characters so they cannot reach prompts or logs."""
        return "".join(ch for ch in value if ch.isprintable()).strip()

    @field_validator("members")
    @classmethod
    def _dedupe(cls, value: list[Member]) -> list[Member]:
        """Remove duplicates, defaulting to one healthy adult."""
        return list(dict.fromkeys(value)) or [Member.healthy_adult]


class AgentRunRequest(BaseModel):
    """Body of POST /api/agent/run; `run_id` lets the client STOP this run."""

    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    profile: Profile


class KillSwitchRequest(BaseModel):
    """Body of POST /api/admin/kill-switch."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
