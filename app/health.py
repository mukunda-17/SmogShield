"""Pure, deterministic health-risk logic. No I/O — trivially unit-testable."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from app.air_quality import AirSnapshot, HourPoint
from app.models import Member

JSON = dict[str, Any]

# Berkeley Earth: breathing 22 µg/m³ of PM2.5 for 24 h ≈ smoking one cigarette.
PM25_PER_CIGARETTE = 22.0
WHO_PM25_24H_GUIDELINE = 15.0

AQI_BANDS: tuple[tuple[int, str, str], ...] = (
    (50, "Good", "good"),
    (100, "Moderate", "moderate"),
    (150, "Unhealthy for sensitive groups", "usg"),
    (200, "Unhealthy", "unhealthy"),
    (300, "Very unhealthy", "very_unhealthy"),
    (10_000, "Hazardous", "hazardous"),
)

SENSITIVITY: dict[Member, int] = {
    Member.respiratory: 3,
    Member.heart: 3,
    Member.child: 2,
    Member.elderly: 2,
    Member.pregnant: 2,
    Member.outdoor_worker: 2,
    Member.healthy_adult: 0,
}

RISK_LEVELS = ("low", "moderate", "high", "severe")
MAX_RISK = len(RISK_LEVELS) - 1
FORECAST_HOURS = 24
# Smog-trap physics: a shallow mixing layer and calm wind keep emissions near the ground.
TRAP_BOUNDARY_LAYER_M = 300
TRAP_WIND_KMH = 8
TRAP_STAGNANT_PCT, TRAP_PARTLY_PCT = 50, 20
# Sensitivity scores (see SENSITIVITY) and AQI band indexes used by the risk rules.
SENSITIVE, VERY_SENSITIVE = 2, 3
BAND_MODERATE, BAND_USG = 1, 2
SEEK_CARE_SIGNS = (
    "Breathlessness or wheezing that does not settle with rest or usual inhaler",
    "Chest pain or tightness, palpitations",
    "Bluish lips, confusion or unusual drowsiness",
)


def aqi_band(aqi: float | None) -> JSON:
    """US EPA AQI band (index 0-5, label, key); index -1 when AQI is unknown."""
    if aqi is None:
        return {"index": -1, "label": "Unknown", "key": "unknown"}
    for index, (upper, label, key) in enumerate(AQI_BANDS):
        if aqi <= upper:
            return {"index": index, "label": label, "key": key}
    return {"index": len(AQI_BANDS) - 1, "label": "Hazardous", "key": "hazardous"}  # pragma: no cover


def local_now(snapshot: AirSnapshot, now_utc: datetime | None = None) -> datetime:
    """Current wall-clock time at the snapshot's location (naive, like Open-Meteo timestamps)."""
    now_utc = now_utc or datetime.now(UTC)
    return (now_utc + timedelta(seconds=snapshot.utc_offset_seconds)).replace(tzinfo=None)


def next_hours(snapshot: AirSnapshot, hours: int = FORECAST_HOURS, now_utc: datetime | None = None) -> list[HourPoint]:
    """Hourly points from the current local hour forward."""
    start = local_now(snapshot, now_utc).replace(minute=0, second=0, microsecond=0)
    out: list[HourPoint] = []
    for point in snapshot.hourly:
        try:
            ts = datetime.fromisoformat(point.time)
        except ValueError:
            continue
        if ts >= start:
            out.append(point)
        if len(out) >= hours:
            break
    return out


def cigarette_equivalent(snapshot: AirSnapshot, now_utc: datetime | None = None) -> JSON:
    """Translate the next-24 h PM2.5 average into cigarettes/day and multiples of the WHO limit."""
    values = [p.pm2_5 for p in next_hours(snapshot, FORECAST_HOURS, now_utc) if p.pm2_5 is not None]
    avg = sum(values) / len(values) if values else (snapshot.pm2_5 or 0.0)
    return {
        "pm2_5_24h_avg": round(avg, 1),
        "cigarettes_per_day": round(avg / PM25_PER_CIGARETTE, 1),
        "times_who_guideline": round(avg / WHO_PM25_24H_GUIDELINE, 1),
    }


def smog_trap(snapshot: AirSnapshot, now_utc: datetime | None = None) -> JSON:
    """Winter smog forms when a shallow boundary layer + calm wind trap emissions near ground."""
    hours = [p for p in next_hours(snapshot, FORECAST_HOURS, now_utc) if p.boundary_layer_m is not None]
    if not hours:
        return {"index": None, "trapped_hours": 0, "explanation": "Meteorology data unavailable."}
    trapped = [
        p for p in hours if (p.boundary_layer_m or 0) < TRAP_BOUNDARY_LAYER_M and (p.wind_kmh or 0) < TRAP_WIND_KMH
    ]
    index = round(100 * len(trapped) / len(hours))
    if index >= TRAP_STAGNANT_PCT:
        text = "Stagnant air: a low 'lid' of cold air is trapping smoke and exhaust near the ground."
    elif index >= TRAP_PARTLY_PCT:
        text = "Partly stagnant air: pollution builds up overnight and early morning."
    else:
        text = "Air is mixing well; pollution disperses faster today."
    return {"index": index, "trapped_hours": len(trapped), "explanation": text}


def clean_air_windows(
    snapshot: AirSnapshot, window_hours: int = 2, top: int = 3, now_utc: datetime | None = None
) -> JSON:
    """Best (lowest PM2.5) and worst non-overlapping blocks in the next 24 h."""
    hours = [p for p in next_hours(snapshot, FORECAST_HOURS, now_utc) if p.pm2_5 is not None]
    if len(hours) < window_hours:
        return {"best": [], "worst": None, "timeline": []}
    blocks: list[tuple[float, int]] = []
    for i in range(len(hours) - window_hours + 1):
        chunk = hours[i : i + window_hours]
        avg = sum(p.pm2_5 or 0.0 for p in chunk) / window_hours
        blocks.append((avg, i))
    best: list[JSON] = []
    used: set[int] = set()
    for avg, i in sorted(blocks):
        span = set(range(i, i + window_hours))
        if span & used:
            continue
        used |= span
        end = datetime.fromisoformat(hours[i].time) + timedelta(hours=window_hours)
        best.append({"start": hours[i].time, "end": end.isoformat(timespec="minutes"), "pm2_5": round(avg, 1)})
        if len(best) == top:
            break
    worst_avg, wi = max(blocks)
    timeline = [{"time": p.time, "pm2_5": round(p.pm2_5 or 0.0, 1)} for p in hours]
    return {
        "best": best,
        "worst": {"start": hours[wi].time, "pm2_5": round(worst_avg, 1)},
        "timeline": timeline,
    }


def household_risk(aqi: float | None, members: list[Member]) -> JSON:
    """Risk level for the household, driven by its most smog-sensitive member."""
    band = aqi_band(aqi)
    sensitivity = max((SENSITIVITY[m] for m in members), default=0)
    most_vulnerable = max(members, key=lambda m: SENSITIVITY[m]) if members else Member.healthy_adult
    if band["index"] < 0:
        level = 1
    else:
        # Bands 0..5 → risk 0..3, shifted up one level for sensitive households.
        bump = 1 if sensitivity >= SENSITIVE and band["index"] >= BAND_MODERATE else 0
        level = min(MAX_RISK, band["index"] // 2 + bump)
        if sensitivity >= VERY_SENSITIVE and band["index"] >= BAND_USG:
            level = MAX_RISK
    return {
        "level": RISK_LEVELS[level],
        "level_index": level,
        "aqi_band": band,
        "most_vulnerable": most_vulnerable.value,
        "outdoor_exercise_ok": level <= 0 or (level == 1 and sensitivity < SENSITIVE),
        "mask_advised": band["index"] >= BAND_USG or (band["index"] >= BAND_MODERATE and sensitivity >= VERY_SENSITIVE),
        "seek_care_signs": list(SEEK_CARE_SIGNS),
    }
