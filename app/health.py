"""Pure, deterministic health-risk logic. No I/O — trivially unit-testable."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.air_quality import AirSnapshot, HourPoint
from app.models import Member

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


def aqi_band(aqi: float | None) -> dict:
    if aqi is None:
        return {"index": -1, "label": "Unknown", "key": "unknown"}
    for index, (upper, label, key) in enumerate(AQI_BANDS):
        if aqi <= upper:
            return {"index": index, "label": label, "key": key}
    return {"index": len(AQI_BANDS) - 1, "label": "Hazardous", "key": "hazardous"}  # pragma: no cover


def local_now(snapshot: AirSnapshot, now_utc: datetime | None = None) -> datetime:
    now_utc = now_utc or datetime.now(UTC)
    return (now_utc + timedelta(seconds=snapshot.utc_offset_seconds)).replace(tzinfo=None)


def next_hours(snapshot: AirSnapshot, hours: int = 24, now_utc: datetime | None = None) -> list[HourPoint]:
    """Hourly points from the current local hour forward."""
    start = local_now(snapshot, now_utc).replace(minute=0, second=0, microsecond=0)
    out = []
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


def cigarette_equivalent(snapshot: AirSnapshot, now_utc: datetime | None = None) -> dict:
    values = [p.pm2_5 for p in next_hours(snapshot, 24, now_utc) if p.pm2_5 is not None]
    avg = sum(values) / len(values) if values else (snapshot.pm2_5 or 0.0)
    return {
        "pm2_5_24h_avg": round(avg, 1),
        "cigarettes_per_day": round(avg / PM25_PER_CIGARETTE, 1),
        "times_who_guideline": round(avg / WHO_PM25_24H_GUIDELINE, 1),
    }


def smog_trap(snapshot: AirSnapshot, now_utc: datetime | None = None) -> dict:
    """Winter smog forms when a shallow boundary layer + calm wind trap emissions near ground."""
    hours = [p for p in next_hours(snapshot, 24, now_utc) if p.boundary_layer_m is not None]
    if not hours:
        return {"index": None, "trapped_hours": 0, "explanation": "Meteorology data unavailable."}
    trapped = [p for p in hours if p.boundary_layer_m < 300 and (p.wind_kmh or 0) < 8]
    index = round(100 * len(trapped) / len(hours))
    if index >= 50:
        text = "Stagnant air: a low 'lid' of cold air is trapping smoke and exhaust near the ground."
    elif index >= 20:
        text = "Partly stagnant air: pollution builds up overnight and early morning."
    else:
        text = "Air is mixing well; pollution disperses faster today."
    return {"index": index, "trapped_hours": len(trapped), "explanation": text}


def clean_air_windows(
    snapshot: AirSnapshot, window_hours: int = 2, top: int = 3, now_utc: datetime | None = None
) -> dict:
    """Best (lowest PM2.5) and worst non-overlapping blocks in the next 24 h."""
    hours = [p for p in next_hours(snapshot, 24, now_utc) if p.pm2_5 is not None]
    if len(hours) < window_hours:
        return {"best": [], "worst": None, "timeline": []}
    blocks = []
    for i in range(len(hours) - window_hours + 1):
        chunk = hours[i : i + window_hours]
        avg = sum(p.pm2_5 for p in chunk) / window_hours  # type: ignore[misc]
        blocks.append((avg, i))
    best, used = [], set()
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
    timeline = [{"time": p.time, "pm2_5": round(p.pm2_5, 1)} for p in hours]  # type: ignore[arg-type]
    return {
        "best": best,
        "worst": {"start": hours[wi].time, "pm2_5": round(worst_avg, 1)},
        "timeline": timeline,
    }


def household_risk(aqi: float | None, members: list[Member]) -> dict:
    band = aqi_band(aqi)
    sensitivity = max((SENSITIVITY[m] for m in members), default=0)
    most_vulnerable = max(members, key=lambda m: SENSITIVITY[m]) if members else Member.healthy_adult
    if band["index"] < 0:
        level = 1
    else:
        # Bands 0..5 → risk 0..3, shifted up one level for sensitive households.
        level = min(3, band["index"] // 2 + (1 if sensitivity >= 2 and band["index"] >= 1 else 0))
        if sensitivity >= 3 and band["index"] >= 2:
            level = 3
    return {
        "level": RISK_LEVELS[level],
        "level_index": level,
        "aqi_band": band,
        "most_vulnerable": most_vulnerable.value,
        "outdoor_exercise_ok": level <= 0 or (level == 1 and sensitivity < 2),
        "mask_advised": band["index"] >= 2 or (band["index"] >= 1 and sensitivity >= 3),
        "seek_care_signs": [
            "Breathlessness or wheezing that does not settle with rest or usual inhaler",
            "Chest pain or tightness, palpitations",
            "Bluish lips, confusion or unusual drowsiness",
        ],
    }
