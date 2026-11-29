"""Shared fixtures: a fake Open-Meteo upstream so tests are offline and deterministic."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.air_quality import AirSnapshot, HourPoint


def _hourly(start: datetime, hours: int = 48) -> list[str]:
    return [(start + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00") for i in range(hours)]


def make_upstream(pm_profile: list[float] | None = None, aqi: float = 225, fail: bool = False):
    """Build a MockTransport that imitates the air-quality, weather and geocoding APIs (UTC times)."""
    start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    times = _hourly(start)
    pm = pm_profile or [200 - 6 * (i % 24) for i in range(48)]  # falls through the day

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if fail:
            return httpx.Response(503)
        if host.startswith("air-quality-api"):
            return httpx.Response(
                200,
                json={
                    "timezone": "GMT",
                    "utc_offset_seconds": 0,
                    "current": {"us_aqi": aqi, "pm2_5": pm[0], "pm10": 250, "nitrogen_dioxide": 80, "ozone": 20},
                    "hourly": {"time": times, "pm2_5": pm, "us_aqi": [aqi] * 48},
                },
            )
        if host.startswith("api.open-meteo"):
            return httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": times,
                        "boundary_layer_height": [150] * 30 + [900] * 18,
                        "wind_speed_10m": [3] * 48,
                    }
                },
            )
        if host.startswith("geocoding-api"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"name": "Delhi", "admin1": "Delhi", "country": "India", "latitude": 28.65, "longitude": 77.23}
                    ]
                },
            )
        if host.startswith("generativelanguage"):
            return httpx.Response(500)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.fixture
def snapshot() -> AirSnapshot:
    start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    points = [
        HourPoint(
            time=t, pm2_5=200 - 6 * i if i < 24 else 60, us_aqi=225, boundary_layer_m=150 if i < 12 else 900, wind_kmh=3
        )
        for i, t in enumerate(_hourly(start))
    ]
    return AirSnapshot(
        latitude=28.6,
        longitude=77.2,
        timezone="GMT",
        utc_offset_seconds=0,
        us_aqi=225,
        pm2_5=200,
        pm10=250,
        no2=80,
        ozone=20,
        hourly=points,
    )


BASE_PROFILE = {"latitude": 28.61, "longitude": 77.21, "members": ["child"], "commute": "car", "commute_km": 12}
