"""Open-Meteo client: live air quality + smog-trap meteorology (no API key needed)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import httpx

from app.cache import TTLCache

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"


class AirDataError(RuntimeError):
    """Raised when upstream air-quality data is unavailable."""


@dataclass
class HourPoint:
    time: str
    pm2_5: float | None
    us_aqi: float | None
    boundary_layer_m: float | None = None
    wind_kmh: float | None = None


@dataclass
class AirSnapshot:
    latitude: float
    longitude: float
    timezone: str
    utc_offset_seconds: int
    us_aqi: float | None
    pm2_5: float | None
    pm10: float | None
    no2: float | None
    ozone: float | None
    hourly: list[HourPoint] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("hourly")
        return data


def _round_coord(value: float) -> float:
    # ~1 km precision: better cache hit-rate and avoids storing exact home locations.
    return round(value, 2)


class AirQualityClient:
    def __init__(self, http: httpx.AsyncClient, cache: TTLCache | None = None):
        self._http = http
        self._cache = cache or TTLCache(max_items=256, ttl_seconds=900)

    async def snapshot(self, latitude: float, longitude: float) -> AirSnapshot:
        lat, lon = _round_coord(latitude), _round_coord(longitude)
        cached = self._cache.get(("snap", lat, lon))
        if cached is not None:
            return cached
        try:
            aq_resp = await self._http.get(
                AQ_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "us_aqi,pm2_5,pm10,nitrogen_dioxide,ozone",
                    "hourly": "pm2_5,us_aqi",
                    "forecast_days": 2,
                    "timezone": "auto",
                },
            )
            aq_resp.raise_for_status()
            aq = aq_resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AirDataError("Air-quality service unavailable") from exc

        weather = await self._weather(lat, lon)
        snap = _parse(aq, weather, lat, lon)
        self._cache.set(("snap", lat, lon), snap)
        return snap

    async def _weather(self, lat: float, lon: float) -> dict:
        """Boundary-layer height + wind: the physics of winter smog traps. Optional."""
        try:
            resp = await self._http.get(
                WX_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": "boundary_layer_height,wind_speed_10m",
                    "forecast_days": 2,
                    "timezone": "auto",
                },
            )
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError):
            return {}

    async def geocode(self, query: str) -> list[dict]:
        key = ("geo", query.lower())
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            resp = await self._http.get(GEO_URL, params={"name": query, "count": 5, "format": "json"})
            resp.raise_for_status()
            results = resp.json().get("results") or []
        except (httpx.HTTPError, ValueError) as exc:
            raise AirDataError("Geocoding service unavailable") from exc
        places = [
            {
                "name": str(r.get("name", ""))[:80],
                "region": str(r.get("admin1", "") or "")[:80],
                "country": str(r.get("country", "") or "")[:80],
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
            }
            for r in results
            if "latitude" in r and "longitude" in r
        ]
        self._cache.set(key, places)
        return places


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _parse(aq: dict, weather: dict, lat: float, lon: float) -> AirSnapshot:
    current = aq.get("current") or {}
    hourly = aq.get("hourly") or {}
    times = hourly.get("time") or []
    pm = hourly.get("pm2_5") or []
    aqi = hourly.get("us_aqi") or []
    wx = weather.get("hourly") or {}
    wx_index = {t: i for i, t in enumerate(wx.get("time") or [])}
    blh = wx.get("boundary_layer_height") or []
    wind = wx.get("wind_speed_10m") or []

    points: list[HourPoint] = []
    for i, t in enumerate(times):
        j = wx_index.get(t)
        points.append(
            HourPoint(
                time=t,
                pm2_5=_num(pm[i]) if i < len(pm) else None,
                us_aqi=_num(aqi[i]) if i < len(aqi) else None,
                boundary_layer_m=_num(blh[j]) if j is not None and j < len(blh) else None,
                wind_kmh=_num(wind[j]) if j is not None and j < len(wind) else None,
            )
        )
    return AirSnapshot(
        latitude=lat,
        longitude=lon,
        timezone=str(aq.get("timezone", "UTC"))[:64],
        utc_offset_seconds=int(aq.get("utc_offset_seconds") or 0),
        us_aqi=_num(current.get("us_aqi")),
        pm2_5=_num(current.get("pm2_5")),
        pm10=_num(current.get("pm10")),
        no2=_num(current.get("nitrogen_dioxide")),
        ozone=_num(current.get("ozone")),
        hourly=points,
    )
