from app.health import (
    aqi_band,
    cigarette_equivalent,
    clean_air_windows,
    household_risk,
    smog_trap,
)
from app.models import Member


def test_aqi_bands_cover_scale():
    assert aqi_band(10)["key"] == "good"
    assert aqi_band(100)["key"] == "moderate"
    assert aqi_band(140)["key"] == "usg"
    assert aqi_band(225)["key"] == "very_unhealthy"
    assert aqi_band(450)["key"] == "hazardous"
    assert aqi_band(None)["key"] == "unknown"


def test_cigarette_equivalent_uses_24h_average(snapshot):
    result = cigarette_equivalent(snapshot)
    expected_avg = sum(200 - 6 * i for i in range(24)) / 24
    assert result["pm2_5_24h_avg"] == round(expected_avg, 1)
    assert result["cigarettes_per_day"] == round(expected_avg / 22, 1)
    assert result["times_who_guideline"] > 1


def test_smog_trap_detects_stagnant_air(snapshot):
    trap = smog_trap(snapshot)
    assert trap["index"] == 50  # 12 of 24 hours have a <300 m boundary layer and calm wind
    assert "Stagnant" in trap["explanation"]


def test_smog_trap_handles_missing_weather(snapshot):
    for p in snapshot.hourly:
        p.boundary_layer_m = None
    assert smog_trap(snapshot)["index"] is None


def test_clean_air_windows_are_cleanest_and_non_overlapping(snapshot):
    w = clean_air_windows(snapshot, window_hours=2, top=3)
    assert len(w["best"]) == 3
    pms = [b["pm2_5"] for b in w["best"]]
    assert pms == sorted(pms)
    starts = [b["start"] for b in w["best"]]
    assert len(set(starts)) == 3
    assert w["worst"]["pm2_5"] > pms[0]
    assert len(w["timeline"]) == 24


def test_clean_air_windows_empty_when_no_data(snapshot):
    snapshot.hourly = []
    assert clean_air_windows(snapshot)["best"] == []


def test_sensitive_household_raises_risk():
    healthy = household_risk(120, [Member.healthy_adult])
    asthma = household_risk(120, [Member.respiratory])
    assert asthma["level_index"] > healthy["level_index"]
    assert asthma["level"] == "severe"
    assert asthma["most_vulnerable"] == "respiratory"
    assert asthma["mask_advised"] is True


def test_good_air_allows_exercise():
    risk = household_risk(30, [Member.child])
    assert risk["level"] == "low"
    assert risk["outdoor_exercise_ok"] is True
    assert risk["mask_advised"] is False
