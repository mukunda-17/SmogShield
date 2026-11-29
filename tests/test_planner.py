from app.agent import select_diverse
from app.health import household_risk
from app.models import Commute, Member, Profile
from app.planner import CIGARETTE_DOSE_UG, plan_actions, total_impact


def _profile(**kw) -> Profile:
    base = {"latitude": 28.6, "longitude": 77.2}
    base.update(kw)
    return Profile(**base)


def _ids(actions):
    return {a["id"] for a in actions}


def test_purifier_owner_gets_bedroom_tip_not_diy():
    p = _profile(has_purifier=True)
    actions = plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=20)
    assert "purifier_bedroom" in _ids(actions)
    assert "diy_purifier" not in _ids(actions)


def test_child_household_gets_school_actions():
    p = _profile(members=[Member.child])
    ids = _ids(plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=20))
    assert {"school_run", "school_no_idling"} <= ids


def test_car_commuter_gets_mode_switch_with_co2_savings():
    p = _profile(commute=Commute.car, commute_km=10)
    actions = plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=20)
    switch = next(a for a in actions if a["id"] == "switch_mode")
    # 10 km × 2 ways × 2 days × (0.17 − 0.03) kg/km
    assert switch["co2_saved_kg_week"] == 5.6


def test_cyclist_gets_route_advice_not_car_tips():
    p = _profile(commute=Commute.cycle, commute_km=5)
    ids = _ids(plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=20))
    assert "low_traffic_route" in ids
    assert "car_recirculate" not in ids


def test_clean_air_skips_mask_and_sealing():
    p = _profile()
    ids = _ids(plan_actions(p, 10, 8, 12, household_risk(30, p.members), limit=20))
    assert "n95_mask" not in ids
    assert "seal_home" not in ids


def test_actions_sorted_and_limited():
    p = _profile(members=[Member.child, Member.elderly])
    actions = plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=5)
    assert len(actions) == 5
    assert [a["priority"] for a in actions] == sorted((a["priority"] for a in actions), reverse=True)


def test_impact_numbers_are_consistent():
    p = _profile()
    actions = plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=20)
    for a in actions:
        assert a["cigarettes_avoided_week"] == round(a["dose_avoided_ug_day"] * 7 / CIGARETTE_DOSE_UG, 2)
    total = total_impact(actions)
    assert total["cigarettes_avoided_week"] == round(sum(a["cigarettes_avoided_week"] for a in actions), 1)


def test_select_diverse_keeps_every_category_and_focus_first():
    p = _profile(members=[Member.child])
    ranked = plan_actions(p, 160, 60, 220, household_risk(225, p.members), limit=20)
    picked = select_diverse(ranked, ["community"], limit=6)
    assert len(picked) == 6
    assert {a["category"] for a in picked} >= {"indoor", "routine", "commute", "health", "community"}
    assert picked[0]["category"] == "community"
