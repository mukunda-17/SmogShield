"""Deterministic recommendation engine with quantified, explainable impact.

Every action carries the numbers behind it so users can see *why* it matters:
inhaled-PM dose avoided, "cigarettes avoided per week", CO₂ and tailpipe PM saved.
All constants are rough, published-order-of-magnitude values (see README → Assumptions).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from app.health import PM25_PER_CIGARETTE
from app.models import Commute, Member, Profile

# Breathing rates (m³/h) for an adult.
BREATH_REST, BREATH_LIGHT, BREATH_EXERCISE = 0.5, 1.2, 2.5
# Inhaled dose equal to "one cigarette": 22 µg/m³ × 24 h × ~0.6 m³/h average ventilation.
CIGARETTE_DOSE_UG = PM25_PER_CIGARETTE * 24 * 0.6
# Indoor/outdoor PM2.5 ratios.
IO_OPEN, IO_SEALED, IO_PURIFIER, IO_DIY = 0.9, 0.6, 0.3, 0.35
# Per passenger-km emission factors: (kg CO₂, g tailpipe PM2.5).
EMISSIONS: dict[Commute, tuple[float, float]] = {
    Commute.car: (0.17, 0.005),
    Commute.motorbike: (0.08, 0.008),
    Commute.bus: (0.06, 0.002),
    Commute.metro: (0.03, 0.0),
    Commute.cycle: (0.0, 0.0),
    Commute.walk: (0.0, 0.0),
    Commute.work_from_home: (0.0, 0.0),
}
COMMUTE_DAYS_PER_WEEK = 5

MEMBER_LABEL = {
    Member.child: "your child",
    Member.elderly: "elderly family members",
    Member.respiratory: "anyone with asthma/COPD",
    Member.heart: "anyone with a heart condition",
    Member.pregnant: "the pregnant family member",
    Member.outdoor_worker: "the outdoor worker in your home",
    Member.healthy_adult: "you",
}


@dataclass
class Action:
    id: str
    category: str  # indoor | routine | commute | health | community
    title: str
    how: str
    why: str
    priority: float
    exposure_cut_pct: int = 0
    dose_avoided_ug_day: float = 0.0
    cigarettes_avoided_week: float = 0.0
    co2_saved_kg_week: float = 0.0
    tailpipe_pm_saved_g_week: float = 0.0
    cost: str = "free"

    def to_dict(self) -> dict:
        return asdict(self)


def _dose_fields(dose_ug_day: float) -> dict:
    dose = max(0.0, dose_ug_day)
    return {
        "dose_avoided_ug_day": round(dose, 1),
        "cigarettes_avoided_week": round(dose * 7 / CIGARETTE_DOSE_UG, 2),
    }


def _who(profile: Profile) -> str:
    ranked = sorted(profile.members, key=lambda m: m != Member.healthy_adult)
    vulnerable = [m for m in ranked if m != Member.healthy_adult]
    return MEMBER_LABEL[vulnerable[0]] if vulnerable else "your family"


def plan_actions(profile: Profile, pm24: float, best_pm: float | None, worst_pm: float | None,
                 risk: dict, limit: int = 8) -> list[dict]:
    """Rank the most impactful actions for this household right now."""
    level = risk["level_index"]
    who = _who(profile)
    members = set(profile.members)
    actions: list[Action] = []
    best = best_pm if best_pm is not None else pm24
    worst = worst_pm if worst_pm is not None else pm24

    # --- Indoor: people spend ~90% of winter time indoors, so this is the biggest lever.
    night_hours = 9
    if profile.has_purifier:
        dose = pm24 * BREATH_REST * night_hours * (IO_SEALED - IO_PURIFIER)
        actions.append(Action(
            "purifier_bedroom", "indoor", "Run your purifier in the bedroom, door closed",
            "Run it on high for 30 min before bed, then auto/medium overnight. Keep the door shut so it "
            "cleans one room well instead of the whole house badly.",
            f"Sleep is the longest single exposure block for {who}.",
            priority=9 + level, exposure_cut_pct=50, cost="electricity only", **_dose_fields(dose)))
    else:
        dose = pm24 * BREATH_REST * night_hours * (IO_SEALED - IO_DIY)
        actions.append(Action(
            "diy_purifier", "indoor", "Build a DIY box-fan air purifier (Corsi-Rosenthal style)",
            "Tape a MERV-13 / HEPA-grade filter to the back of a box or pedestal fan (intake side), "
            "or build a cube of 4 filters with the fan on top. Run it in the bedroom.",
            f"Cuts bedroom PM2.5 by roughly 40–60% for a fraction of a purifier's price, "
            f"in the room where {who} spends the most hours.",
            priority=8.5 + level, exposure_cut_pct=45,
            cost="₹1,500–4,000 / $25–60" if profile.budget_low else "₹3,000–6,000 / $40–80",
            **_dose_fields(dose)))
    if pm24 > 35:
        dose = pm24 * BREATH_LIGHT * 6 * (IO_OPEN - IO_SEALED)
        actions.append(Action(
            "seal_home", "indoor", "Seal the house during the smoggiest hours",
            "Keep windows shut, put a damp towel along door gaps, and close kitchen/bathroom vents "
            "that pull outside air in when not in use.",
            "Outdoor smog leaks in through gaps; sealing lowers the indoor/outdoor ratio from ~0.9 to ~0.6.",
            priority=7 + level, exposure_cut_pct=33, **_dose_fields(dose)))
    if best_pm is not None and worst_pm is not None and worst_pm - best_pm > 10:
        actions.append(Action(
            "smart_ventilation", "indoor", "Air the home only in the cleanest window",
            "Open windows wide for 10–15 minutes during the clean-air window shown above to flush "
            "out CO₂ and cooking fumes, then close them again.",
            f"The cleanest window has ~{round(worst_pm - best_pm)} µg/m³ less PM2.5 than the worst — ventilate "
            "when outside air is cleaner, not by habit.",
            priority=6 + level / 2, exposure_cut_pct=0))
    actions.append(Action(
        "indoor_sources", "indoor", "Cut indoor smoke sources",
        "Skip incense, mosquito coils, candles and indoor smoking; use a lid and the chimney/exhaust "
        "fan while frying; mop with a damp cloth instead of sweeping.",
        "A single incense stick or mosquito coil can raise room PM2.5 above outdoor levels.",
        priority=6.5 + level / 2, exposure_cut_pct=20,
        **_dose_fields(15 * BREATH_LIGHT * 4)))

    # --- Routine: shift *when* you breathe outdoor air.
    if worst - best > 5:
        dose = (worst - best) * BREATH_EXERCISE * 1
        exercise_ok = risk["outdoor_exercise_ok"]
        actions.append(Action(
            "shift_exercise", "routine",
            "Move your walk/workout to the clean-air window" if exercise_ok else "Exercise indoors today",
            "Use the clean-air window for walks and errands." if exercise_ok
            else "Do yoga, stretching or a home workout instead; save outdoor exercise for a cleaner day.",
            "During exercise you breathe ~5× more air than at rest, so timing matters most here.",
            priority=7 + level, exposure_cut_pct=round(100 * (worst - best) / max(worst, 1)),
            **_dose_fields(dose if exercise_ok else worst * BREATH_EXERCISE * (1 - IO_SEALED)))
        )
    if Member.child in members:
        actions.append(Action(
            "school_run", "routine", "Smarter school run",
            "Walk/drive via side streets instead of main roads, avoid waiting at bus stops and gates "
            "where engines idle, and ask the school to move assemblies and sports indoors on bad days.",
            "Children breathe more air per kg of body weight and their lungs are still developing.",
            priority=7.5 + level, exposure_cut_pct=30, **_dose_fields(pm24 * 0.3 * BREATH_LIGHT * 1)))
    if Member.elderly in members or Member.heart in members:
        actions.append(Action(
            "no_dawn_walks", "routine", "Skip dawn walks — go after midday",
            "Cold, calm mornings trap the most smog near the ground. Walk after the air warms and mixes, "
            "or walk indoors (malls, corridors).",
            "Early-morning smog peaks are linked to spikes in heart attacks and strokes in older adults.",
            priority=7 + level, exposure_cut_pct=35, **_dose_fields((worst - best) * BREATH_LIGHT * 1)))

    # --- Health protection.
    if risk["mask_advised"]:
        actions.append(Action(
            "n95_mask", "health", "Wear a well-fitted N95/FFP2 outdoors",
            "Pinch the nose clip, ensure a seal with no gaps, replace when breathing gets hard or it is soiled. "
            "Cloth/surgical masks barely filter PM2.5. Not for children under 2.",
            "A sealed N95 filters ~90%+ of fine particles; a loose one may filter under 50%.",
            priority=8 + level, exposure_cut_pct=80, cost="₹50–150 / $1–2 each",
            **_dose_fields(pm24 * BREATH_LIGHT * 2 * 0.8)))
    if Member.respiratory in members or Member.heart in members:
        actions.append(Action(
            "medical_plan", "health", "Keep the action plan & medicines ready",
            "Keep reliever inhalers/medicines charged and in reach, follow your doctor's action plan, and "
            "know the warning signs listed below.",
            "Smog episodes trigger asthma, COPD and heart emergencies — preparation shortens response time.",
            priority=9 + level, exposure_cut_pct=0))

    # --- Commute: protect yourself *and* stop adding to the smog.
    co2_ef, pm_ef = EMISSIONS[profile.commute]
    weekly_km = profile.commute_km * 2 * COMMUTE_DAYS_PER_WEEK
    if profile.commute in (Commute.car, Commute.motorbike) and profile.commute_km > 0:
        alt_co2, alt_pm = EMISSIONS[Commute.metro]
        actions.append(Action(
            "switch_mode", "commute", "Swap 2 days of driving for metro/bus or a carpool",
            "Try public transport or a 3-person carpool on two weekdays; "
            "use apps or your society group to match riders.",
            "Vehicle exhaust is a top winter smog source in cities, and it is emitted right at breathing height.",
            priority=6.5 + level / 2,
            co2_saved_kg_week=round(profile.commute_km * 2 * 2 * (co2_ef - alt_co2), 2),
            tailpipe_pm_saved_g_week=round(profile.commute_km * 2 * 2 * (pm_ef - alt_pm), 3)))
    if profile.commute == Commute.car:
        actions.append(Action(
            "car_recirculate", "commute", "Windows up, AC on recirculate",
            "Set ventilation to recirculate in traffic and tunnels; replace the cabin filter with a PM2.5 / "
            "activated-carbon one if it's over a year old.",
            "Recirculation with a good cabin filter can cut in-car PM2.5 by about half.",
            priority=5.5 + level / 2, exposure_cut_pct=50,
            **_dose_fields(pm24 * 1.5 * BREATH_REST * (profile.commute_km / 20))))
    if profile.commute in (Commute.cycle, Commute.walk):
        actions.append(Action(
            "low_traffic_route", "commute", "Take a low-traffic route",
            "Even one block away from a main road, PM levels drop noticeably. Use parks and side streets.",
            "Active travellers breathe hard right next to exhaust pipes; routes matter more than distance.",
            priority=6 + level, exposure_cut_pct=30,
            **_dose_fields(pm24 * 0.3 * BREATH_EXERCISE * (profile.commute_km / 12))))
    if profile.commute != Commute.work_from_home and level >= 2 and profile.commute_km > 0:
        actions.append(Action(
            "wfh_bad_days", "commute", "Work from home on severe days",
            "Ask your employer for remote work when AQI is 'Unhealthy' or worse; share the forecast as justification.",
            "Removes your commute exposure and your commute emissions in one step.",
            priority=6 + level,
            co2_saved_kg_week=round(profile.commute_km * 2 * co2_ef, 2),
            tailpipe_pm_saved_g_week=round(profile.commute_km * 2 * pm_ef, 3),
            exposure_cut_pct=100))

    # --- Community: the root cause is collective.
    actions.append(Action(
        "no_burning", "community", "Stop open burning on your street",
        "Don't burn leaves, garbage or wood; set up a compost pit with neighbours and report burning to "
        "your municipal helpline/app.",
        "Small fires release dense smoke at ground level, right where people breathe.",
        priority=5 + level / 2))
    if weekly_km > 0 and profile.commute in (Commute.car, Commute.motorbike):
        actions.append(Action(
            "society_carpool", "community", "Start a society or office carpool group",
            "Post the clean-air forecast and a carpool sheet in your residents' or office chat group.",
            "Fewer vehicles at peak hour reduces the smog everyone breathes.",
            priority=4.5 + level / 2,
            co2_saved_kg_week=round(weekly_km * co2_ef * 0.5, 2)))
    if Member.child in members:
        actions.append(Action(
            "school_no_idling", "community", "Push for a no-idling zone at the school gate",
            "Ask the school to put up 'engine off' signs and to send AQI-based notices about outdoor activities.",
            "Idling engines at pick-up time put exhaust right at children's breathing height.",
            priority=4 + level / 2))

    actions.sort(key=lambda a: a.priority, reverse=True)
    return [a.to_dict() for a in actions[:limit]]


def total_impact(actions: list[dict]) -> dict:
    return {
        "cigarettes_avoided_week": round(sum(a["cigarettes_avoided_week"] for a in actions), 1),
        "co2_saved_kg_week": round(sum(a["co2_saved_kg_week"] for a in actions), 1),
        "tailpipe_pm_saved_g_week": round(sum(a["tailpipe_pm_saved_g_week"] for a in actions), 2),
    }


MYTHS = (
    {"myth": "Houseplants purify indoor air.",
     "fact": "You'd need hundreds of plants per room to match one small purifier. Filtration is what works."},
    {"myth": "Surgical or cloth masks stop smog.",
     "fact": "They barely filter PM2.5. Only a sealed N95/FFP2 makes a real difference."},
    {"myth": "Early morning air is the freshest.",
     "fact": "In winter, calm cold mornings trap smog lowest to the ground — often the worst air of the day."},
    {"myth": "Air is cleaner indoors, so I'm safe inside.",
     "fact": "Without sealing or filtration, indoor PM2.5 is often 70–90% of outdoor levels."},
)
