"""Deterministic recommendation engine with quantified, explainable impact.

Every action carries the numbers behind it so users can see *why* it matters:
inhaled-PM dose avoided, "cigarettes avoided per week", CO₂ and tailpipe PM saved.
All constants are rough, published-order-of-magnitude values (see README → Assumptions).

The engine is split into one small builder per category (indoor, routine, health,
commute, community). Each builder reads a shared :class:`PlanContext` and returns
its candidate actions; :func:`plan_actions` merges and ranks them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from app.health import PM25_PER_CIGARETTE
from app.models import Commute, Member, Profile

JSON = dict[str, Any]

# Breathing rates (m³/h) for an adult.
BREATH_REST, BREATH_LIGHT, BREATH_EXERCISE = 0.5, 1.2, 2.5
# Inhaled dose equal to "one cigarette": 22 µg/m³ × 24 h × ~0.6 m³/h average ventilation.
CIGARETTE_DOSE_UG = PM25_PER_CIGARETTE * 24 * 0.6
DAYS_PER_WEEK = 7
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
SWITCHED_DAYS_PER_WEEK = 2
CARPOOL_SHARE = 0.5

# Decision thresholds (µg/m³ of PM2.5 unless noted).
SEAL_HOME_ABOVE_PM = 35
VENTILATION_MIN_GAP_PM = 10
TIME_SHIFT_MIN_GAP_PM = 5
SEVERE_RISK_LEVEL = 2  # "high" or worse
# Exposure durations (hours/day).
NIGHT_HOURS = 9
SMOGGY_INDOOR_HOURS = 6
INDOOR_SOURCE_HOURS = 4
MASKED_OUTDOOR_HOURS = 2
INDOOR_SOURCE_PM = 15  # typical extra PM2.5 from incense/coils/frying
N95_FILTRATION = 0.8
ROAD_EXPOSURE_SHARE = 0.3  # share of PM avoided by moving off main roads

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
    """One recommendation plus the impact numbers that justify it."""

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

    def to_dict(self) -> JSON:
        """Return the action as a JSON-serialisable dict."""
        return asdict(self)


@dataclass(frozen=True)
class PlanContext:
    """Everything the category builders need, computed once per plan."""

    profile: Profile
    pm24: float
    best_pm: float | None
    worst_pm: float | None
    risk: JSON

    @property
    def level(self) -> int:
        """Household risk level, 0 (low) to 3 (severe)."""
        return int(self.risk["level_index"])

    @property
    def best(self) -> float:
        """Cleanest-window PM2.5, falling back to the 24 h average."""
        return self.best_pm if self.best_pm is not None else self.pm24

    @property
    def worst(self) -> float:
        """Dirtiest-window PM2.5, falling back to the 24 h average."""
        return self.worst_pm if self.worst_pm is not None else self.pm24

    @property
    def members(self) -> set[Member]:
        """Distinct household members."""
        return set(self.profile.members)

    @property
    def who(self) -> str:
        """Friendly label for the most vulnerable member, used in explanations."""
        vulnerable = [m for m in self.profile.members if m != Member.healthy_adult]
        return MEMBER_LABEL[vulnerable[0]] if vulnerable else "your family"


def _dose_fields(dose_ug_day: float) -> JSON:
    """Convert a daily inhaled-dose saving into the dose and weekly cigarette fields."""
    dose = max(0.0, dose_ug_day)
    return {
        "dose_avoided_ug_day": round(dose, 1),
        "cigarettes_avoided_week": round(dose * DAYS_PER_WEEK / CIGARETTE_DOSE_UG, 2),
    }


# --------------------------------------------------------------------- indoor
def _indoor_actions(ctx: PlanContext) -> list[Action]:
    """Indoor fixes: people spend ~90% of winter time indoors, so this is the biggest lever."""
    actions = [_bedroom_filtration(ctx)]
    if ctx.pm24 > SEAL_HOME_ABOVE_PM:
        dose = ctx.pm24 * BREATH_LIGHT * SMOGGY_INDOOR_HOURS * (IO_OPEN - IO_SEALED)
        actions.append(
            Action(
                "seal_home",
                "indoor",
                "Seal the house during the smoggiest hours",
                "Keep windows shut, put a damp towel along door gaps, and close kitchen/bathroom vents "
                "that pull outside air in when not in use.",
                "Outdoor smog leaks in through gaps; sealing lowers the indoor/outdoor ratio from ~0.9 to ~0.6.",
                priority=7 + ctx.level,
                exposure_cut_pct=33,
                **_dose_fields(dose),
            )
        )
    if ctx.best_pm is not None and ctx.worst_pm is not None and ctx.worst_pm - ctx.best_pm > VENTILATION_MIN_GAP_PM:
        actions.append(
            Action(
                "smart_ventilation",
                "indoor",
                "Air the home only in the cleanest window",
                "Open windows wide for 10–15 minutes during the clean-air window shown above to flush "
                "out CO₂ and cooking fumes, then close them again.",
                f"The cleanest window has ~{round(ctx.worst_pm - ctx.best_pm)} µg/m³ less PM2.5 than the worst — "
                "ventilate when outside air is cleaner, not by habit.",
                priority=6 + ctx.level / 2,
            )
        )
    actions.append(
        Action(
            "indoor_sources",
            "indoor",
            "Cut indoor smoke sources",
            "Skip incense, mosquito coils, candles and indoor smoking; use a lid and the chimney/exhaust "
            "fan while frying; mop with a damp cloth instead of sweeping.",
            "A single incense stick or mosquito coil can raise room PM2.5 above outdoor levels.",
            priority=6.5 + ctx.level / 2,
            exposure_cut_pct=20,
            **_dose_fields(INDOOR_SOURCE_PM * BREATH_LIGHT * INDOOR_SOURCE_HOURS),
        )
    )
    return actions


def _bedroom_filtration(ctx: PlanContext) -> Action:
    """Purifier advice if the home has one, otherwise a low-cost DIY build."""
    if ctx.profile.has_purifier:
        dose = ctx.pm24 * BREATH_REST * NIGHT_HOURS * (IO_SEALED - IO_PURIFIER)
        return Action(
            "purifier_bedroom",
            "indoor",
            "Run your purifier in the bedroom, door closed",
            "Run it on high for 30 min before bed, then auto/medium overnight. Keep the door shut so it "
            "cleans one room well instead of the whole house badly.",
            f"Sleep is the longest single exposure block for {ctx.who}.",
            priority=9 + ctx.level,
            exposure_cut_pct=50,
            cost="electricity only",
            **_dose_fields(dose),
        )
    dose = ctx.pm24 * BREATH_REST * NIGHT_HOURS * (IO_SEALED - IO_DIY)
    return Action(
        "diy_purifier",
        "indoor",
        "Build a DIY box-fan air purifier (Corsi-Rosenthal style)",
        "Tape a MERV-13 / HEPA-grade filter to the back of a box or pedestal fan (intake side), "
        "or build a cube of 4 filters with the fan on top. Run it in the bedroom.",
        f"Cuts bedroom PM2.5 by roughly 40–60% for a fraction of a purifier's price, "
        f"in the room where {ctx.who} spends the most hours.",
        priority=8.5 + ctx.level,
        exposure_cut_pct=45,
        cost="₹1,500–4,000 / $25–60" if ctx.profile.budget_low else "₹3,000–6,000 / $40–80",
        **_dose_fields(dose),
    )


# -------------------------------------------------------------------- routine
def _routine_actions(ctx: PlanContext) -> list[Action]:
    """Shift *when* and *where* the household breathes outdoor air."""
    actions: list[Action] = []
    gap = ctx.worst - ctx.best
    if gap > TIME_SHIFT_MIN_GAP_PM:
        exercise_ok = bool(ctx.risk["outdoor_exercise_ok"])
        dose = gap * BREATH_EXERCISE if exercise_ok else ctx.worst * BREATH_EXERCISE * (1 - IO_SEALED)
        actions.append(
            Action(
                "shift_exercise",
                "routine",
                "Move your walk/workout to the clean-air window" if exercise_ok else "Exercise indoors today",
                "Use the clean-air window for walks and errands."
                if exercise_ok
                else "Do yoga, stretching or a home workout instead; save outdoor exercise for a cleaner day.",
                "During exercise you breathe ~5× more air than at rest, so timing matters most here.",
                priority=7 + ctx.level,
                exposure_cut_pct=round(100 * gap / max(ctx.worst, 1)),
                **_dose_fields(dose),
            )
        )
    if Member.child in ctx.members:
        actions.append(
            Action(
                "school_run",
                "routine",
                "Smarter school run",
                "Walk/drive via side streets instead of main roads, avoid waiting at bus stops and gates "
                "where engines idle, and ask the school to move assemblies and sports indoors on bad days.",
                "Children breathe more air per kg of body weight and their lungs are still developing.",
                priority=7.5 + ctx.level,
                exposure_cut_pct=30,
                **_dose_fields(ctx.pm24 * ROAD_EXPOSURE_SHARE * BREATH_LIGHT),
            )
        )
    if ctx.members & {Member.elderly, Member.heart}:
        actions.append(
            Action(
                "no_dawn_walks",
                "routine",
                "Skip dawn walks — go after midday",
                "Cold, calm mornings trap the most smog near the ground. Walk after the air warms and mixes, "
                "or walk indoors (malls, corridors).",
                "Early-morning smog peaks are linked to spikes in heart attacks and strokes in older adults.",
                priority=7 + ctx.level,
                exposure_cut_pct=35,
                **_dose_fields(gap * BREATH_LIGHT),
            )
        )
    return actions


# --------------------------------------------------------------------- health
def _health_actions(ctx: PlanContext) -> list[Action]:
    """Personal protection and medical preparedness."""
    actions: list[Action] = []
    if ctx.risk["mask_advised"]:
        actions.append(
            Action(
                "n95_mask",
                "health",
                "Wear a well-fitted N95/FFP2 outdoors",
                "Pinch the nose clip, ensure a seal with no gaps, replace when breathing gets hard or it is soiled. "
                "Cloth/surgical masks barely filter PM2.5. Not for children under 2.",
                "A sealed N95 filters ~90%+ of fine particles; a loose one may filter under 50%.",
                priority=8 + ctx.level,
                exposure_cut_pct=80,
                cost="₹50–150 / $1–2 each",
                **_dose_fields(ctx.pm24 * BREATH_LIGHT * MASKED_OUTDOOR_HOURS * N95_FILTRATION),
            )
        )
    if ctx.members & {Member.respiratory, Member.heart}:
        actions.append(
            Action(
                "medical_plan",
                "health",
                "Keep the action plan & medicines ready",
                "Keep reliever inhalers/medicines charged and in reach, follow your doctor's action plan, and "
                "know the warning signs listed below.",
                "Smog episodes trigger asthma, COPD and heart emergencies — preparation shortens response time.",
                priority=9 + ctx.level,
            )
        )
    return actions


# -------------------------------------------------------------------- commute
def _commute_actions(ctx: PlanContext) -> list[Action]:
    """Protect yourself on the move *and* stop adding to the smog."""
    profile, km = ctx.profile, ctx.profile.commute_km
    co2_ef, pm_ef = EMISSIONS[profile.commute]
    motorised = profile.commute in (Commute.car, Commute.motorbike)
    actions: list[Action] = []
    if motorised and km > 0:
        alt_co2, alt_pm = EMISSIONS[Commute.metro]
        switched_km = km * 2 * SWITCHED_DAYS_PER_WEEK
        actions.append(
            Action(
                "switch_mode",
                "commute",
                "Swap 2 days of driving for metro/bus or a carpool",
                "Try public transport or a 3-person carpool on two weekdays; "
                "use apps or your society group to match riders.",
                "Vehicle exhaust is a top winter smog source in cities, and it is emitted right at breathing height.",
                priority=6.5 + ctx.level / 2,
                co2_saved_kg_week=round(switched_km * (co2_ef - alt_co2), 2),
                tailpipe_pm_saved_g_week=round(switched_km * (pm_ef - alt_pm), 3),
            )
        )
    if profile.commute == Commute.car:
        actions.append(
            Action(
                "car_recirculate",
                "commute",
                "Windows up, AC on recirculate",
                "Set ventilation to recirculate in traffic and tunnels; replace the cabin filter with a PM2.5 / "
                "activated-carbon one if it's over a year old.",
                "Recirculation with a good cabin filter can cut in-car PM2.5 by about half.",
                priority=5.5 + ctx.level / 2,
                exposure_cut_pct=50,
                **_dose_fields(ctx.pm24 * 1.5 * BREATH_REST * (km / 20)),
            )
        )
    if profile.commute in (Commute.cycle, Commute.walk):
        actions.append(
            Action(
                "low_traffic_route",
                "commute",
                "Take a low-traffic route",
                "Even one block away from a main road, PM levels drop noticeably. Use parks and side streets.",
                "Active travellers breathe hard right next to exhaust pipes; routes matter more than distance.",
                priority=6 + ctx.level,
                exposure_cut_pct=30,
                **_dose_fields(ctx.pm24 * ROAD_EXPOSURE_SHARE * BREATH_EXERCISE * (km / 12)),
            )
        )
    if profile.commute != Commute.work_from_home and ctx.level >= SEVERE_RISK_LEVEL and km > 0:
        actions.append(
            Action(
                "wfh_bad_days",
                "commute",
                "Work from home on severe days",
                "Ask your employer for remote work when AQI is 'Unhealthy' or worse; "
                "share the forecast as justification.",
                "Removes your commute exposure and your commute emissions in one step.",
                priority=6 + ctx.level,
                exposure_cut_pct=100,
                co2_saved_kg_week=round(km * 2 * co2_ef, 2),
                tailpipe_pm_saved_g_week=round(km * 2 * pm_ef, 3),
            )
        )
    return actions


# ------------------------------------------------------------------ community
def _community_actions(ctx: PlanContext) -> list[Action]:
    """The root cause is collective, so every plan includes a community lever."""
    actions = [
        Action(
            "no_burning",
            "community",
            "Stop open burning on your street",
            "Don't burn leaves, garbage or wood; set up a compost pit with neighbours and report burning to "
            "your municipal helpline/app.",
            "Small fires release dense smoke at ground level, right where people breathe.",
            priority=5 + ctx.level / 2,
        )
    ]
    weekly_km = ctx.profile.commute_km * 2 * COMMUTE_DAYS_PER_WEEK
    if weekly_km > 0 and ctx.profile.commute in (Commute.car, Commute.motorbike):
        co2_ef, _ = EMISSIONS[ctx.profile.commute]
        actions.append(
            Action(
                "society_carpool",
                "community",
                "Start a society or office carpool group",
                "Post the clean-air forecast and a carpool sheet in your residents' or office chat group.",
                "Fewer vehicles at peak hour reduces the smog everyone breathes.",
                priority=4.5 + ctx.level / 2,
                co2_saved_kg_week=round(weekly_km * co2_ef * CARPOOL_SHARE, 2),
            )
        )
    if Member.child in ctx.members:
        actions.append(
            Action(
                "school_no_idling",
                "community",
                "Push for a no-idling zone at the school gate",
                "Ask the school to put up 'engine off' signs and to send AQI-based notices about outdoor activities.",
                "Idling engines at pick-up time put exhaust right at children's breathing height.",
                priority=4 + ctx.level / 2,
            )
        )
    return actions


BUILDERS: tuple[Callable[[PlanContext], list[Action]], ...] = (
    _indoor_actions,
    _routine_actions,
    _health_actions,
    _commute_actions,
    _community_actions,
)


def plan_actions(
    profile: Profile, pm24: float, best_pm: float | None, worst_pm: float | None, risk: JSON, *, limit: int = 8
) -> list[JSON]:
    """Rank the most impactful actions for this household right now.

    Args:
        profile: Validated household profile.
        pm24: Average PM2.5 over the next 24 hours (µg/m³).
        best_pm: PM2.5 of the cleanest time window, if known.
        worst_pm: PM2.5 of the dirtiest time window, if known.
        risk: Output of :func:`app.health.household_risk`.
        limit: Maximum number of actions to return.

    Returns:
        Actions as dicts, highest priority first.
    """
    ctx = PlanContext(profile, pm24, best_pm, worst_pm, risk)
    actions = [action for build in BUILDERS for action in build(ctx)]
    actions.sort(key=lambda a: a.priority, reverse=True)
    return [a.to_dict() for a in actions[:limit]]


def total_impact(actions: list[JSON]) -> JSON:
    """Sum the weekly impact of a set of actions."""
    return {
        "cigarettes_avoided_week": round(sum(a["cigarettes_avoided_week"] for a in actions), 1),
        "co2_saved_kg_week": round(sum(a["co2_saved_kg_week"] for a in actions), 1),
        "tailpipe_pm_saved_g_week": round(sum(a["tailpipe_pm_saved_g_week"] for a in actions), 2),
    }


MYTHS = (
    {
        "myth": "Houseplants purify indoor air.",
        "fact": "You'd need hundreds of plants per room to match one small purifier. Filtration is what works.",
    },
    {
        "myth": "Surgical or cloth masks stop smog.",
        "fact": "They barely filter PM2.5. Only a sealed N95/FFP2 makes a real difference.",
    },
    {
        "myth": "Early morning air is the freshest.",
        "fact": "In winter, calm cold mornings trap smog lowest to the ground — often the worst air of the day.",
    },
    {
        "myth": "Air is cleaner indoors, so I'm safe inside.",
        "fact": "Without sealing or filtration, indoor PM2.5 is often 70–90% of outdoor levels.",
    },
)
