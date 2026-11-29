# 🛡️ SmogShield — the autonomous clean-air agent for families

> **Challenge vertical:** **[Challenge 6] Urban Air Quality Assistant**
>
> A GenAI-powered assistant that helps families and communities get through severe winter smog. It suggests
> **low-emission daily routines, indoor-air fixes and sustainable alternatives**, tailored to their
> **location and lifestyle**, and states the **impact of each choice in numbers**.

![CI](https://github.com/mukunda-17/SmogShield/actions/workflows/ci.yml/badge.svg)

---

## 1. The problem and the root cause

Every winter, cities like Delhi, Lahore, Dhaka and Beijing sit under smog with AQI levels of 200 to 400+. Generic
advice ("stay indoors", "wear a mask") fails families for three reasons:

| Root cause | What families experience | What SmogShield does |
|---|---|---|
| **Physics:** cold, calm air forms a low "lid" (temperature inversion) that traps exhaust and smoke near the ground | "Morning air feels fresh" (often it is the *worst*) | Computes a **smog-trap index** from boundary-layer height and wind, and finds the **cleanest hours** to go out or air the home |
| **Invisible numbers:** "AQI 225" means nothing to most people | No sense of urgency or priority | Converts exposure into **cigarettes per day** (Berkeley Earth estimate) and a multiple of the WHO limit |
| **One-size-fits-all advice** | An asthmatic grandparent, a child at school and a car commuter all get the same tips | An **agent** reasons over the household (vulnerable members, commute, purifier, budget) and **ranks** actions |
| **Collective problem, individual blame** | People feel powerless | Every action shows **personal benefit** (exposure avoided) *and* **community benefit** (CO₂ and tailpipe PM saved) |

## 2. What it does (user journey)

1. **Tell it your context.** Search for a city or use your location, tick who lives with you (children, elderly, asthma/COPD,
   heart condition, pregnancy, outdoor worker), and set your commute, whether you own a purifier, your budget and your language.
2. **The agent runs autonomously.** It decides which tools to call, gathers live data, reasons and plans. A **STOP**
   button can halt it at any moment.
3. **You get a plan for today:**
   - **Air right now:** AQI band (shown in colour *and* text) plus pollutant levels
   - **Like smoking…** cigarette equivalent and multiple of the WHO limit
   - **Smog-trap index:** whether the weather is trapping pollution, explained in plain words
   - **Household risk:** based on the most vulnerable member, whether outdoor exercise is OK and whether a mask is advised
   - **Clean-air windows:** the best 2-hour slots and the worst slot in the next 24 h, with an hourly PM2.5 chart
   - **Ranked actions with quantified impact:** % exposure cut, *cigarettes avoided per week*, kg CO₂ saved, g of tailpipe PM saved, cost
   - **Pledge tally:** tick the actions you'll do and see your combined impact (stored on your device only)
   - **Myth vs fact:** houseplants, surgical masks, "fresh morning air"
   - **Warning signs** for when to see a doctor urgently
   - **Transparent agent trace:** every decision and tool call, so the AI's reasoning can be checked
4. **Guardian mode** (optional) re-runs the agent every hour while the tab is open and sends an alert if the air gets worse.

## 3. Architecture

```
 Browser (vanilla JS, no build step, strict CSP)
   │  POST /api/agent/run {run_id, profile}      POST /api/agent/runs/{id}/cancel  (STOP)
   ▼
 FastAPI ── security headers · rate limiter · body-size cap · Pydantic validation
   │
   ▼
 SmogAgent (guarded observe → decide → act loop)
   ├── Policy: GeminiPolicy (function calling)  ──fallback──▶  RulePolicy (deterministic)
   ├── Toolbox (allow-list): get_air_quality · find_clean_air_windows · assess_household_risk · plan_actions
   ├── Kill switches: global · per-run STOP · step budget · deadline · loop guard · emergency guardrail
   └── Grounding guardrail: the LLM may not answer before plan_actions has run
   │
   ├── health.py   (pure): AQI bands, cigarette equivalence, smog-trap index, clean-air windows, household risk
   ├── planner.py  (pure): ranked actions with an exposure-dose and emissions model
   └── air_quality.py: Open-Meteo air quality, weather and geocoding (no API key), bounded TTL cache
```

| File | Responsibility |
|---|---|
| `app/main.py` | App factory, routes, security middleware, dependency wiring |
| `app/agent.py` | Agent loop, policies, tool allow-list, kill switches |
| `app/health.py` | Pure risk and exposure science (no I/O) |
| `app/planner.py` | Pure recommendation engine and impact model |
| `app/safety.py` | Kill switch, run registry, rate limiter, emergency detector |
| `app/air_quality.py` | Upstream data client and parsing |
| `app/llm.py` | Minimal Gemini REST client (API key in a header, errors sanitised) |
| `app/models.py` | Strict Pydantic input schemas (`extra="forbid"`, ranges, enums, length caps) |
| `static/` | Accessible, responsive single-page UI with English and Hindi interface text |

### Decision logic (how the agent reasons)

- **Gemini policy** (`GEMINI_API_KEY` set): Gemini decides which allow-listed tools to call and which **focus
  categories** fit the household (e.g. `health` and `indoor` for an asthmatic family at AQI 250, `commute` and
  `community` for a healthy car commuter). It must call `plan_actions` before answering, and may only quote
  numbers that tools returned. It replies in the chosen language (8 supported), optionally in simple language.
- **Rule policy** (no key, or the LLM fails): a transparent decision chain. It reads the air, then assesses risk.
  If the air is *Good*, it **skips** the forecast scan because there is nothing to time-shift. At high risk it
  focuses on health and indoor actions; otherwise on routine, commute and community actions.
- **Ranking:** each action gets a priority from its health leverage and the household's risk level. Diversity
  selection keeps the best action from *every* category, so the plan always covers personal protection *and*
  emission reduction.

## 4. Safety and kill switches

| # | Kill switch / guardrail | How |
|---|---|---|
| 1 | **Global kill switch** | `AGENT_ENABLED=false`, or `POST /api/admin/kill-switch` with an `X-Admin-Token` header (constant-time compare). The endpoint returns 404 unless `ADMIN_TOKEN` is set |
| 2 | **User STOP** | The UI's STOP button calls `/cancel`. The loop checks every 250 ms, so it also aborts an LLM call in progress |
| 3 | **Step budget** | `AGENT_MAX_STEPS` tool calls per run (clamped to 1–12) |
| 4 | **Wall-clock deadline** | `AGENT_TIMEOUT_SECONDS` per run (5–60) |
| 5 | **Tool allow-list and loop guard** | Unknown tools are blocked; each tool can be called at most twice |
| 6 | **Emergency guardrail** | Emergency phrases in English and Hindi ("can't breathe", "chest pain", "बेहोश") halt planning and show emergency-number guidance |
| 7 | **Graceful degradation** | If the LLM errors, the run continues on the rule policy (status `degraded`) |
| 8 | **Grounding** | The LLM's answer is rejected once if it skipped `plan_actions`, which prevents made-up numbers |
| 9 | **Completeness fallback** | After a timeout or step limit, missing pieces are filled in deterministically so the family still gets a plan |

**Other security measures:** strict CSP (`script-src 'self'`, no inline JS or CSS), `X-Frame-Options: DENY`, `nosniff`,
`no-referrer`, `Cache-Control: no-store` on the API. Every input is validated by Pydantic (bounded numbers, enums,
300-character notes with control characters stripped, unknown fields rejected). Request bodies are capped at 8 KB,
and each IP is rate-limited with a sliding window. The LLM never receives coordinates (location is resolved
server-side) and user notes are wrapped as untrusted `<user_notes>` data to reduce prompt-injection risk. The UI
never uses `innerHTML` with data. Coordinates are rounded to about 1 km before caching. Secrets live only in
`.env` (git-ignored) and the Docker image runs as a non-root user.

## 5. Efficiency

- **Bounded memory:** LRU+TTL cache (256 entries, 15 min), bounded run registry and rate-limit table. Memory
  stays flat under load.
- **Few upstream calls:** one air-quality and one weather request per ~1 km cell per 15 minutes, shared by everyone nearby.
- **Lightweight:** 4 runtime dependencies, no frontend framework or build step, and a repo under 200 KB.
- **Async I/O** throughout, with a single shared HTTP connection pool.
- **Compact LLM context:** tools return trimmed JSON (no hourly arrays), and a fast `flash-lite` model is the default.

## 6. Testing

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .   # lint (incl. docstrings, type hints, complexity <= 10)
mypy                                     # static types for every function in app/
pytest --cov                             # tests + coverage
```

86 tests, **100% line coverage**, all offline (upstream APIs and the LLM are mocked with `httpx.MockTransport` and
scripted fakes). They cover:

- **Science:** AQI bands, cigarette maths, smog-trap index, non-overlapping clean windows, risk escalation for sensitive members
- **Planner:** personalisation (purifier owner, child, cyclist, car commuter), CO₂ maths, ranking, diversity
- **Agent:** every kill switch (global, STOP *during* a slow LLM call, deadline, step budget, loop guard, blocked
  tool, emergency), LLM degradation, grounding guardrail, upstream outage, language routing
- **API:** validation (422s), security headers, admin-token auth, rate limiting (429), body cap (413)
- **LLM client:** key sent in a header and never in the URL, errors never leak the key, transient failures retried once
- **Failure paths:** weather or geocoding outages, timeouts with a dead upstream, kill switch flipped mid-run, cache recency, `.env` parsing

CI (GitHub Actions) runs ruff (lint + format), mypy and the tests with a **100% coverage gate** on every push.

## 7. Accessibility and inclusivity

- Semantic HTML with an unbroken heading order, a skip link and labelled controls; `role="alert"` for emergencies
- A dedicated screen-reader announcer speaks a one-line result summary, and focus moves to the results when a plan is ready
- The hourly chart is keyboard-operable (arrow keys, Home/End) with a spoken readout, plus a text summary and list
- Colour is never the only signal (AQI band is always written out); invalid fields are flagged with `aria-invalid`
- **High-contrast** and **larger-text** toggles; respects `prefers-color-scheme` and `prefers-reduced-motion`
- 44 px touch targets; mobile-first responsive layout; print stylesheet
- Interface in **English and Hindi**; agent answers in **8 languages** (English, Hindi, Bengali, Tamil, Marathi, Urdu,
  Spanish, Chinese) with an optional **simple-language** mode (reading age 10)
- Budget-aware: a DIY purifier for about ₹1,500 instead of an expensive branded one; works on low-end phones
- Works with **no API key** (offline rule policy) and in any country (global Open-Meteo / CAMS data)

## 8. Run it

```bash
git clone https://github.com/mukunda-17/SmogShield.git && cd SmogShield
pip install -r requirements.txt
cp .env.example .env        # optional: add GEMINI_API_KEY for the Gemini policy
uvicorn app.main:app --reload
# open http://localhost:8000   (API docs: /api/docs)
```

**Docker / Google Cloud Run**

```bash
docker build -t smogshield . && docker run -p 8080:8080 --env-file .env smogshield
# or
gcloud run deploy smogshield --source . --set-env-vars GEMINI_API_KEY=...,ADMIN_TOKEN=...
```

**Free hosting (Render)**: [Deploy to Render](https://render.com/deploy?repo=https://github.com/mukunda-17/SmogShield)
uses [`render.yaml`](render.yaml); paste your `GEMINI_API_KEY` when prompted. Without a key the agent
runs on the rule-based policy. Free instances sleep after 15 idle minutes, so the first visit can take ~50 s.

**Kill switch (operator)**

```bash
curl -X POST localhost:8000/api/admin/kill-switch -H "X-Admin-Token: $ADMIN_TOKEN" \
     -H "Content-Type: application/json" -d '{"enabled": false}'
```

## 9. Assumptions

- **Data:** Open-Meteo Air Quality (Copernicus CAMS model, ~11–40 km grid) is used for current values and the 48 h
  forecast. Hyper-local hotspots, such as next to a highway, can be worse than modelled.
- **Cigarette equivalence:** 22 µg/m³ of PM2.5 over 24 h ≈ 1 cigarette (Berkeley Earth). One cigarette's inhaled
  dose ≈ 22 µg/m³ × 24 h × 0.6 m³/h ≈ 317 µg.
- **Breathing rates:** rest 0.5, light activity 1.2, exercise 2.5 m³/h (adult). Children are treated as more
  sensitive through risk escalation rather than a separate dose model.
- **Indoor/outdoor PM2.5 ratios:** windows open 0.9, sealed 0.6, HEPA purifier 0.3, DIY box-fan filter 0.35.
- **Emission factors per passenger-km:** car 0.17 kg CO₂ / 5 mg PM; motorbike 0.08 kg / 8 mg; bus 0.06 kg / 2 mg;
  metro 0.03 kg / 0. Commute is 5 days a week, round trip.
- **Smog trap:** an hour counts as "trapped" when the boundary layer is under 300 m and wind is under 8 km/h.
- Impact figures are **order-of-magnitude estimates for decision support**, not measurements.
- SmogShield gives **general wellbeing guidance, not medical advice**. It never diagnoses or prescribes, and it
  redirects emergencies to emergency services.
- Pledges and preferences are stored only in the browser's `localStorage`. No accounts and no server-side
  personal data.

## 10. What's novel

1. **Smog-trap index:** explains *why* today is bad (inversion physics), not only *that* it is bad.
2. **Cigarette-equivalent impact ledger:** every action states how many "cigarettes per week" it keeps out of your family's lungs.
3. **Clean-air windows:** forecast-driven timing for exercise, errands and ventilation.
4. **Dual-benefit actions:** personal exposure avoided *plus* CO₂ and tailpipe PM avoided for the city.
5. **Explainable autonomous agent:** visible trace, LLM decisions grounded in tool output, and nine layers of kill switches and guardrails.
6. **Works for everyone:** no key required, 8 languages, simple-language mode, low-budget options, high contrast.

---
*Built for PromptWars: Challenge 6, Urban Air Quality Assistant.* MIT License.
