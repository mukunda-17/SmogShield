"use strict";
// SmogShield front-end. No framework; data is only ever written with textContent (never innerHTML).
(() => {
  const $ = (sel) => document.querySelector(sel);
  const STORE_KEY = "smogshield.v1";
  const GUARDIAN_MS = 60 * 60 * 1000;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const state = { place: null, runId: null, guardianTimer: null, lastBand: null, actions: [], tick: null, hour: -1 };

  const STATUS_TEXT = {
    degraded: "The AI model was unavailable, so the built-in rules produced this plan.",
    cancelled: "Stopped. Showing what the agent had gathered so far.",
    timeout: "Time limit reached. Showing what the agent had gathered.",
    step_limit: "Step limit reached. The plan was completed with built-in rules.",
    loop_guard: "The agent repeated a step, so it was halted and the plan completed with built-in rules.",
    blocked: "The agent requested a tool that isn't allowed, so it was halted.",
    killed: "The agent was switched off by the operator.",
    disabled: "The agent is currently switched off by the operator.",
    data_unavailable: "Live air data is unavailable right now. Please try again shortly.",
  };
  const MEMBER_TEXT = {
    child: "children", elderly: "older adults", respiratory: "asthma or COPD", heart: "heart condition",
    pregnant: "pregnancy", outdoor_worker: "outdoor worker", healthy_adult: "adults",
  };

  // ---------- storage (best effort: private mode may throw)
  const store = {
    read() { try { return JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch { return {}; } },
    write(patch) { try { localStorage.setItem(STORE_KEY, JSON.stringify({ ...store.read(), ...patch })); } catch { /* ignore */ } },
  };

  function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "text") node.textContent = v;
      else if (k === "class") node.className = v;
      else node.setAttribute(k, v);
    }
    for (const c of [].concat(children)) if (c != null) node.append(c);
    return node;
  }

  /** Speak a short message to screen-reader users without reading the whole results panel. */
  function announce(message) {
    const node = $("#announcer");
    node.textContent = "";
    requestAnimationFrame(() => { node.textContent = message; });
  }

  // ---------- i18n
  const original = new Map();
  const t = (key, fallback) => (window.SMOG_I18N[document.documentElement.lang] || {})[key] || fallback;
  function applyLanguage(lang) {
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      if (!original.has(node)) original.set(node, node.textContent);
      node.textContent = t(node.dataset.i18n, original.get(node));
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
      if (!node.dataset.phEn) node.dataset.phEn = node.placeholder;
      node.placeholder = t(node.dataset.i18nPlaceholder, node.dataset.phEn);
    });
    store.write({ uiLang: lang });
  }

  function toggle(btn, attr, value) {
    const on = btn.getAttribute("aria-pressed") !== "true";
    btn.setAttribute("aria-pressed", String(on));
    if (on) document.documentElement.setAttribute(attr, value);
    else document.documentElement.removeAttribute(attr);
    store.write({ [attr]: on });
  }

  // ---------- API
  async function api(path, options = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(data.detail) ? "Please check the highlighted details and try again." : data.detail;
      throw new Error(detail || `Something went wrong (${res.status}).`);
    }
    return data;
  }

  async function loadStatus() {
    const pill = $("#agent-status");
    const label = pill.querySelector("span");
    try {
      const h = await api("/api/health");
      label.textContent = h.agent_enabled ? (h.llm === "gemini" ? "Agent online · Gemini" : "Agent online · Offline mode") : "Agent paused";
      pill.className = `status ${h.agent_enabled ? "on" : "off"}`;
    } catch {
      label.textContent = "Server offline";
      pill.className = "status off";
    }
  }

  // ---------- location
  const placeLabel = (p) => [p.name, p.region, p.country].filter(Boolean).join(", ");
  function choosePlace(place) {
    state.place = place;
    $("#place-chosen").textContent = placeLabel(place);
    $("#place-chosen").title = placeLabel(place);
    store.write({ place });
  }

  async function searchPlace() {
    const q = $("#place-query").value.trim();
    const box = $("#place-results");
    box.replaceChildren();
    $("#form-error").textContent = "";
    if (q.length < 2) return;
    try {
      const { results } = await api(`/api/geocode?q=${encodeURIComponent(q)}`);
      if (!results.length) { $("#form-error").textContent = "No matching places. Try a nearby city."; return; }
      results.forEach((p) => {
        const input = el("input", { type: "radio", name: "place" });
        input.addEventListener("change", () => { choosePlace(p); box.replaceChildren(); $("#place-query").value = ""; });
        box.append(el("label", { class: "opt" }, [input, el("span", { text: [p.name, p.region || p.country].filter(Boolean).join(", ") })]));
      });
      if (results.length === 1) box.querySelector("input").click();
    } catch (e) { $("#form-error").textContent = e.message; }
  }

  function useGeolocation() {
    if (!navigator.geolocation) { $("#form-error").textContent = "Location isn't available in this browser."; return; }
    navigator.geolocation.getCurrentPosition(
      (pos) => choosePlace({ name: "Current location", region: "", country: "",
        latitude: +pos.coords.latitude.toFixed(2), longitude: +pos.coords.longitude.toFixed(2) }),
      () => { $("#form-error").textContent = "Location permission was denied. Search for your city instead."; },
      { timeout: 10000, maximumAge: 600000 });
  }

  // ---------- profile
  function readProfile() {
    const f = $("#profile-form");
    const members = [...f.querySelectorAll('input[name="members"]:checked')].map((i) => i.value);
    return {
      latitude: state.place.latitude, longitude: state.place.longitude,
      place_name: state.place.name.slice(0, 80),
      members: members.length ? members : ["healthy_adult"],
      commute: f.commute.value,
      commute_km: Math.min(200, Math.max(0, parseFloat(f.commute_km.value) || 0)),
      has_purifier: f.has_purifier.checked, budget_low: f.budget_low.checked,
      language: f.language.value, simple_language: f.simple_language.checked,
      notes: f.notes.value.slice(0, 300),
    };
  }

  function restoreProfile(saved) {
    if (!saved) return;
    const f = $("#profile-form");
    f.querySelectorAll('input[name="members"]').forEach((i) => { i.checked = saved.members.includes(i.value); });
    for (const k of ["commute", "language"]) if (saved[k]) f[k].value = saved[k];
    f.commute_km.value = saved.commute_km ?? 10;
    for (const k of ["has_purifier", "budget_low", "simple_language"]) f[k].checked = !!saved[k];
  }

  // ---------- view states
  function show(view) {
    for (const id of ["empty", "loading", "results"]) $(`#${id}`).hidden = id !== view;
    $("#content").setAttribute("aria-busy", String(view === "loading"));
  }

  function setRunning(running) {
    const form = $("#profile-form");
    form.classList.toggle("is-running", running);
    $("#run-btn").disabled = running;
    $("#stop-btn").hidden = !running;
    clearInterval(state.tick);
    if (running) {
      const start = Date.now();
      const update = () => { $("#loading-text").textContent = `Agent running · ${Math.round((Date.now() - start) / 1000)}s`; };
      update();
      state.tick = setInterval(update, 1000);
    }
  }

  async function runAgent({ silent = false } = {}) {
    $("#form-error").textContent = "";
    const query = $("#place-query");
    query.removeAttribute("aria-invalid");
    if (!state.place) {
      $("#form-error").textContent = t("pickPlace", "Choose a location first.");
      query.setAttribute("aria-invalid", "true");
      query.focus();
      return;
    }
    const profile = readProfile();
    store.write({ profile });
    state.runId = crypto.randomUUID();
    if (!silent) { setRunning(true); show("loading"); announce("Generating your plan."); }
    try {
      const data = await api("/api/agent/run", { method: "POST", body: JSON.stringify({ run_id: state.runId, profile }) });
      render(data);
      if (!silent) {
        announce(summarise(data));
        $("#results-title").focus({ preventScroll: true });
      }
      guardianCheck(data);
    } catch (e) {
      $("#form-error").textContent = e.message;
      show($("#aqi-value").textContent === "–" ? "empty" : "results");
    } finally {
      setRunning(false);
      state.runId = null;
    }
  }

  async function stopAgent() {
    if (!state.runId) return;
    $("#loading-text").textContent = "Stopping…";
    try { await api(`/api/agent/runs/${state.runId}/cancel`, { method: "POST" }); } catch { /* server deadline still applies */ }
  }

  /** One-sentence result summary for screen readers. */
  function summarise(data) {
    if (data.status === "emergency") return data.message;
    const parts = [STATUS_TEXT[data.status] || "Plan ready."];
    if (data.air && data.air.us_aqi != null) parts.push(`Air quality ${Math.round(data.air.us_aqi)}, ${data.air.band.label}.`);
    if (data.risk) parts.push(`Household risk ${data.risk.level}.`);
    if (data.actions && data.actions.length) parts.push(`${data.actions.length} recommended actions.`);
    return parts.join(" ");
  }

  // ---------- rendering helpers
  const hhmm = (iso) => (iso ? iso.slice(11, 16) : "");
  const day = (iso) => {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleDateString(document.documentElement.lang, { weekday: "short" });
  };
  const fmt = (n, digits = 0) => Number(n).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });

  function countUp(node, target, digits = 0) {
    if (target == null || Number.isNaN(target)) { node.textContent = "–"; return; }
    if (reducedMotion.matches) { node.textContent = fmt(target, digits); return; }
    const start = performance.now();
    const dur = 700;
    const step = (now) => {
      const p = Math.min(1, (now - start) / dur);
      node.textContent = fmt(target * (1 - Math.pow(1 - p, 3)), digits);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function replayReveal() {
    const root = $("#results");
    root.classList.remove("revealed");
    root.querySelectorAll(".reveal").forEach((n, i) => n.style.setProperty("--i", i));
    void root.offsetWidth; // restart CSS animation
    root.classList.add("revealed");
  }

  // ---------- render
  function render(data) {
    show("results");
    const emergency = $("#emergency");
    emergency.hidden = data.status !== "emergency";
    emergency.textContent = data.status === "emergency" ? data.message : "";
    const msg = $("#run-message");
    const note = STATUS_TEXT[data.status];
    msg.hidden = !note;
    msg.textContent = note || "";

    renderAir(data.air);
    renderRisk(data.risk);
    renderCareSigns(data.risk);
    $("#narrative").textContent = data.narrative || "";
    $("#place-meta").textContent = state.place
      ? `${state.place.name} · ${new Date().toLocaleTimeString(document.documentElement.lang, { hour: "2-digit", minute: "2-digit" })}`
      : "";
    renderWindows(data.windows);
    state.actions = data.actions || [];
    renderActions();
    renderMyths(data.myths || []);
    $("#trace").replaceChildren(...(data.trace || []).map((s) => el("li", {}, [el("span", { text: s.kind }), s.detail])));
    // Only show sections this run actually produced (emergency / stopped runs are partial).
    const emergencyRun = data.status === "emergency";
    $("#results .tiles").hidden = emergencyRun || !data.air;
    $("#windows-card").hidden = emergencyRun || !data.windows;
    $("#actions-card").hidden = emergencyRun || !state.actions.length;
    $("#results .duo").hidden = !data.risk && !emergencyRun;
    $("#myths-card").hidden = emergencyRun;
    $("#summary-card").hidden = emergencyRun;
    replayReveal();
    if (matchMedia("(max-width: 880px)").matches) $("#content").scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth" });
  }

  function renderAir(air) {
    const label = $("#aqi-label");
    if (!air) {
      for (const id of ["#aqi-value", "#cig-value", "#trap-value"]) $(id).textContent = "–";
      label.textContent = "";
      $("#who-value").textContent = "";
      $("#trap-text").textContent = "";
      $("#trap-bar").style.width = "0";
      return;
    }
    countUp($("#aqi-value"), air.us_aqi);
    label.textContent = air.band.label;
    label.style.setProperty("--band", `var(--aqi-${air.band.key})`);
    countUp($("#cig-value"), air.exposure.cigarettes_per_day, 1);
    $("#who-value").textContent = `${fmt(air.exposure.times_who_guideline, 1)}× the WHO 24-hour limit`;
    const trap = air.smog_trap;
    countUp($("#trap-value"), trap.index);
    requestAnimationFrame(() => { $("#trap-bar").style.width = `${trap.index || 0}%`; });
    $("#trap-text").textContent = trap.explanation;
  }

  function renderRisk(risk) {
    if (!risk) { $("#risk-value").textContent = "–"; $("#risk-who").textContent = ""; return; }
    $("#risk-value").textContent = risk.level.charAt(0).toUpperCase() + risk.level.slice(1);
    const parts = [`Most at risk: ${MEMBER_TEXT[risk.most_vulnerable] || risk.most_vulnerable}`];
    parts.push(risk.outdoor_exercise_ok ? "Outdoor exercise OK in clean hours" : "Exercise indoors");
    if (risk.mask_advised) parts.push("N95 outdoors");
    $("#risk-who").textContent = parts.join(" · ");
    $("#care-signs").replaceChildren(...risk.seek_care_signs.map((s) => el("li", { text: s })));
  }

  const CARE_SIGNS = [
    "Breathlessness or wheezing that does not settle with rest or usual inhaler",
    "Chest pain or tightness, palpitations",
    "Bluish lips, confusion or unusual drowsiness",
  ];
  function renderCareSigns(risk) {
    if (!risk) $("#care-signs").replaceChildren(...CARE_SIGNS.map((s) => el("li", { text: s })));
  }

  function renderWindows(w) {
    const list = $("#windows-list");
    const tl = $("#timeline");
    const axis = $("#timeline-axis");
    list.replaceChildren(); tl.replaceChildren(); axis.replaceChildren();
    tl.classList.remove("drawn");
    $("#chart-readout").textContent = "";
    state.hour = -1;
    if (!w) return;
    if (!w.timeline || !w.timeline.length) {
      list.append(el("li", { text: "Air is clean through the day, so there's no need to time-shift activities." }));
      return;
    }
    const bestHours = new Set();
    for (const b of w.best || []) {
      list.append(el("li", {}, [`${day(b.start)} ${hhmm(b.start)}–${hhmm(b.end)}`, el("span", { text: `${fmt(b.pm2_5)} µg/m³` })]));
      const startIdx = w.timeline.findIndex((p) => p.time === b.start);
      const endIdx = w.timeline.findIndex((p) => p.time >= b.end);
      for (let i = startIdx; i >= 0 && i < (endIdx < 0 ? w.timeline.length : endIdx); i++) bestHours.add(i);
    }
    let worstIdx = -1;
    if (w.worst) {
      list.append(el("li", { class: "worst" }, [`Avoid ${day(w.worst.start)} ${hhmm(w.worst.start)}`, el("span", { text: `${fmt(w.worst.pm2_5)} µg/m³` })]));
      worstIdx = w.timeline.findIndex((p) => p.time === w.worst.start);
    }
    const vals = w.timeline.map((p) => p.pm2_5);
    const max = Math.max(...vals, 1);
    tl.setAttribute("aria-label", `Hourly PM2.5 for the next ${vals.length} hours, ranging from ${fmt(Math.min(...vals))} to ${fmt(max)} micrograms per cubic metre.`);
    w.timeline.forEach((p, i) => {
      const bar = el("span");
      bar.style.setProperty("--h", `${Math.max(3, (p.pm2_5 / max) * 100)}%`);
      bar.style.setProperty("--i", i);
      if (bestHours.has(i)) bar.classList.add("best");
      else if (worstIdx >= 0 && (i === worstIdx || i === worstIdx + 1)) bar.classList.add("worst");
      bar.addEventListener("mouseenter", () => readHour(w.timeline, i));
      tl.append(bar);
    });
    tl.onmouseleave = () => { $("#chart-readout").textContent = ""; };
    tl.onkeydown = (e) => {
      const moves = { ArrowRight: 1, ArrowLeft: -1, Home: -Infinity, End: Infinity };
      if (!(e.key in moves)) return;
      e.preventDefault();
      const next = Math.min(w.timeline.length - 1, Math.max(0, (state.hour < 0 ? 0 : state.hour + moves[e.key])));
      readHour(w.timeline, Number.isFinite(next) ? next : 0);
    };
    w.timeline.forEach((p, i) => {
      if (i % 6 === 0) {
        const tick = el("span", { text: hhmm(p.time) });
        tick.style.left = `${((i + 0.5) / vals.length) * 100}%`;
        axis.append(tick);
      }
    });
    requestAnimationFrame(() => requestAnimationFrame(() => tl.classList.add("drawn")));
  }

  /** Show one hour's reading (mouse or keyboard) and highlight its bar. */
  function readHour(timeline, i) {
    const p = timeline[i];
    state.hour = i;
    $("#timeline").querySelectorAll("span").forEach((bar, j) => bar.classList.toggle("focus", j === i));
    $("#chart-readout").textContent = `${day(p.time)} ${hhmm(p.time)} · ${fmt(p.pm2_5)} µg/m³`;
  }

  function impactRow(a) {
    const items = [];
    const add = (value, label) => items.push(el("span", {}, [el("b", { text: value }), ` ${label}`]));
    if (a.exposure_cut_pct) add(`−${a.exposure_cut_pct}%`, "exposure");
    if (a.cigarettes_avoided_week) add(fmt(a.cigarettes_avoided_week, 1), "cigarettes/week avoided");
    if (a.co2_saved_kg_week) add(`${fmt(a.co2_saved_kg_week, 1)} kg`, "CO₂/week");
    if (a.tailpipe_pm_saved_g_week) add(`${fmt(a.tailpipe_pm_saved_g_week, 2)} g`, "exhaust PM/week");
    add(a.cost === "free" ? "Free" : a.cost, "");
    return el("div", { class: "impacts" }, items);
  }

  function renderActions() {
    const pledged = new Set(store.read().pledged || []);
    $("#actions").replaceChildren(...state.actions.map((a) => {
      const id = `pledge-${a.id}`;
      const box = el("input", { type: "checkbox", class: "check", id, "aria-describedby": `why-${a.id}` });
      box.checked = pledged.has(a.id);
      box.addEventListener("change", () => {
        const set = new Set(store.read().pledged || []);
        if (box.checked) set.add(a.id); else set.delete(a.id);
        store.write({ pledged: [...set] });
        updateImpact();
      });
      return el("li", { class: "action" }, [
        box,
        el("div", { class: "action-body" }, [
          el("div", { class: "action-title" }, [el("label", { for: id, text: a.title }), el("span", { class: "cat", text: a.category })]),
          el("p", { text: a.how }),
          el("p", { class: "why", id: `why-${a.id}`, text: a.why }),
          impactRow(a),
        ]),
      ]);
    }));
    updateImpact();
  }

  function updateImpact() {
    const pledged = new Set(store.read().pledged || []);
    const chosen = state.actions.filter((a) => pledged.has(a.id));
    const sum = (k) => chosen.reduce((s, a) => s + (a[k] || 0), 0);
    const banner = $("#impact-banner");
    if (!chosen.length) {
      banner.replaceChildren(el("span", { class: "muted", text: "Select actions below to see their combined weekly impact." }));
      return;
    }
    banner.replaceChildren(
      el("span", {}, [el("b", { text: String(chosen.length) }), ` of ${state.actions.length} actions selected`]),
      el("span", {}, [el("b", { text: fmt(sum("cigarettes_avoided_week"), 1) }), " cigarettes/week avoided"]),
      el("span", {}, [el("b", { text: `${fmt(sum("co2_saved_kg_week"), 1)} kg` }), " CO₂/week saved"]),
    );
  }

  function renderMyths(myths) {
    $("#myths").replaceChildren(...myths.map((m) => el("div", {}, [el("dt", { text: m.myth }), el("dd", { text: m.fact })])));
  }

  // ---------- guardian mode
  function guardianCheck(data) {
    const band = data.air?.band?.index;
    if (band == null) return;
    if (state.lastBand != null && band > state.lastBand) {
      const text = `Air quality has worsened to ${data.air.band.label}. Your plan has been updated.`;
      const msg = $("#run-message");
      msg.hidden = false;
      msg.textContent = text;
      if ("Notification" in window && Notification.permission === "granted") new Notification("SmogShield", { body: text });
    }
    state.lastBand = band;
  }

  function setGuardian(on) {
    clearInterval(state.guardianTimer);
    state.guardianTimer = null;
    if (!on) return;
    if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
    state.guardianTimer = setInterval(() => runAgent({ silent: true }), GUARDIAN_MS);
  }

  // ---------- boot
  document.addEventListener("DOMContentLoaded", () => {
    const saved = store.read();
    const uiLang = saved.uiLang || (navigator.language || "en").slice(0, 2);
    $("#ui-lang").value = window.SMOG_I18N[uiLang] ? uiLang : "en";
    applyLanguage($("#ui-lang").value);
    if (saved["data-contrast"]) toggle($("#contrast-toggle"), "data-contrast", "high");
    if (saved["data-text"]) toggle($("#text-toggle"), "data-text", "large");
    if (saved.place) choosePlace(saved.place);
    restoreProfile(saved.profile);

    $("#ui-lang").addEventListener("change", (e) => applyLanguage(e.target.value));
    $("#contrast-toggle").addEventListener("click", (e) => toggle(e.currentTarget, "data-contrast", "high"));
    $("#text-toggle").addEventListener("click", (e) => toggle(e.currentTarget, "data-text", "large"));
    $("#place-search").addEventListener("click", searchPlace);
    $("#place-query").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); searchPlace(); } });
    $("#geo-btn").addEventListener("click", useGeolocation);
    $("#profile-form").addEventListener("submit", (e) => { e.preventDefault(); runAgent(); });
    $("#stop-btn").addEventListener("click", stopAgent);
    $("#guardian").addEventListener("change", (e) => setGuardian(e.target.checked));
    show("empty");
    loadStatus();
  });
})();
