"use strict";
// SmogShield front-end. No framework, no innerHTML with data: every value is set via textContent.
(() => {
  const $ = (sel) => document.querySelector(sel);
  const STORE_KEY = "smogshield.v1";
  const GUARDIAN_MS = 60 * 60 * 1000;
  const state = { place: null, runId: null, controller: null, guardianTimer: null, lastBand: null, actions: [] };

  // ---------- storage (best effort: private mode may throw)
  const store = {
    read() { try { return JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch { return {}; } },
    write(patch) { try { localStorage.setItem(STORE_KEY, JSON.stringify({ ...store.read(), ...patch })); } catch { /* ignore */ } },
  };

  // ---------- DOM helper
  function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "text") node.textContent = v;
      else if (k === "class") node.className = v;
      else node.setAttribute(k, v);
    }
    for (const c of [].concat(children)) if (c) node.append(c);
    return node;
  }

  // ---------- i18n
  const original = new Map();
  function t(key, fallback) {
    const lang = document.documentElement.lang;
    return (window.SMOG_I18N[lang] || {})[key] || fallback;
  }
  function applyLanguage(lang) {
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.dataset.i18n;
      if (!original.has(node)) original.set(node, node.textContent);
      node.textContent = t(key, original.get(node));
    });
    store.write({ uiLang: lang });
  }

  // ---------- accessibility prefs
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
      const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
      throw new Error(detail || `Request failed (${res.status})`);
    }
    return data;
  }

  async function loadStatus() {
    const pill = $("#agent-status");
    try {
      const h = await api("/api/health");
      pill.textContent = h.agent_enabled ? `Agent on · ${h.llm === "gemini" ? "Gemini" : "offline rules"}` : "Agent off (kill switch)";
      pill.className = `pill ${h.agent_enabled ? "on" : "off"}`;
    } catch { pill.textContent = "Server unreachable"; pill.className = "pill off"; }
  }

  // ---------- location
  function choosePlace(place) {
    state.place = place;
    $("#place-chosen").textContent = `📍 ${place.name}${place.region ? ", " + place.region : ""}${place.country ? ", " + place.country : ""}`;
    store.write({ place });
  }

  async function searchPlace() {
    const q = $("#place-query").value.trim();
    const box = $("#place-results");
    box.replaceChildren();
    if (q.length < 2) return;
    try {
      const { results } = await api(`/api/geocode?q=${encodeURIComponent(q)}`);
      if (!results.length) { box.append(el("p", { class: "muted", text: "No matches. Try a nearby city." })); return; }
      results.forEach((p, i) => {
        const input = el("input", { type: "radio", name: "place", value: String(i) });
        input.addEventListener("change", () => choosePlace(p));
        box.append(el("label", {}, [input, el("span", { text: ` ${p.name}, ${p.region || ""} ${p.country}`.replace(/\s+,/g, ",") })]));
      });
      box.querySelector("input").click();
    } catch (e) { box.append(el("p", { class: "error", text: e.message })); }
  }

  function useGeolocation() {
    if (!navigator.geolocation) { $("#form-error").textContent = "Geolocation is not available in this browser."; return; }
    navigator.geolocation.getCurrentPosition(
      (pos) => choosePlace({ name: "My location", region: "", country: "",
        latitude: +pos.coords.latitude.toFixed(2), longitude: +pos.coords.longitude.toFixed(2) }),
      () => { $("#form-error").textContent = "Location permission denied — search for your city instead."; },
      { timeout: 10000, maximumAge: 600000 });
  }

  // ---------- profile
  function readProfile() {
    const f = $("#profile-form");
    const members = [...f.querySelectorAll('input[name="members"]:checked')].map((i) => i.value);
    const km = Math.min(200, Math.max(0, parseFloat(f.commute_km.value) || 0));
    return {
      latitude: state.place.latitude, longitude: state.place.longitude,
      place_name: state.place.name.slice(0, 80),
      members: members.length ? members : ["healthy_adult"],
      commute: f.commute.value, commute_km: km,
      has_purifier: f.has_purifier.checked, budget_low: f.budget_low.checked,
      language: f.language.value, simple_language: f.simple_language.checked,
      notes: f.notes.value.slice(0, 300),
    };
  }

  function restoreProfile(saved) {
    const f = $("#profile-form");
    if (!saved) return;
    f.querySelectorAll('input[name="members"]').forEach((i) => { i.checked = saved.members.includes(i.value); });
    for (const k of ["commute", "language"]) if (saved[k]) f[k].value = saved[k];
    f.commute_km.value = saved.commute_km ?? 10;
    for (const k of ["has_purifier", "budget_low", "simple_language"]) f[k].checked = !!saved[k];
  }

  // ---------- agent run with STOP kill switch
  function setRunning(running) {
    $("#run-btn").disabled = running;
    $("#stop-btn").disabled = !running;
    const p = $("#progress");
    p.classList.toggle("busy", running);
    p.textContent = running ? `${t("working", "Agent is working")}: reading air data, assessing risk, planning…` : "";
  }

  async function runAgent({ silent = false } = {}) {
    $("#form-error").textContent = "";
    if (!state.place) { $("#form-error").textContent = t("pickPlace", "Please choose a location first."); return; }
    const profile = readProfile();
    store.write({ profile });
    state.runId = crypto.randomUUID();
    state.controller = new AbortController();
    if (!silent) setRunning(true);
    try {
      const data = await api("/api/agent/run", {
        method: "POST", signal: state.controller.signal,
        body: JSON.stringify({ run_id: state.runId, profile }),
      });
      render(data);
      guardianCheck(data);
    } catch (e) {
      if (e.name !== "AbortError") $("#form-error").textContent = e.message;
    } finally {
      setRunning(false);
      state.runId = null;
    }
  }

  async function stopAgent() {
    const id = state.runId;
    if (!id) return;
    $("#progress").textContent = "Stopping…";
    try { await api(`/api/agent/runs/${id}/cancel`, { method: "POST" }); } catch { /* server enforces timeout anyway */ }
  }

  // ---------- rendering
  const fmtTime = (iso) => iso ? iso.slice(11, 16) : "";
  const fmtDay = (iso) => {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleDateString(document.documentElement.lang, { weekday: "short" });
  };

  function render(data) {
    $("#results").hidden = false;
    const emergency = $("#emergency");
    emergency.hidden = data.status !== "emergency";
    emergency.textContent = data.status === "emergency" ? data.message : "";
    const msg = $("#run-message");
    msg.hidden = !data.message || data.status === "emergency";
    msg.textContent = data.message ? `${data.status.replace("_", " ")}: ${data.message}` : "";

    renderAir(data.air);
    renderRisk(data.risk);
    $("#narrative").textContent = data.narrative || "";
    renderWindows(data.windows);
    state.actions = data.actions || [];
    renderActions();
    renderMyths(data.myths || []);
    $("#trace").replaceChildren(...(data.trace || []).map((s) => el("li", { text: `[${s.kind}] ${s.detail}` })));
    $("#results-title").focus?.();
    $("#results").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }

  function renderAir(air) {
    if (!air) { $("#aqi-value").textContent = "–"; return; }
    $("#aqi-value").textContent = air.us_aqi != null ? Math.round(air.us_aqi) : "–";
    const label = $("#aqi-label");
    label.textContent = `${air.band.label} (US AQI)`;
    label.className = `band b-${air.band.key}`;
    const parts = [["PM2.5", air.pm2_5], ["PM10", air.pm10], ["NO₂", air.no2], ["O₃", air.ozone]]
      .filter(([, v]) => v != null).map(([k, v]) => `${k} ${Math.round(v)} µg/m³`);
    $("#pollutants").textContent = parts.join(" · ");
    const cig = air.exposure.cigarettes_per_day;
    $("#cig-value").textContent = `${cig} ${t("cigsToday", "cigarettes today")}`;
    $("#cig-icons").replaceChildren(...Array.from({ length: Math.min(30, Math.round(cig)) }, () => el("i")));
    $("#who-value").textContent = `${air.exposure.times_who_guideline}× the WHO daily PM2.5 limit (24 h average ${air.exposure.pm2_5_24h_avg} µg/m³)`;
    const trap = air.smog_trap;
    $("#trap-value").textContent = trap.index == null ? "n/a" : `${trap.index}/100`;
    $("#trap-meter").value = trap.index || 0;
    $("#trap-text").textContent = trap.explanation;
  }

  function renderRisk(risk) {
    if (!risk) return;
    $("#risk-value").textContent = risk.level.toUpperCase();
    $("#risk-who").textContent = `Most vulnerable: ${risk.most_vulnerable.replace("_", " ")}. ` +
      (risk.outdoor_exercise_ok ? "Outdoor exercise OK in clean windows." : "Keep exercise indoors today.") +
      (risk.mask_advised ? " N95 advised outdoors." : "");
    $("#care-signs").replaceChildren(...risk.seek_care_signs.map((s) => el("li", { text: s })));
  }

  function renderWindows(w) {
    const list = $("#windows-list");
    const tl = $("#timeline");
    list.replaceChildren();
    tl.replaceChildren();
    if (!w || !w.best || !w.best.length) { list.append(el("li", { text: "Forecast not needed: air is clean all day." })); return; }
    w.best.forEach((b) => list.append(el("li", { text: `✓ ${fmtDay(b.start)} ${fmtTime(b.start)}–${fmtTime(b.end)} · ${b.pm2_5} µg/m³` })));
    if (w.worst) list.append(el("li", { class: "worst", text: `✗ Avoid ${fmtDay(w.worst.start)} ${fmtTime(w.worst.start)} · ${w.worst.pm2_5} µg/m³` }));
    const vals = w.timeline.map((p) => p.pm2_5);
    const max = Math.max(...vals, 1), min = Math.min(...vals);
    tl.setAttribute("aria-label", `Hourly PM2.5 for the next ${vals.length} hours, from ${Math.round(min)} to ${Math.round(max)} µg/m³`);
    w.timeline.forEach((p) => {
      const bar = el("span", { title: `${fmtTime(p.time)}: ${p.pm2_5} µg/m³` });
      bar.style.height = `${Math.max(4, (p.pm2_5 / max) * 100)}%`;
      if (p.pm2_5 >= max * 0.85) bar.classList.add("hi");
      else if (p.pm2_5 <= min * 1.15) bar.classList.add("lo");
      tl.append(bar);
    });
  }

  function impactChips(a) {
    const chips = [];
    if (a.exposure_cut_pct) chips.push(`−${a.exposure_cut_pct}% exposure`);
    if (a.cigarettes_avoided_week) chips.push(`🚭 ${a.cigarettes_avoided_week} cigarettes/week avoided`);
    if (a.co2_saved_kg_week) chips.push(`🌱 ${a.co2_saved_kg_week} kg CO₂/week saved`);
    if (a.tailpipe_pm_saved_g_week) chips.push(`💨 ${a.tailpipe_pm_saved_g_week} g PM emissions/week cut`);
    chips.push(`💰 ${a.cost}`);
    return el("div", { class: "impacts" }, chips.map((c) => el("span", { text: c })));
  }

  function renderActions() {
    const pledged = new Set(store.read().pledged || []);
    const list = $("#actions");
    list.replaceChildren(...state.actions.map((a) => {
      const box = el("input", { type: "checkbox", id: `pledge-${a.id}`, "aria-describedby": `why-${a.id}` });
      box.checked = pledged.has(a.id);
      box.addEventListener("change", () => {
        const set = new Set(store.read().pledged || []);
        box.checked ? set.add(a.id) : set.delete(a.id);
        store.write({ pledged: [...set] });
        updateImpact();
      });
      return el("li", { class: "action" }, [
        el("header", {}, [box, el("div", {}, [
          el("h4", {}, el("label", { for: `pledge-${a.id}`, text: a.title })),
          el("span", { class: "tag", text: a.category }),
        ])]),
        el("p", { text: a.how }),
        el("p", { class: "muted", id: `why-${a.id}`, text: `Why: ${a.why}` }),
        impactChips(a),
      ]);
    }));
    updateImpact();
  }

  function updateImpact() {
    const pledged = new Set(store.read().pledged || []);
    const chosen = state.actions.filter((a) => pledged.has(a.id));
    const sum = (k) => chosen.reduce((s, a) => s + (a[k] || 0), 0);
    const banner = $("#impact-banner");
    banner.textContent = chosen.length
      ? `Your pledge: ${chosen.length} actions · ≈${sum("cigarettes_avoided_week").toFixed(1)} cigarettes/week of smoke kept out of your lungs · ${sum("co2_saved_kg_week").toFixed(1)} kg CO₂/week less for your city.`
      : "Tick actions below to see the combined impact of your choices.";
  }

  function renderMyths(myths) {
    $("#myths").replaceChildren(...myths.flatMap((m) => [el("dt", { text: m.myth }), el("dd", { text: m.fact })]));
  }

  // ---------- guardian mode (autonomous re-checks while the tab is open)
  function guardianCheck(data) {
    const band = data.air?.band?.index;
    if (band == null) return;
    if (state.lastBand != null && band > state.lastBand) {
      const text = `Air quality worsened to "${data.air.band.label}". Your plan has been updated.`;
      $("#progress").textContent = `⚠ ${text}`;
      if ("Notification" in window && Notification.permission === "granted") new Notification("SmogShield", { body: text });
    }
    state.lastBand = band;
  }

  function setGuardian(on) {
    clearInterval(state.guardianTimer);
    state.guardianTimer = null;
    if (on) {
      if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
      state.guardianTimer = setInterval(() => runAgent({ silent: true }), GUARDIAN_MS);
    }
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
    $("#results-title").setAttribute("tabindex", "-1");
    loadStatus();
  });
})();
