"use strict";
/* Darwin's Engine page. No libraries. Talks to app.py through /api/... */

const $ = (id) => document.getElementById(id);
const IDLE = ["idle", "finished", "stopped", "failed"];

let info = null;        // fixed facts from the server
let snap = null;        // latest state from the server
let shownLog = 0;       // how many log lines are already on screen
let drawnPoints = -1;   // chart redraw only when something changed
let drawnSize = "";

/* ------------------------------------------------------------------ talking to the server */
async function api(path, method = "GET", body = null) {
  const opt = { method, headers: {} };
  if (body !== null) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const r = await fetch(path, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = describeError((await r.json()).detail); } catch (e) { /* keep statusText */ }
    throw new Error(msg);
  }
  return r.json();
}

const LABELS = {
  population_size: "Population size", max_generations: "Max generations",
  mutation_rate_pct: "Mutation rate", crossover_rate_pct: "Crossover rate",
  evolution_seed: "Evolution seed", dataset_seed: "Dataset seed",
  oob_policy: "Out-of-bounds", allow_store: "allow STORE",
};

function describeError(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {   // validation errors from the server, in plain words
    return detail.map((d) => {
      const field = (d.loc || []).slice(1).join(" ");
      const name = LABELS[field] || field || "Input";
      const ctx = d.ctx || {};
      let what = d.msg;
      if (d.type.includes("greater_than_equal")) what = `must be at least ${ctx.ge}`;
      else if (d.type.includes("less_than_equal")) what = `must be at most ${ctx.le}`;
      else if (d.type.startsWith("int")) what = "must be a whole number";
      else if (d.type.startsWith("float")) what = "must be a number";
      return `${name} ${what}.`;
    }).join("\n");
  }
  return "Unknown error";
}

/* ------------------------------------------------------------------ the parameters box */
const FORM_IDS = ["f-pop", "f-mut", "f-cross", "f-gens", "f-eseed", "f-dseed", "f-oob", "f-store"];

function readForm() {
  return {
    population_size: parseInt($("f-pop").value, 10),
    mutation_rate_pct: parseFloat($("f-mut").value),
    crossover_rate_pct: parseFloat($("f-cross").value),
    max_generations: parseInt($("f-gens").value, 10),
    evolution_seed: parseInt($("f-eseed").value, 10),
    dataset_seed: parseInt($("f-dseed").value, 10),
    allow_store: $("f-store").checked,
    oob_policy: $("f-oob").value,
  };
}

function writeForm(c) {
  $("f-pop").value = c.population_size;
  $("f-mut").value = c.mutation_rate_pct;
  $("f-cross").value = c.crossover_rate_pct;
  $("f-gens").value = c.max_generations;
  $("f-eseed").value = c.evolution_seed;
  $("f-dseed").value = c.dataset_seed;
  $("f-store").checked = !!c.allow_store;
  $("f-oob").value = c.oob_policy || "noop";
}

/* ------------------------------------------------------------------ controls */
async function act(kind) {
  try {
    if (kind === "start" || kind === "step") await api("/api/" + kind, "POST", readForm());
    else await api("/api/" + kind, "POST");
  } catch (e) {
    msgbox("Darwin's Engine", e.message, "warn");
  }
  await poll();
}

function can(kind, state) {
  const idle = IDLE.includes(state);
  if (kind === "start") return idle || state === "paused" || state === "pausing";
  if (kind === "pause") return state === "running";
  if (kind === "stop") return !idle && state !== "stopping";
  if (kind === "step") return idle || state === "paused";
  return false;
}

function doAction(name) {
  if (name === "reset") { if (info) writeForm(info.defaults); return; }
  if (name === "about") { showAbout(); return; }
  act(name);
}

$("b-start").onclick = () => act("start");
$("b-pause").onclick = () => act("pause");
$("b-stop").onclick = () => act("stop");
$("b-step").onclick = () => act("step");

/* ------------------------------------------------------------------ menus */
const MENUS = [
  ["File", [["Reset Parameters", "reset"]]],
  ["Experiment", [["Start", "start"], ["Pause", "pause"], ["Stop", "stop"], ["-"], ["Step", "step"]]],
  ["Help", [["About Darwin's Engine...", "about"]]],
];
let openMenu = null;

function buildMenus() {
  const bar = $("menubar");
  MENUS.forEach(([title, items], idx) => {
    const t = document.createElement("div");
    t.className = "menu-title";
    t.textContent = title;
    t.onclick = (ev) => { ev.stopPropagation(); toggleMenu(idx, t); };
    t.onmouseenter = () => { if (openMenu !== null && openMenu !== idx) toggleMenu(idx, t, true); };
    bar.appendChild(t);
  });
}

function closeMenu() {
  document.querySelectorAll(".dropdown").forEach((d) => d.remove());
  document.querySelectorAll(".menu-title.open").forEach((t) => t.classList.remove("open"));
  openMenu = null;
}

function toggleMenu(idx, titleEl, forceOpen = false) {
  const wasOpen = openMenu === idx;
  closeMenu();
  if (wasOpen && !forceOpen) return;
  openMenu = idx;
  titleEl.classList.add("open");
  const dd = document.createElement("div");
  dd.className = "dropdown";
  dd.style.left = titleEl.offsetLeft + "px";
  const state = snap ? snap.state : "idle";
  MENUS[idx][1].forEach(([label, action]) => {
    if (label === "-") {
      const s = document.createElement("div"); s.className = "menu-sep"; dd.appendChild(s); return;
    }
    const it = document.createElement("div");
    it.className = "menu-item";
    const enabled = ["reset", "about"].includes(action)
      ? (action !== "reset" || IDLE.includes(state))
      : can(action, state);
    if (!enabled) it.classList.add("disabled");
    it.textContent = label;
    it.onclick = (ev) => { ev.stopPropagation(); closeMenu(); doAction(action); };
    dd.appendChild(it);
  });
  $("menubar").appendChild(dd);
}
document.addEventListener("click", closeMenu);

/* ------------------------------------------------------------------ message boxes */
function msgbox(title, text, kind = "info") {
  const icon = kind === "warn"
    ? '<svg class="dialog-icon" viewBox="0 0 32 32"><path d="M16 3 L30 28 H2 Z" fill="#ffe040" stroke="#000" stroke-width="1.5"/><rect x="14.5" y="11" width="3" height="10" fill="#000"/><rect x="14.5" y="23" width="3" height="3" fill="#000"/></svg>'
    : '<svg class="dialog-icon" viewBox="0 0 32 32"><circle cx="16" cy="16" r="13" fill="#2a5fd0" stroke="#0a246a" stroke-width="1.5"/><rect x="14.5" y="14" width="3" height="10" fill="#fff"/><rect x="14.5" y="8" width="3" height="3" fill="#fff"/></svg>';
  const host = $("dialog-host");
  host.innerHTML =
    '<div class="overlay"><div class="dialog" role="dialog">' +
    '<div class="titlebar"><span class="title"></span></div>' +
    '<div class="dialog-body">' + icon + '<div class="dialog-text"></div></div>' +
    '<div class="dialog-buttons"><button class="btn" id="dlg-ok">OK</button></div></div></div>';
  host.querySelector(".title").textContent = title;
  host.querySelector(".dialog-text").textContent = text;
  const close = () => { host.innerHTML = ""; document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Enter" || e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  $("dlg-ok").onclick = close;
  $("dlg-ok").focus();
}

function showAbout() {
  const i = info || {};
  msgbox("About Darwin's Engine",
    "Darwin's Engine v1.0\nEvolutionary Algorithm Discovery Laboratory\n\n" +
    `Engine version ${i.engine_version || "?"}   Specification ${i.spec || "?"}\n` +
    `Python ${i.python_version || "?"}\n\n` +
    "A Genetic Programming laboratory that evolves a sorting program\n" +
    "for arrays of 6 numbers.\n\n" +
    `Database: ${i.database || "?"}`);
}

/* ------------------------------------------------------------------ chart */
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

function drawChart() {
  const host = $("chart");
  const w = host.clientWidth, h = host.clientHeight;
  if (w < 60 || h < 60) return;
  const hist = snap ? snap.history : [];
  const maxGen = Math.max(1, (snap && snap.max_generations) || Number($("f-gens").value) || 200);
  const m = { l: 46, r: 14, t: 12, b: 36 };
  const pw = w - m.l - m.r, ph = h - m.t - m.b;
  const X = (g) => m.l + (g / maxGen) * pw;
  const Y = (f) => m.t + (1 - Math.min(100, Math.max(0, f)) / 100) * ph;
  const font = 'font-family="Tahoma, Verdana, sans-serif" font-size="11"';
  let s = `<svg width="${w}" height="${h}" xmlns="http://www.w3.org/2000/svg">`;

  for (let v = 0; v <= 100; v += 20) {
    s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e2e2e2"/>`;
    s += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" ${font}>${v}</text>`;
  }
  const step = niceStep(maxGen / 8);
  for (let g = 0; g <= maxGen; g += step) {
    s += `<line x1="${X(g)}" x2="${X(g)}" y1="${m.t}" y2="${m.t + ph}" stroke="#eeeeee"/>`;
    s += `<text x="${X(g)}" y="${m.t + ph + 15}" text-anchor="middle" ${font}>${g}</text>`;
  }
  s += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="none" stroke="#808080"/>`;
  s += `<text x="${m.l + pw / 2}" y="${h - 6}" text-anchor="middle" ${font}>Generation</text>`;
  s += `<text transform="translate(13 ${m.t + ph / 2}) rotate(-90)" text-anchor="middle" ${font}>Fitness (0 - 100)</text>`;

  const line = (idx, color) => {
    if (!hist.length) return "";
    const pts = hist.map((p) => `${X(p[0]).toFixed(1)},${Y(p[idx]).toFixed(1)}`).join(" ");
    const last = hist[hist.length - 1];
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.6" stroke-linejoin="round"/>` +
           `<rect x="${X(last[0]) - 2}" y="${Y(last[idx]) - 2}" width="5" height="5" fill="${color}"/>`;
  };
  s += line(2, "#d01010");   // average
  s += line(1, "#1030d0");   // best

  const lx = w - m.r - 128, ly = m.t + ph - 52;
  s += `<rect x="${lx}" y="${ly}" width="118" height="42" fill="#fff" stroke="#808080"/>`;
  s += `<line x1="${lx + 8}" x2="${lx + 32}" y1="${ly + 14}" y2="${ly + 14}" stroke="#1030d0" stroke-width="2"/>`;
  s += `<text x="${lx + 38}" y="${ly + 18}" ${font}>Best Fitness</text>`;
  s += `<line x1="${lx + 8}" x2="${lx + 32}" y1="${ly + 30}" y2="${ly + 30}" stroke="#d01010" stroke-width="2"/>`;
  s += `<text x="${lx + 38}" y="${ly + 34}" ${font}>Average Fitness</text>`;
  s += "</svg>";
  host.innerHTML = s;
  drawnPoints = hist.length;
  drawnSize = w + "x" + h + ":" + maxGen;
}

/* ------------------------------------------------------------------ drawing the whole page */
const STATUS_TEXT = {
  idle: "Ready", running: "Running...", pausing: "Pausing...", paused: "Paused",
  stopping: "Stopping...", finished: "Finished", stopped: "Stopped", failed: "Failed",
};

function clock(sec) {
  const s = Math.floor(sec);
  const p = (n) => String(n).padStart(2, "0");
  return `${p(Math.floor(s / 3600))}:${p(Math.floor((s % 3600) / 60))}:${p(s % 60)}`;
}

function fmt(x, d = 2) { return x === null || x === undefined ? "-" : Number(x).toFixed(d); }

function render() {
  if (!snap) return;
  const st = snap.state;

  for (const [id, kind] of [["b-start", "start"], ["b-pause", "pause"], ["b-stop", "stop"], ["b-step", "step"]]) {
    $(id).disabled = !can(kind, st);
  }
  $("b-start").querySelector("span").textContent = (st === "paused" || st === "pausing") ? "Resume" : "Start";

  const locked = !IDLE.includes(st);
  FORM_IDS.forEach((id) => { $(id).disabled = locked; });
  $("params").querySelector(".form").classList.toggle("locked", locked);

  $("v-gen").textContent = snap.generation === null ? "-" : snap.generation.toLocaleString();
  $("v-best").textContent = fmt(snap.best_fitness);
  $("v-mean").textContent = fmt(snap.mean_fitness);
  $("v-corr").textContent = fmt(snap.best_correctness);
  $("v-size").textContent = snap.best_size === null ? "-" : snap.best_size;
  $("v-exp").textContent = snap.experiment_id === null ? "-" : "#" + snap.experiment_id;

  const sum = snap.summary;
  $("summary").innerHTML = sum
    ? `Held-out test:<br>correctness <b>${fmt(sum.held_out_correctness)}</b>, fitness <b>${fmt(sum.held_out_fitness)}</b>`
    : (st === "failed" ? "<b>The run failed.</b> See the log." : "");

  $("s-state").textContent = STATUS_TEXT[st] || st;
  $("s-gen").textContent = "Generation: " + (snap.generation === null ? "-" : snap.generation.toLocaleString());
  $("s-pop").textContent = "Population: " + (snap.population_size === null ? "-" : snap.population_size);
  $("s-best").textContent = "Best Fitness: " + fmt(snap.best_fitness);
  $("s-time").textContent = "Time Elapsed: " + clock(snap.elapsed);

  const logEl = $("log");
  if (snap.log.length < shownLog) { logEl.textContent = ""; shownLog = 0; }
  if (snap.log.length > shownLog) {
    const atBottom = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 24;
    const frag = document.createDocumentFragment();
    for (let i = shownLog; i < snap.log.length; i++) {
      const row = document.createElement("div");
      row.textContent = snap.log[i];
      if (snap.log[i].includes("ERROR")) row.className = "err";
      frag.appendChild(row);
    }
    logEl.appendChild(frag);
    shownLog = snap.log.length;
    if (atBottom) logEl.scrollTop = logEl.scrollHeight;
  }

  const size = $("chart").clientWidth + "x" + $("chart").clientHeight + ":" +
    ((snap && snap.max_generations) || Number($("f-gens").value) || 200);
  if (snap.history.length !== drawnPoints || size !== drawnSize) drawChart();
}

/* ------------------------------------------------------------------ start up */
let connectionLost = false;

async function poll() {
  try {
    snap = await api("/api/state");
    if (connectionLost) { connectionLost = false; }
    render();
  } catch (e) {
    connectionLost = true;
    $("s-state").textContent = "Cannot reach the engine server. Is app.py still running?";
  }
}

function buildFixed() {
  const f = info.fixed;
  const rows = [
    ["Array size (N):", `${f.array_size} (fixed)`],
    ["Registers:", `${f.registers} (R0-R3)`],
    ["Max operations:", f.max_operations],
    ["Max tree depth:", f.max_depth],
    ["Max program size:", `${f.max_size} nodes`],
    ["Loop iterations:", `${f.loop_min} - ${f.loop_max}`],
    ["Index arithmetic:", "i, j, i\u00b11, j\u00b11, constants"],
    ["Selection:", `Tournament (${f.tournament_size})`],
    ["Elitism:", `Best ${f.elitism} kept`],
  ];
  $("fixed").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

async function init() {
  buildMenus();
  try {
    info = await api("/api/info");
    writeForm(info.defaults);
    buildFixed();
  } catch (e) {
    msgbox("Darwin's Engine", "Cannot reach the engine server.\nStart it with:  python app.py", "warn");
  }
  await poll();
  setInterval(poll, 400);
  window.addEventListener("resize", () => { if (snap) drawChart(); });
  drawChart();
}
init();
