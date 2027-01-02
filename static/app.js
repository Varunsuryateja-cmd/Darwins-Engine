"use strict";
/* Darwin's Engine page. No libraries. Talks to app.py through /api/... */

const $ = (id) => document.getElementById(id);
const IDLE = ["idle", "finished", "stopped", "failed"];

let info = null;        // fixed facts from the server
let snap = null;        // latest state from the server
let best = null;        // the Best Individual tab's data (tree, pseudo code, test cases)
let bestKey = "";       // which version of it is on screen
let shownLog = 0;       // how many log lines are already on screen
let drawnChart = "";    // charts are redrawn only when something changed
let drawnHist = "";
let activeTab = "evo";
let live = null;        // the running (or last) experiment, straight from /api/state
let viewing = null;     // a saved experiment opened from the tree: {id, snap, best}
let exps = [];          // the saved experiments listed in the tree
let prevState = "", prevExp = null;
let prevAblKey = "";
let checking = false;   // Verify or Audit is running
let abl = null;         // the ablation runner, straight from /api/ablation/state
let ablList = [], ablShown = null, ablFollow = true, ablKey = "", ablBusy = false, ablData = null, ablBuilt = false;
let popBusy = false, popKey = "", popGen = null, popFollow = true, popSel = null;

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
    if (kind === "start" || kind === "step") { await api("/api/" + kind, "POST", readForm()); leaveView(false); }
    else await api("/api/" + kind, "POST");
  } catch (e) {
    msgbox("Darwin's Engine", e.message, "warn");
  }
  await poll();
}

function ablRunning() { return !!abl && ["running", "stopping"].includes(abl.state); }

function can(kind, state) {
  const idle = IDLE.includes(state);
  if (ablRunning() && ["start", "step", "verify"].includes(kind)) return false;
  if (kind === "start") return idle || state === "paused" || state === "pausing";
  if (kind === "pause") return state === "running";
  if (kind === "stop") return !idle && state !== "stopping";
  if (kind === "step") return idle || state === "paused";
  if (kind === "verify" || kind === "audit") {
    const t = target();
    if (checking || !t || !t.finished) return false;
    return kind === "audit" || idle;           // Verify reruns the engine, so wait for a quiet moment
  }
  return false;
}

// The experiment that Verify and Audit work on: the opened saved one, or the latest live one.
function target() {
  if (viewing) return { id: viewing.id, finished: ["completed", "stopped"].includes(viewing.snap.status) };
  if (live && live.experiment_id !== null) {
    return { id: live.experiment_id, finished: ["finished", "stopped"].includes(live.state) };
  }
  return null;
}

function doAction(name) {
  if (name === "reset") { if (info) writeForm(info.defaults); return; }
  if (name === "about") { showAbout(); return; }
  if (name === "tab-evo" || name === "tab-best" || name === "tab-pop" || name === "tab-abl") { showTab(name.slice(4)); return; }
  if (name === "verify" || name === "audit") { runCheck(name); return; }
  act(name);
}

$("b-start").onclick = () => act("start");
$("b-pause").onclick = () => act("pause");
$("b-stop").onclick = () => act("stop");
$("b-step").onclick = () => act("step");
$("b-verify").onclick = () => runCheck("verify");
$("b-audit").onclick = () => runCheck("audit");

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  activeTab = name;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $("page-evo").classList.toggle("active", name === "evo");
  $("page-best").classList.toggle("active", name === "best");
  $("page-pop").classList.toggle("active", name === "pop");
  $("page-abl").classList.toggle("active", name === "abl");
  popKey = ""; ablKey = "";
  drawnChart = ""; drawnHist = "";          // the charts have a size again: redraw them
  render();
}
document.querySelectorAll(".tab").forEach((t) => { t.onclick = () => showTab(t.dataset.tab); });

/* ------------------------------------------------------------------ menus */
const MENUS = [
  ["File", [["Reset Parameters", "reset"]]],
  ["Experiment", [["Start", "start"], ["Pause", "pause"], ["Stop", "stop"], ["-"], ["Step", "step"], ["-"], ["Verify", "verify"], ["Audit", "audit"]]],
  ["View", [["Evolution", "tab-evo"], ["Best Individual", "tab-best"], ["Population", "tab-pop"], ["Ablation", "tab-abl"]]],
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
  const state = live ? live.state : "idle";
  MENUS[idx][1].forEach(([label, action]) => {
    if (label === "-") {
      const s = document.createElement("div"); s.className = "menu-sep"; dd.appendChild(s); return;
    }
    const it = document.createElement("div");
    it.className = "menu-item";
    let enabled = true;
    if (["start", "pause", "stop", "step", "verify", "audit"].includes(action)) enabled = can(action, state);
    if (action === "reset") enabled = IDLE.includes(state);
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

/* ------------------------------------------------------------------ charts */
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
const FONT = 'font-family="Tahoma, Verdana, sans-serif" font-size="11"';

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
  let s = `<svg width="${w}" height="${h}" xmlns="http://www.w3.org/2000/svg">`;

  for (let v = 0; v <= 100; v += 20) {
    s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e2e2e2"/>`;
    s += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" ${FONT}>${v}</text>`;
  }
  const step = niceStep(maxGen / 8);
  for (let g = 0; g <= maxGen; g += step) {
    s += `<line x1="${X(g)}" x2="${X(g)}" y1="${m.t}" y2="${m.t + ph}" stroke="#eeeeee"/>`;
    s += `<text x="${X(g)}" y="${m.t + ph + 15}" text-anchor="middle" ${FONT}>${g}</text>`;
  }
  s += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="none" stroke="#808080"/>`;
  s += `<text x="${m.l + pw / 2}" y="${h - 6}" text-anchor="middle" ${FONT}>Generation</text>`;
  s += `<text transform="translate(13 ${m.t + ph / 2}) rotate(-90)" text-anchor="middle" ${FONT}>Fitness (0 - 100)</text>`;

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
  s += `<text x="${lx + 38}" y="${ly + 18}" ${FONT}>Best Fitness</text>`;
  s += `<line x1="${lx + 8}" x2="${lx + 32}" y1="${ly + 30}" y2="${ly + 30}" stroke="#d01010" stroke-width="2"/>`;
  s += `<text x="${lx + 38}" y="${ly + 34}" ${FONT}>Average Fitness</text>`;
  s += "</svg>";
  host.innerHTML = s;
  drawnChart = chartKey();
}

function chartKey() {
  const maxGen = (snap && snap.max_generations) || Number($("f-gens").value) || 200;
  return `${$("chart").clientWidth}x${$("chart").clientHeight}:${maxGen}:${snap ? snap.history.length : 0}`;
}

function drawHist() {
  const host = $("hist");
  const w = host.clientWidth, h = host.clientHeight;
  if (w < 60 || h < 40) return;
  const bins = (snap && snap.hist_bins) || new Array(20).fill(0);
  const m = { l: 30, r: 8, t: 8, b: 22 };
  const pw = w - m.l - m.r, ph = h - m.t - m.b;
  const top = Math.max(...bins);
  const ymax = Math.max(10, Math.ceil(top / 10) * 10);
  const Y = (c) => m.t + (1 - c / ymax) * ph;
  const bw = pw / bins.length;
  let s = `<svg width="${w}" height="${h}" xmlns="http://www.w3.org/2000/svg">`;
  for (const v of [0, ymax / 2, ymax]) {
    s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e2e2e2"/>`;
    s += `<text x="${m.l - 4}" y="${Y(v) + 4}" text-anchor="end" ${FONT}>${Math.round(v)}</text>`;
  }
  bins.forEach((c, i) => {
    if (c > 0) {
      s += `<rect x="${(m.l + i * bw + 1).toFixed(1)}" y="${Y(c).toFixed(1)}" width="${(bw - 2).toFixed(1)}" ` +
           `height="${(m.t + ph - Y(c)).toFixed(1)}" fill="#4a7bd0" stroke="#1a3a8a"/>`;
    }
  });
  for (let v = 0; v <= 100; v += 20) {
    const x = m.l + (v / 100) * pw;
    s += `<text x="${x}" y="${m.t + ph + 14}" text-anchor="middle" ${FONT}>${v}</text>`;
  }
  s += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="none" stroke="#808080"/>`;
  s += "</svg>";
  host.innerHTML = s;
  drawnHist = histKey();
}

function histKey() {
  return `${$("hist").clientWidth}x${$("hist").clientHeight}:${snap && snap.hist_bins ? snap.hist_bins.join(",") : ""}`;
}

/* ------------------------------------------------------------------ Best Individual tab */
const ICON = { program: "P", loop: "L", if: "?", swap: "S", load: "R", store: "W", halt: "H" };

function buildTree(node) {
  const wrap = document.createElement("div");
  wrap.className = "tnode";
  const row = document.createElement("div");
  row.className = "trow";
  const kids = node.children || [];
  const tog = document.createElement("span");
  tog.className = "tog" + (kids.length ? "" : " none");
  tog.textContent = "-";
  const ic = document.createElement("span");
  ic.className = "ic " + node.kind;
  ic.textContent = ICON[node.kind] || "?";
  const label = document.createElement("span");
  label.className = "tlabel";
  label.textContent = node.text;
  row.append(tog, ic, label);
  wrap.appendChild(row);
  if (kids.length) {
    const box = document.createElement("div");
    box.className = "tchildren";
    kids.forEach((k) => box.appendChild(buildTree(k)));
    wrap.appendChild(box);
    tog.onclick = () => {
      const hidden = box.style.display === "none";
      box.style.display = hidden ? "" : "none";
      tog.textContent = hidden ? "-" : "+";
    };
  }
  return wrap;
}

function esc(t) {
  return t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function fmtArr(a) { return "[" + a.join(", ") + "]"; }

function renderBest() {
  if (!best) {
    $("tree").innerHTML = '<div class="empty">No experiment yet. Press Start.</div>';
    $("pseudo").textContent = "";
    $("tree-legend").textContent = "Genome Tree";
    $("cases-body").innerHTML = "";
    $("cases-summary").textContent = "";
    $("cases-which").querySelector('option[value="held"]').disabled = true;
    $("cases-which").value = "train";
    return;
  }
  $("tree-legend").textContent =
    `Genome Tree (Best Individual #${best.algo_id}, found in generation ${best.generation}, ` +
    `${best.size} nodes, depth ${best.depth})`;
  const tree = $("tree");
  tree.innerHTML = "";
  tree.appendChild(buildTree(best.tree));
  $("pseudo").innerHTML = esc(best.pseudo).replace(/\b(for|if|swap|halt)\b/g, '<span class="kw">$1</span>');

  const sel = $("cases-which");
  const heldReady = best.held_cases !== null;
  sel.querySelector('option[value="held"]').disabled = !heldReady;
  if (!heldReady && sel.value === "held") sel.value = "train";
  renderCases();
}

function renderCases() {
  if (!best) return;
  const which = $("cases-which").value;
  const rows = which === "held" ? best.held_cases : best.train_cases;
  if (!rows) return;
  const failuresOnly = $("cases-fail").checked;
  let html = "";
  let passed = 0, faults = 0, corr = 0;
  rows.forEach((r, i) => {
    if (r.passed) passed++;
    faults += r.soft_faults;
    corr += r.correctness;
    if (failuresOnly && r.passed) return;
    const abnormal = r.status !== "HALT" ? ` <span class="bad">${r.status}</span>` : "";
    html += `<tr class="${r.passed ? "" : "fail"}"><td class="c-n">${i + 1}</td>` +
      `<td class="mono">${fmtArr(r.input)}</td><td class="mono">${fmtArr(r.expected)}</td>` +
      `<td class="mono">${fmtArr(r.output)}</td><td class="c-r">${r.ops}</td>` +
      `<td class="c-r">${r.soft_faults}</td>` +
      `<td>${r.passed ? '<span class="ok">&#10003; sorted</span>' : '<span class="bad">&#10007; wrong</span>'}${abnormal}</td></tr>`;
  });
  $("cases-body").innerHTML = html ||
    '<tr><td colspan="7" style="padding:10px;color:#808080">No failures. Every case is sorted.</td></tr>';
  $("cases-summary").textContent =
    `Fully sorted: ${passed} of ${rows.length}     Average correctness: ${(corr / rows.length).toFixed(2)}     Soft faults: ${faults}`;
}
$("cases-which").onchange = renderCases;
$("cases-fail").onchange = renderCases;

async function loadBest() {
  try {
    const r = await api("/api/best");
    best = r.best;
    renderBest();
  } catch (e) { /* the next poll tries again */ }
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
  if (!live) return;
  snap = viewing ? viewing.snap : live;
  const st = live.state;      // the buttons follow the live run; the numbers follow what is shown

  for (const [id, kind] of [["b-start", "start"], ["b-pause", "pause"], ["b-stop", "stop"], ["b-step", "step"]]) {
    $(id).disabled = !can(kind, st);
  }
  $("b-verify").disabled = !can("verify", st);
  $("b-audit").disabled = !can("audit", st);
  $("toolbar-note").textContent = viewing
    ? `Viewing saved experiment #${viewing.id} (read only)` : "Experiment: Sorting (N = 6)";
  $("b-start").querySelector("span").textContent = (st === "paused" || st === "pausing") ? "Resume" : "Start";

  const locked = !IDLE.includes(st);
  FORM_IDS.forEach((id) => { $(id).disabled = locked; });
  $("params").querySelector(".form").classList.toggle("locked", locked);

  $("v-gen").textContent = snap.generation === null ? "-" : snap.generation.toLocaleString();
  $("v-best").textContent = fmt(snap.best_fitness);
  $("v-mean").textContent = fmt(snap.mean_fitness);
  $("v-corr").textContent = fmt(snap.best_correctness);
  $("v-size").textContent = snap.best_size === null ? "-" : snap.best_size;
  $("v-depth").textContent = snap.best_depth === null ? "-" : snap.best_depth;
  $("v-ops").textContent = fmt(snap.best_ops, 1);
  $("v-faults").textContent = snap.best_faults === null
    ? "-" : `${snap.best_faults}  (${(snap.best_faults / snap.best_cases).toFixed(1)} / case)`;
  $("v-exp").textContent = snap.experiment_id === null ? "-" : "#" + snap.experiment_id;

  const sum = snap.summary;
  $("summary").innerHTML = sum
    ? `Held-out test:<br>correctness <b>${fmt(sum.held_out_correctness)}</b>, fitness <b>${fmt(sum.held_out_fitness)}</b>`
    : (snap.state === "failed" || snap.status === "failed" ? "<b>The run failed.</b> See the log." : "");

  $("s-state").textContent = checking ? "Checking the experiment, please wait..."
    : viewing ? `Saved experiment #${viewing.id}: ${viewing.snap.status}` : (STATUS_TEXT[st] || st);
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

  // The Best Individual data changes only when the best program changes (or a run ends).
  if (viewing) {
    const vkey = "v" + viewing.id;
    if (vkey !== bestKey) { bestKey = vkey; best = viewing.best; renderBest(); }
  } else {
    const key = snap.run_serial + ":" + snap.best_version;
    if (key !== bestKey) {
      bestKey = key;
      if (snap.best_version === 0) { best = null; renderBest(); } else { loadBest(); }
    }
  }

  // The tree also changes whenever an ablation makes another run.
  const ak = abl ? `${abl.ablation_id}:${abl.done}:${abl.state}` : "";
  if (ak !== prevAblKey) { prevAblKey = ak; refreshExps(); }

  // The tree on the left changes when a run starts or ends.
  if (st !== prevState || live.experiment_id !== prevExp) {
    prevState = st; prevExp = live.experiment_id;
    refreshExps();
  }

  if (activeTab === "evo") {
    if (chartKey() !== drawnChart) drawChart();
    if (histKey() !== drawnHist) drawHist();
  }
  if (activeTab === "pop") loadPop();
  if (activeTab === "abl") renderAbl();
}


/* ------------------------------------------------------------------ the experiments tree */
async function refreshExps() {
  try { exps = (await api("/api/experiments")).experiments; } catch (e) { return; }
  renderExps();
}

function renderExps() {
  const host = $("exp-list");
  host.innerHTML = "";
  const add = (cls, html, title, onclick) => {
    const r = document.createElement("div");
    r.className = "exp-row " + cls;
    r.innerHTML = html;
    if (title) r.title = title;
    if (onclick) r.onclick = onclick;
    host.appendChild(r);
    return r;
  };
  add("folder" + (viewing ? "" : " sel"), '<span class="dot running"></span>Current run',
      "The experiment you start from the toolbar", () => leaveView(true));
  add("folder", "Saved experiments (" + exps.length + ")", "", null);
  if (!exps.length) {
    const e = document.createElement("div");
    e.className = "exp-empty";
    e.textContent = "Nothing saved yet. Press Start to run your first experiment.";
    host.appendChild(e);
  }
  exps.forEach((x) => {
    const sel = viewing && viewing.id === x.experiment_id;
    const fit = x.best_fitness === null || x.best_fitness === undefined ? "-" : x.best_fitness.toFixed(2);
    add("child" + (sel ? " sel" : ""),
        `<span class="dot ${x.status}"></span>#${x.experiment_id} &nbsp;seed ${x.evolution_seed}<span class="fit">${fit}</span>`,
        `Experiment #${x.experiment_id} (${x.status})\nPopulation ${x.population_size}, ` +
        `${x.generations_completed} of ${x.max_generations} generations\nEvolution seed ${x.evolution_seed}, ` +
        `dataset seed ${x.dataset_seed}\nSTORE ${x.allow_store ? "on" : "off"}, out-of-bounds: ${x.oob_policy}\n` +
        `Created ${x.created_at}`,
        () => openExperiment(x.experiment_id));
  });
}

function resetViewState() {
  shownLog = 0; $("log").textContent = "";
  drawnChart = ""; drawnHist = "";
  popKey = ""; popSel = null; popGen = null; popFollow = true;
}

async function openExperiment(id) {
  if (live && live.experiment_id === id && !IDLE.includes(live.state)) { leaveView(true); return; }
  try {
    const v = await api(`/api/experiments/${id}/view`);
    viewing = { id, snap: v.snap, best: v.best };
    // The saved settings go into the form, so Start can repeat or vary that experiment.
    if (live && IDLE.includes(live.state) && v.snap.config) writeForm(v.snap.config);
    resetViewState();
    renderExps();
    render();
  } catch (e) {
    msgbox("Darwin's Engine", e.message, "warn");
  }
}

function leaveView(redraw) {
  if (!viewing) return;
  viewing = null;
  resetViewState();
  if (redraw) { renderExps(); render(); }
}

/* ------------------------------------------------------------------ Population tab */
function popTarget() { return viewing ? viewing.id : (live ? live.experiment_id : null); }

function onPopSlider() {
  const sl = $("pop-gen");
  popGen = Number(sl.value);
  popFollow = popGen >= Number(sl.max);
  loadPop();
}

function clearPop() {
  $("pop-body").innerHTML = "";
  $("pop-gen").disabled = true;
  $("pop-gen-label").textContent = "-";
  $("pop-summary").textContent = "No experiment yet.";
  $("pop-legend").textContent = "Population";
}

async function loadPop() {
  const id = popTarget();
  const max = snap && snap.generation !== null ? snap.generation : null;
  if (id === null || max === null) { if (popKey !== "none") { popKey = "none"; clearPop(); } return; }
  const sl = $("pop-gen");
  sl.disabled = false;
  sl.max = max;
  if (popGen === null || popFollow) popGen = max;
  popGen = Math.min(popGen, max);
  sl.value = popGen;
  $("pop-gen-label").textContent = `${popGen} of ${max}`;
  const key = `${id}:${popGen}:${max}`;
  if (key === popKey || popBusy) return;
  popBusy = true;
  try {
    const r = await api(`/api/experiments/${id}/population?generation=${popGen}`);
    popKey = key;
    drawPop(r.rows, id);
  } catch (e) { /* the next poll tries again */ }
  popBusy = false;
}

function drawPop(rows, id) {
  $("pop-legend").textContent = `Population (Experiment #${id}, generation ${popGen})`;
  $("pop-summary").textContent = `${rows.length} programs, best first`;
  $("pop-body").innerHTML = rows.map((r) =>
    `<tr data-id="${r.algo_id}" class="${r.algo_id === popSel ? "sel" : ""}">` +
    `<td class="c-n">${r.rank}</td><td class="c-r">${r.algo_id}</td>` +
    `<td class="c-r">${r.fitness.toFixed(2)}</td><td class="c-r">${r.correctness.toFixed(2)}</td>` +
    `<td class="c-r">${r.avg_ops.toFixed(1)}</td><td class="c-r">${r.size}</td>` +
    `<td class="c-r">${r.soft_faults}</td><td>${r.origin}</td>` +
    `<td>${r.parent_a === null ? "-" : "#" + r.parent_a}${r.parent_b === null ? "" : " + #" + r.parent_b}</td></tr>`
  ).join("");
}

async function onPopClick(ev) {
  const tr = ev.target.closest("tr");
  const id = popTarget();
  if (!tr || id === null) return;
  popSel = Number(tr.dataset.id);
  document.querySelectorAll("#pop-body tr").forEach((r) => r.classList.toggle("sel", r === tr));
  const want = popSel;
  try {
    const d = await api(`/api/experiments/${id}/individual/${want}`);
    if (popSel !== want) return;                // the user already clicked another row
    const parents = d.parent_a === null ? "none (random start)"
      : "#" + d.parent_a + (d.parent_b === null ? "" : " and #" + d.parent_b);
    $("pop-detail-legend").textContent = `Selected Individual #${d.algo_id}`;
    $("pop-info").innerHTML =
      `Fitness <b>${d.fitness === null ? "-" : d.fitness.toFixed(2)}</b>, ${d.size} nodes, depth ${d.depth}.<br>` +
      `Born in generation ${d.birth_generation} by ${d.origin}. Parents: ${parents}.`;
    $("pop-pseudo").innerHTML = esc(d.pseudo).replace(/\b(for|if|swap|halt)\b/g, '<span class="kw">$1</span>');
  } catch (e) {
    $("pop-info").textContent = e.message;
  }
}

/* ------------------------------------------------------------------ Verify and Audit */
async function runCheck(kind) {
  const t = target();
  if (!t || !t.finished || checking) return;
  checking = true;
  render();
  try {
    const r = await api(`/api/experiments/${t.id}/${kind}`, "POST");
    if (kind === "verify") {
      if (r.matches) {
        msgbox(`Verify Experiment #${t.id}`,
          "Verified.\n\nThe experiment was run again from its saved settings.\n" +
          "Both runs gave the same trajectory hash:\n" + r.stored_hash);
      } else {
        msgbox(`Verify Experiment #${t.id}`,
          "The rerun gave a DIFFERENT result.\n\nSaved:  " + r.stored_hash + "\nRerun:  " + r.rerun_hash +
          `\n\nThis experiment was saved with Python ${r.python}. A different Python version can`
          + "\nproduce different random numbers.", "warn");
      }
    } else if (!r.problems.length) {
      msgbox(`Audit Experiment #${t.id}`,
        "Audit clean.\n\nThe saved datasets match their hash, every lineage link points to a real\n" +
        "genome, and the best genome gives the same numbers when run again.");
    } else {
      msgbox(`Audit Experiment #${t.id}`,
        "The audit found " + r.problems.length + " problem(s):\n\n- " + r.problems.join("\n- "), "warn");
    }
  } catch (e) {
    msgbox("Darwin's Engine", e.message, "warn");
  }
  checking = false;
  render();
}


/* ------------------------------------------------------------------ Ablation tab */
function buildAblVariants() {
  if (ablBuilt || !abl) return;
  ablBuilt = true;
  $("abl-variants").innerHTML = '<div>Variants to compare:</div>' + abl.variants.map((v) =>
    `<label class="check"><input type="checkbox" id="av-${v.key}" checked> ${v.label}</label>`).join("");
}

async function startAblation() {
  const variants = (abl ? abl.variants : []).map((v) => v.key).filter((k) => $("av-" + k).checked);
  try {
    await api("/api/ablation/start", "POST", {
      seeds: parseInt($("a-seeds").value, 10), first_seed: parseInt($("a-first").value, 10),
      population_size: parseInt($("a-pop").value, 10), max_generations: parseInt($("a-gens").value, 10),
      dataset_seed: parseInt($("a-dseed").value, 10), variants,
    });
    ablFollow = true; ablKey = "";
  } catch (e) {
    msgbox("Darwin's Engine", variants.length ? e.message : "Pick at least one variant.", "warn");
  }
  await poll();
}

async function refreshAblList() {
  try { ablList = (await api("/api/ablations")).ablations; } catch (e) { return; }
  const pick = $("abl-pick");
  pick.innerHTML = ablList.length ? "" : '<option value="">(no ablations yet)</option>';
  ablList.forEach((a) => {
    const o = document.createElement("option");
    o.value = a.ablation_id;
    o.textContent = `#${a.ablation_id}  ${a.seeds} seeds x ${a.variants.length} variants, pop ${a.population_size}, ` +
                    `${a.max_generations} gens (${a.status})`;
    pick.appendChild(o);
  });
  if (ablShown !== null) pick.value = ablShown;
}

async function loadAbl(id) {
  if (id === null || Number.isNaN(id) || ablBusy) return;
  ablBusy = true;
  try {
    ablData = await api(`/api/ablations/${id}`);
    ablShown = id;
    drawAbl();
  } catch (e) { /* the next poll tries again */ }
  ablBusy = false;
}

function drawAbl() {
  const d = ablData;
  if (!d) return;
  const m = d.ablation;
  $("abl-legend").textContent = `Results (Ablation #${m.ablation_id})`;
  $("abl-info").textContent =
    `Population ${m.population_size}, ${m.max_generations} generations, dataset seed ${m.dataset_seed}, ` +
    `seeds ${m.seeds[0]} to ${m.seeds[m.seeds.length - 1]}`;
  $("abl-sum-body").innerHTML = d.summary.map((x) =>
    `<tr><td>${x.label}</td><td class="c-r">${x.runs}</td>` +
    `<td class="c-r">${x.solved_train} of ${x.runs}</td><td class="c-r">${x.solved_held} of ${x.runs}</td>` +
    `<td class="c-r">${fmt(x.mean_fitness)}</td><td class="c-r">${fmt(x.mean_held_correctness)}</td>` +
    `<td class="c-r">${fmt(x.mean_size, 1)}</td></tr>`).join("");
  $("abl-runs-body").innerHTML = d.runs.map((r) =>
    `<tr data-id="${r.experiment_id}"><td>${r.variant}</td><td class="c-r">${r.seed}</td>` +
    `<td class="c-r">#${r.experiment_id}</td><td class="c-r">${fmt(r.best_fitness)}</td>` +
    `<td class="c-r">${fmt(r.train_correctness)}</td><td class="c-r">${fmt(r.held_correctness)}</td>` +
    `<td class="c-r">${r.size === null ? "-" : r.size}</td><td>${r.status}</td></tr>`).join("");
}

function onAblRun(ev) {
  const tr = ev.target.closest("tr");
  if (!tr) return;
  showTab("evo");
  openExperiment(Number(tr.dataset.id));
}

async function copyAbl() {
  const d = ablData;
  if (!d) return;
  const m = d.ablation, f = (x, n = 2) => (x === null || x === undefined ? "-" : Number(x).toFixed(n));
  const lines = [
    `Ablation #${m.ablation_id}: population ${m.population_size}, ${m.max_generations} generations, ` +
    `dataset seed ${m.dataset_seed}, evolution seeds ${m.seeds.join(", ")}`,
    "Variant | Runs | Sorted all training | Sorted all held-out | Mean best fitness | Mean held-out correctness | Mean size",
    ...d.summary.map((x) => `${x.label} | ${x.runs} | ${x.solved_train} | ${x.solved_held} | ` +
      `${f(x.mean_fitness)} | ${f(x.mean_held_correctness)} | ${f(x.mean_size, 1)}`),
  ].join("\n");
  try {
    await navigator.clipboard.writeText(lines);
    msgbox("Darwin's Engine", "The results were copied to the clipboard.");
  } catch (e) {
    msgbox("Results", lines);
  }
}

function renderAbl() {
  if (!abl) return;
  buildAblVariants();
  const running = ablRunning();
  const idleLive = live && IDLE.includes(live.state);
  $("a-start").disabled = running || !idleLive || checking;
  $("a-stop").disabled = abl.state !== "running";
  ["a-seeds", "a-first", "a-pop", "a-gens", "a-dseed"].forEach((id) => { $(id).disabled = running; });
  abl.variants.forEach((v) => { $("av-" + v.key).disabled = running; });

  const c = abl.current;
  let text = "Ready.", frac = 0;
  if (abl.total) frac = (abl.done + (c && c.max_generations ? c.generation / c.max_generations : 0)) / abl.total;
  if (abl.state === "running" || abl.state === "stopping") {
    const label = c ? (abl.variants.find((v) => v.key === c.variant) || { label: c.variant }).label : "";
    text = (abl.state === "stopping" ? "Stopping after this generation...\n" : "") +
      `Run ${Math.min(abl.total, abl.done + 1)} of ${abl.total}` +
      (c ? `: ${label}, seed ${c.seed}, generation ${c.generation} of ${c.max_generations}` : "") +
      `\nTime: ${clock(abl.elapsed)}`;
  } else if (abl.state === "finished") { text = `Finished: ${abl.done} runs in ${clock(abl.elapsed)}.`; frac = 1; }
  else if (abl.state === "stopped") { text = `Stopped after ${abl.done} finished runs.`; }
  else if (abl.state === "failed") { text = "The ablation failed:\n" + (abl.error || ""); }
  $("abl-progress").textContent = text;
  $("abl-fill").style.width = Math.round(Math.min(1, frac) * 100) + "%";
  if (!ablBuilt) return;

  // Keep the list and the results current. The run that is being made follows along.
  const key = `${abl.ablation_id}:${abl.done}:${abl.state}`;
  if (key !== ablKey) {
    ablKey = key;
    refreshAblList().then(() => {
      if (ablFollow && abl.ablation_id !== null) loadAbl(abl.ablation_id);
      else if (ablShown === null && ablList.length) { ablFollow = false; loadAbl(ablList[0].ablation_id); }
      else if (ablShown !== null) loadAbl(ablShown);
    });
  }
}

/* ------------------------------------------------------------------ start up */
async function poll() {
  try {
    live = await api("/api/state");
    try { abl = await api("/api/ablation/state"); } catch (e) { /* keep the last one */ }
    render();
  } catch (e) {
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
  $("pop-gen").oninput = onPopSlider;
  $("a-start").onclick = startAblation;
  $("a-stop").onclick = () => api("/api/ablation/stop", "POST").then(poll);
  $("abl-pick").onchange = () => { ablFollow = false; loadAbl(Number($("abl-pick").value)); };
  $("abl-copy").onclick = copyAbl;
  $("abl-runs-body").onclick = onAblRun;
  $("pop-body").onclick = onPopClick;
  await poll();
  setInterval(poll, 400);
  window.addEventListener("resize", () => { drawnChart = ""; drawnHist = ""; if (snap) render(); });
  drawChart();
  drawHist();
}
init();
