"use strict";
// Strata Supervisor web UI. Plain JS, no build step. Text from the server always goes in through textContent;
// innerHTML is only used for the constant icons below.

const $ = (id) => document.getElementById(id);
const GIB = 1024 ** 3;
// RAM estimate, all in GiB. The rules come from Strata's docs (AMD_HIP_PERFORMANCE.md: the resident RAM mode keeps the
// complement of the static GPU cache plus the prompt path's lendable slots in RAM) and the desktop app's native-fit.ts
// (KV cache per session). The sizes are what the engine logged for coder IQ1_M on the RX 7900 XTX (engine 0.1.55,
// 2026-11-07); other cards and engines can differ, so the model page also shows the measured values after a load.
const EST = {
  denseGib: 2.4,          // dense weights and buffers on the cards (measured 2.3 GiB)
  mtpGib: 1.03,           // draft layer 839 MiB + draft head 218 MiB
  reserveMib: 700,        // the engine's default VRAM reserve
  afterCacheGib: 0.25,    // "256 MiB for what is allocated after the cache"
  sessions: 3,            // slot sessions when parallel is 0 (the engine chose 3)
  lendShare: 0.22,        // part of the GPU cache that stays in RAM as well (3.39 of 15.44 GiB)
  conversationGib: 8,     // conversation cache the engine sizes itself, "sized from the free RAM", at most 8 GiB
  baseGib: 1.5,           // the engine's own process memory (anon)
};
// Bytes per token and layer of the KV cache by format, 13 attention layers, 5.4 % overhead, 121 MiB per session
// (app/host/src/lib/native-fit.ts, cacheGb; apps/ up to Strata 0.2.13).
const KV_BYTES = { fp16: 2112, int8: 1056, q4_0: 576, k8v4: 816 };
// Families with an engine path of their own (Qwen3.6-35B-A3B, Strata 0.2.16 and later): the recurrent state of one
// more session (setup.py, OWN_PATH_FAMILIES "state_gb" 0.07 GB). Their cache size per token comes from the catalog.
const OWN_PATH_STATE_GIB = 0.07e9 / GIB;
const isOwnPath = (row) => Boolean(row && row.own_path);
// Families with an engine program and model files of their own (Strata 0.2.18 and later): "hy4" (Tencent Hy4-Flash)
// and "inkling" (Inkling-2-Mini). No RAM modes, VRAM reserve or draft layer. Hy4-Flash's drafter is built into the
// .strata model file; Inkling-2-Mini's is DFlash 2 (Strata 0.2.23), a file Strata downloads beside every build
// (dflash2.safetensors); without it the model starts without a drafter (inkling_kind.drafter_args).
// Hy4-Flash drafts by default; Inkling-2-Mini measures at the first start of a setup whether DFlash 2 is faster on this
// card and keeps it only then (inkling_kind.wants_drafter, "auto"), and leaves it off on a CUDA layer split (#6741).
// Hy4-Flash answers one request at a time, Inkling-2-Mini up to 64. Several cards (setup.py, install_hy4_flash and
// install_inkling2, v0.2.20): Hy4-Flash up to 4 on every backend, Inkling-2-Mini up to 4 on CUDA and 2 elsewhere.
// Strata keeps the first ones of helpers + main (main last), so more cards than that would cut the main card.
// Ling-3.2-Air ("ling32", Strata 0.2.25) and Qwen4-35B-A3B ("qwen4", 0.2.26) are such families too: one card (their
// planners look at the biggest card only, ling32_fit / qwen4_fit), their drafter an MTP sidecar file (`--mtp`, Strata's
// default auto: the engine decides at the start), Ling one request at a time.
const nativeKind = (row) => (row && row.native) || null;
const MTP_SIDECAR = new Set(["ling32", "qwen4"]);
// KV formats (model_config.OWN_KV_FORMATS). Flash-Next: its four. Inkling-2-Mini and Qwen3.6 (Strata 0.2.21): their own,
// "" = Strata's default (no --kv). Inkling: fp16 and fp8, on CUDA also k8v8 and k8v4 (elsewhere Strata turns those into
// fp8); its default since Strata 0.2.24 is fp8 on NVIDIA, fp16 elsewhere. Qwen3.6 and Ornith (own path): fp32 by default; `strata launch --kv` takes fp16 and fp8 of its widths. Hy4-Flash: none (null).
const FLASH_KV = [["int8", "int8 (default)"], ["k8v4", "k8v4 (23 % less than int8)"], ["q4_0", "q4_0 (about half of int8)"], ["fp16", "fp16 (twice int8)"]];
function kvChoices(row, backend) {
  const kind = nativeKind(row);
  if (kind === "hy4" || kind === "ling32") return null;
  // Qwen4 (qwen4_family.KV_CHOICES, KV_BACKENDS): int8 by default, fp8 on CUDA only.
  if (kind === "qwen4") return [["", "Strata's default (int8)"], ["int8", "int8"], ["fp16", "fp16 (twice int8)"], ["k8v4", "k8v4 (less than int8)"],
    ["q4_0", "q4_0 (about half of int8)"], ...(backend === "cuda" ? [["fp8", "fp8"]] : [])];
  if (kind === "inkling") return [["", "Strata's default (fp8 on NVIDIA, else fp16)"], ["fp16", "fp16"], ["fp8", "fp8 (half of fp16)"],
    ...(backend === "cuda" ? [["k8v8", "k8v8"], ["k8v4", "k8v4"]] : [])];
  if (isOwnPath(row)) return [["", "fp32 (Strata's default)"], ["fp16", "fp16 (half of fp32)"], ["fp8", "fp8 (a quarter of fp32)"]];
  return FLASH_KV;
}
// Qwen3.6's context cache per token (own_path_fit.BYTES_PER_TOKEN): fp32 K and V of 11 layers (45,056 B) plus one fp16
// copy for the prompt attention (2,048 B). --kv narrows the first part.
const Q36_KV_SHARE = { fp16: 0.5, fp8: 0.25 };
const Q36_PROMPT_COPY_BYTES = 2048;
// Qwen4-35B-A3B: up to 64 (qwen4_family.PARALLEL_MAX); the catalog row's parallel_max says what the installed engine
// takes for that build (Strata 0.2.28: the .strata builds with engine 0.1.75 and newer, else 1).
const NATIVE_PARALLEL = { hy4: 1, inkling: 64, ling32: 1, qwen4: 64 };
const NATIVE_DRAFTER_DEFAULT = { hy4: "on (built into the model file)", inkling: "Strata's choice (measured at the first start)",
  ling32: "Strata's choice (auto)", qwen4: "Strata's choice (auto)" };
const nativeCardLimit = (kind, backend) => (kind === "hy4" ? 4 : kind === "inkling" ? (backend === "cuda" ? 4 : 2) : MTP_SIDECAR.has(kind) ? 1 : Infinity);
const GB_PER_GIB = GIB / 1e9;
let idleVramUsed = {};  // VRAM other programs used on each card while no model was loaded (card index -> MiB)
// Where Strata keeps the models it downloads itself (docs/USER-GUIDE.md, section 4).
const STRATA_MODELS_DIR = "/data/Strata-data/models";

// Sizes the UI computes are in MiB and GiB (1024). Sizes Strata itself prints (download sizes, plan texts) are shown as Strata gives them.
const ICONS = {
  dashboard: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="8" height="10" rx="1.5"/><rect x="13" y="3" width="8" height="6" rx="1.5"/><rect x="3" y="15" width="8" height="6" rx="1.5"/><rect x="13" y="11" width="8" height="10" rx="1.5"/></svg>',
  models: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3 4 7.5v9L12 21l8-4.5v-9z"/><path d="M4 7.5 12 12l8-4.5M12 12v9"/></svg>',
  logs: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M6 3h9l4 4v14H6z"/><path d="M9 11h7M9 15h7M9 7h3"/></svg>',
  chip: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>',
  theme: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/></svg>',
  sidebar: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>',
  play: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M7 4.5v15l12-7.5z"/></svg>',
  stop: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg>',
  open: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 5v14M5 12h14"/></svg>',
  edit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="m13 7 4 4"/></svg>',
  // a round arrow that turns, green, while Strata's setup downloads a newer file (style.css, .spin)
  busy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v5h-5"/></svg>',
  download: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 4v11M7 10l5 5 5-5M5 20h14"/></svg>',
  trash: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
  chat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 5h16v11H9l-5 4z"/></svg>',
  image: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="m21 16-5-5-8 8"/></svg>',
  disk: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 14h18"/><circle cx="17" cy="16.5" r="0.8" fill="currentColor"/></svg>',
  caret: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m9 6 6 6-6 6"/></svg>',
};

const RAM_MODES = [
  { id: "normal", title: "Normal", slow: false,
    text: "All experts stay in RAM, including those on the cards. Uses the most RAM. No reads from the SSD." },
  { id: "resident-experts", title: "Only what no card holds", slow: false,
    text: "Experts kept on a graphics card are left out of RAM. Uses much less RAM. No reads from the SSD." },
  { id: "budget", title: "RAM budget", slow: true,
    text: "Keeps up to N GiB of experts in RAM and reads the rest from the SSD when needed." },
  { id: "mmap-experts", title: "From the model files", slow: true,
    text: "Reads experts straight from the model files. The system frees this RAM when other programs need it. Uses the least fixed RAM." },
];

const DEFAULTS = { model: "", family: "", model_path: "", context: "32k", kv: "int8", vision: "off", mtp: "", parallel: 0,
  gpu_roles: "", ram_mode: "normal", ram_budget_gib: 0, vram_reserve_mib: null, vram_reserve_later_mib: null, extra_set: [], notes: "",
  thinking: "", tier: "", ling_vram_budget_gib: 0, ling_ram_budget_gib: 0, turbo_ssd: "", expert_skip: "", cpu_coexec: 0,
  effort: "", drafting: "", ple: "", loop: "" };
const DFLASH2_HINT = "DFlash2 drafts with a separate small model: faster for code, JSON and tool calls, chat can be a little slower; NVIDIA RTX 20 and newer only";
// Options of one family only (model_config.FAMILY_OPTIONS, `strata launch` flags of Strata 0.2.27). "" or 0 = Strata's choice.
// "basic" ones sit in section 2, the others in the collapsed Advanced card (CLAUDE.md: the rule for every family).
const FAMILY_OPTIONS = {
  ling32: [
    { name: "thinking", label: "Thinking", basic: true, choices: [["", "Strata's choice (off)"], ["on", "on"], ["off", "off"]],
      hint: "on: it thinks before it answers (shown as reasoning). A request can still ask the other way." },
    { name: "tier", label: "Memory tier", choices: [["", "Strata's choice (auto)"], ["A", "A: all in VRAM"], ["B", "B: VRAM + RAM"], ["C", "C: VRAM + RAM + SSD (slow)"]],
      hint: "where the experts live; auto lets Strata choose from VRAM, RAM and disk" },
    { name: "ling_vram_budget_gib", label: "VRAM budget", number: [0, 4096], unit: "GiB", hint: "the most of the card the engine may use · 0 = what is free" },
    { name: "ling_ram_budget_gib", label: "RAM budget", number: [0, 4096], unit: "GiB", hint: "the most RAM the engine may hold · 0 = the available RAM less 6 GiB" },
    { name: "turbo_ssd", label: "Turbo SSD", choices: [["", "off"], ["on", "on (faster, may change answers)"]],
      hint: "tier C only: skips a cold expert from the SSD once enough of the routing weight is covered" },
    { name: "expert_skip", label: "Expert skip", choices: [["", "Strata's choice (as installed)"], ["off", "off"], ["medium", "medium (faster, slightly less exact)"]],
      hint: "leaves out experts that carry little of a token's weight; about 1 word in 60 differs" },
    { name: "cpu_coexec", label: "CPU threads for experts", number: [0, 64], unit: "threads", hint: "CPU threads work on the experts not on the card · 0 = off; answers stay the same" },
  ],
  qwen4: [
    { name: "effort", label: "Thinking effort", basic: true, choices: [["", "Strata's choice (high)"], ["off", "off"], ["low", "low"], ["high", "high"], ["xhigh", "xhigh"]],
      hint: "how hard it thinks before it answers; off answers at once. A request can still ask for another level." },
    // Strata 0.2.29: DFlash2 instead of the MTP file, NVIDIA RTX 20 and newer only (probe field dflash2; syncOwnPath).
    { name: "drafting", label: "Drafter", basic: true, choices: [["", "Strata's choice (MTP file)"], ["dflash2", "DFlash2 (fetches 0.8 GB once)"]],
      hint: DFLASH2_HINT },
    { name: "ple", label: "PLE table", choices: [["", "Strata's choice"], ["q4", "q4 (11.5 GB)"], ["q8", "q8 (21.8 GB, more exact)"]],
      hint: "the n-gram table the model reads beside its weights; Strata takes q8 when the RAM holds it" },
    { name: "loop", label: "Loop (2 steps)", choices: [["", "Strata's choice (off)"], ["on", "on (slower, fetches 0.15 GB)"], ["off", "off"]],
      hint: "the model goes over its reasoning a second time; Strata's own builds only" },
  ],
};

const NAME_PATTERN = /^[a-z][a-z0-9_]*(-[a-z0-9_]+)*$/;

let status = null;   // /api/status
let models = null;   // /api/models
let view = null;     // the current page: { update(), poll() } (both optional)
let activeLaunch = [];  // launch output of the active model, for the progress line

// ---- helpers

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function icon(name) {
  const span = el("span", { "data-icon": name });
  span.innerHTML = ICONS[name]; // constant markup, never server data
  return span;
}

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let response;
  try {
    response = await fetch(path, opts);
  } catch (e) {
    // No answer at all (container stopped, network gone), as opposed to a refusal or a bug in this page: tick()
    // marks the tab offline only for this.
    const err = new Error("Strata Supervisor error: the web UI is not reachable.");
    err.offline = true;
    throw err;
  }
  let data = {};
  try { data = await response.json(); } catch (e) { /* empty body */ }
  // The server tags its refusals itself (core/messages.py); a reply without a text is the supervisor's too.
  if (!response.ok) throw new Error(data.error || `Strata Supervisor error: HTTP ${response.status}`);
  return data;
}

const fmtGiB = (bytes) => (bytes / GIB).toFixed(1) + " GiB";
const go = (hash) => { location.hash = hash; };

function setPre(pre, lines, emptyText) {
  const text = lines.length ? lines.join("\n") : emptyText;
  // Same text: leave the node alone, so a selection in the log survives the 2 s poll.
  if (pre.textContent === text) return;
  const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  pre.textContent = text;
  if (atBottom) pre.scrollTop = pre.scrollHeight;
}

// ---- shared building blocks (DESIGN.md, section 5: shared classes, no per-page styles)

const badge = (text, kind = "") => el("span", { class: "badge " + kind }, text);

/** Card header: optional number in a blue circle, bold title, extra nodes, grey hint on the right. */
function cardHead({ num, title, hint, big, extra = [] }) {
  return el("div", { class: "card-head" },
    num ? el("span", { class: "num" }, num) : null,
    title !== undefined ? el("h2", { class: big ? "big" : "" }, title) : null,
    ...extra,
    hint ? el("span", { class: "hint" }, hint) : null);
}

function card(head, ...body) {
  const parts = body.filter((x) => x !== null && x !== undefined && x !== false);
  return el("section", { class: "card" }, cardHead(head), parts.length ? el("div", { class: "card-body" }, ...parts) : null);
}

/** A row of chips with one chosen. Options are [id, label, small text]. */
function chips(options, current, onpick) {
  return el("div", { class: "seg" }, ...options.map(([id, label, small]) =>
    el("a", { class: "chip" + (id === current ? " on" : ""), role: "button", onclick: () => onpick(id) },
      label, small ? el("small", {}, small) : null)));
}

/** A labelled form field: short bold label, the input, a small grey explanation below. */
function field(label, input, explain) {
  return el("label", { class: "f" }, el("b", {}, label), input, explain ? el("i", {}, explain) : null);
}

function facts(rows) {
  return el("dl", { class: "facts" }, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v instanceof Node ? v : String(v))]));
}

function meter(pct) {
  return el("div", { class: "meter" }, el("div", { style: `width:${Math.max(0, Math.min(100, pct)).toFixed(1)}%` }));
}

// ---- model state

function modelState(name) {
  if (!status) return "stopped";
  const m = status.model;
  if (m.active !== name) return "stopped"; // only the active model is asked live (IMPLEMENTATION.md, 5.5)
  if (m.busy) return "unloading";
  if (m.launch_running) return "loading";
  return m.state || "unknown";
}

const stateText = (st) => {
  if (st === "stopped") return "idle";
  return st === "loading" && downloading() ? "loading (downloading)" : st;
};
const stateBadge = (st) => badge(stateText(st), st);

function canLoad() {
  if (!status) return false;
  const m = status.model;
  return status.checks.can_load && !m.busy && !m.launch_running && (!m.active || m.state === "stopped");
}

function titleOf(cfg, name) {
  if (!cfg) return name;
  const row = catalogRow(cfg);
  if (row && !cfg.model_path) return `${groupOf(row).title} · ${versionLabel(row)}`;
  return [cfg.family, cfg.model].filter(Boolean).join(" ") || cfg.model_path || name;
}

// The last progress line of the running launch. Strata says "Downloading the model files" for a new
// download and "Getting the model files" when it resumes one.
const PROGRESS = /(Downloading the model files|Getting the model files|Checking that the model files are complete[^:]*|Downloading the draft layer[^:]*):\s*([\d.]+) of ([\d.]+) GB/;
function progressOf(lines) {
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    const m = PROGRESS.exec(line);
    if (m) return { text: line, pct: Math.min(100, (100 * Number(m[2])) / Number(m[3])) };
    if (line && !line.startsWith("[")) return { text: line, pct: null };
  }
  return null;
}

// Second sign of a download: the model's folder grows between two polls (status.model.download). A model that is
// already on disk and only loads into memory does not count.
let lastDownloadBytes = null, folderGrowing = false;
function trackDownload() {
  const d = status && status.model.download;
  const bytes = d ? d.bytes : null;
  folderGrowing = bytes !== null && lastDownloadBytes !== null && bytes > lastDownloadBytes;
  lastDownloadBytes = bytes;
}

// Whether the active launch downloads right now: Strata's own progress line says so, or the folder grows.
function downloading() {
  const p = progressOf(activeLaunch);
  return folderGrowing || Boolean(p && /^(Downloading|Getting) the model files/.test(p.text));
}

async function load(name) {
  try { await api(`/api/models/${name}/load`, {}); await tick(); }
  catch (e) { alert(e.message); }
}

async function unloadActive() {
  const m = status.model;
  if (!m.active) return;
  if (!confirm(m.launch_running ? `Cancel loading ${m.active}?` : `Unload ${m.active}?`)) return;
  try { await api("/api/unload", {}); await tick(); } catch (e) { alert(e.message); }
}

function loadButton(name, withText) {
  const state = modelState(name);
  if (status && status.model.active === name && state !== "stopped") {
    const label = state === "unloading" ? "Unloading…" : state === "loading" ? "Cancel" : "Unload";
    // icon buttons in the colours of the Models page: green play like its update arrow, red stop like its trash (user, 2026-12-05)
    return el("button", { class: withText ? "danger big" : "icon danger", title: label, disabled: state === "unloading",
      onclick: (e) => { e.stopPropagation(); unloadActive(); } }, icon("stop"), withText ? label : null);
  }
  const cfg = models && (models.configs.find((c) => c.name === name) || {}).config;
  return el("button", { class: withText ? "primary big" : "icon ok", title: "Load", disabled: !canLoad() || !cfg,
    onclick: (e) => { e.stopPropagation(); load(name); } }, icon("play"), withText ? "Load" : null);
}

// ---- Strata's prepared models, grouped like the desktop app (app/host/src/lib/native-catalog.ts, v0.2.27)

const VERSION_LABELS = { Q2_0: "Fastest", IQ2_XS: "Compact", IQ3_XXS: "Balanced", IQ3_S: "High quality", IQ1_M: "Coding",
  "Gyro-S": "Smallest", "Gyro-M": "Small memory",
  "SQ-64": "Flagship", "SQ-96": "High quality", "SQ-128": "Highest quality", "SQ-20": "Lossless", "SQ-15": "Flagship", "SQ-10": "Compact",
  NVFP4: "NVFP4 (Strata’s version)", "NVFP4-NVIDIA": "NVFP4 (NVIDIA’s version)", "NVFP4-QAD": "NVFP4 (NVIDIA, trained for FP4)",
  // Hy4-Flash GGUF builds by AngelSlim (Strata 0.2.25, NVIDIA only)
  Q4_K_M_MTP_Q8_0: "Full model", Q4_K_M_MTP_Q8_0_Prune25: "Less RAM" };
const EDITIONS = { swift: "Swift 1.5", coder: "Coder", unsloth: "Unsloth", gyro: "Gyro" };
const GROUPS = [
  { id: "qwen3.8", title: "Qwen3.8-Flash-Next" },
  { id: "qwen3.6", title: "Qwen3.6-35B-A3B" },
];

function groupOf(row) {
  const text = `${row.family_title || ""} ${row.family || ""}`;
  if (row.family === "qwen4-35b-a3b") return { id: row.family, title: row.family_title || row.family };  // also "35B-A3B"
  if (/qwen3[._-]?6|35b[-_]?a3b/i.test(text)) return GROUPS[1];
  if (["qwen", "swift", "coder", "unsloth", "gyro"].includes(row.family) || /qwen3[._-]?8|flash.next/i.test(row.family_title || "")) return GROUPS[0];
  return { id: row.family, title: row.family_title || row.family };
}

function versionLabel(row) {
  const label = VERSION_LABELS[row.model] || row.model;
  const edition = groupOf(row).id === "qwen3.8" ? EDITIONS[row.family] || "" : "";
  return [edition, label === row.model && edition ? "" : label].filter(Boolean).join(" · ");
}

/** The rows `strata launch` can start, in the app's groups. */
function catalogGroups() {
  const rows = (models && models.catalog.rows) || [];
  const groups = new Map();
  for (const row of rows) {
    const g = groupOf(row);
    if (!groups.has(g.id)) groups.set(g.id, { ...g, rows: [] });
    groups.get(g.id).rows.push(row);
  }
  const order = GROUPS.map((g) => g.id);
  return [...groups.values()].sort((a, b) => (order.indexOf(a.id) + 1 || 99) - (order.indexOf(b.id) + 1 || 99));
}

function catalogRow(cfg) {
  if (!models || !cfg) return null;
  const rows = models.catalog.rows.filter((r) => r.model && r.model.toLowerCase() === (cfg.model || "").toLowerCase());
  return rows.find((r) => r.family === cfg.family) || (rows.length === 1 ? rows[0] : null);
}

// Whether a config reads pictures: the picture reader on, and a build that reads pictures (catalog `images`; without
// a catalog row its setting counts). The chat's picture button and the "pictures" badge next to a config (dashboard,
// Model configs, the config's header; user, 2026-12-05) use this.
function seesPictures(cfg) {
  if (!cfg || !cfg.vision || cfg.vision === "off") return false;
  const row = catalogRow(cfg);
  return !row || readsPictures(row);
}
// Strata's catalog says a build has pictures (images); Qwen4-35B-A3B's .strata builds read them only with engine 0.1.75
// and newer (reads_pictures, Strata 0.2.28).
const readsPictures = (row) => Boolean(row.images) && row.reads_pictures !== false;
const picturesBadge = (cfg) => (seesPictures(cfg) ? badge("pictures", "plain") : null);

function suggestName(row, context) {
  const model = (row.model || "").toLowerCase().replace(/[^a-z0-9_-]+/g, "_");
  const prefix = row.family && row.family !== "qwen" && !model.startsWith(row.family) ? row.family + "-" : "";
  let name = `${prefix}${model}-${(context || "").toLowerCase()}`.replace(/-+/g, "-").replace(/^[^a-z]+/, "").replace(/-$/, "");
  return NAME_PATTERN.test(name) ? name.slice(0, 48) : "";
}

// ---- shell: sidebar, top bar, banners

// A small icon button at the right end of a sidebar link. It does its own thing instead of following the link.
function navAction(name, title, action) {
  const node = icon(name);
  node.className = "nav-act";
  node.title = title;
  node.setAttribute("role", "button");
  node.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); action(); });
  return node;
}

async function deleteConfig(name) {
  if (!confirm(`Delete the settings “${name}”? The model files in /data are not touched.`)) return;
  try {
    await api(`/api/models/${name}/delete`, {});
    await refreshModels();
    if (location.hash === `#/configs/${name}` || location.hash.startsWith(`#/configs/${name}/`)) go("#/configs");
    else { renderShell(); if (view && view.update) view.update(); }
  } catch (e) { alert(e.message); }
}

function renderShell() {
  const first = location.hash.slice(2).split("/")[0];
  const route = ["configs", "models", "new", "logs", "hardware"].includes(first) ? first : "dashboard";
  document.querySelectorAll(".nav[data-route]").forEach((a) => a.classList.toggle("active", a.dataset.route === route));
  const nav = $("model-nav");
  nav.replaceChildren(...(models ? models.configs : []).map((c) => {
    const st = modelState(c.name);
    const active = location.hash === `#/configs/${c.name}` || location.hash.startsWith(`#/configs/${c.name}/`);
    return el("a", { class: "nav" + (active ? " active" : ""), href: `#/configs/${c.name}`, title: c.name },
      el("span", { class: "dot " + st }), el("span", { class: "name" }, c.name),
      navAction("edit", "Settings", () => go(`#/configs/${c.name}/settings`)),
      navAction("trash", "Delete", () => deleteConfig(c.name)));
  }));
  if (!status) return;
  const m = status.model;
  const st = m.active ? modelState(m.active) : "stopped";
  // Strata's setup for a newer file runs only while no model is loaded, so it takes the model's place here.
  const run = status.update_run || {};
  const updating = !m.active && run.running;
  $("top-dot").className = "dot " + (updating ? "loading" : st);
  $("top-state").className = "badge " + (updating ? "loading" : st);
  $("top-state").textContent = updating ? `updating ${run.label}` : m.active ? `${m.active} · ${stateText(st)}` : "no model loaded";
  // Cancel or unload from every page, not only from the model's own page (DESIGN.md, section 3, point 10).
  const label = st === "unloading" ? "Unloading…" : st === "loading" ? "Cancel loading" : "Unload";
  $("top-action").replaceChildren(...(m.active && st !== "stopped" ? [el("button", { class: "danger", title: label,
    disabled: st === "unloading", onclick: unloadActive }, icon("stop"), label)] : []));

  const box = $("banners");
  box.replaceChildren();
  const add = (kind, text) => box.append(el("div", { class: "banner " + kind }, text));
  status.checks.errors.forEach((t) => add("error", t));
  if (status.placeholder.error && !m.active) add("error", status.placeholder.error);
  if (status.gpu_error) add("error", status.gpu_error);
  // Every error text comes tagged from the server: "Strata error:" for Strata's own messages, "Strata Supervisor
  // error:" for the supervisor's (core/messages.py), and is in the log as well.
  if (m.active && m.launch_error) add("error", `${m.launch_error} (${m.active})`);
  if (m.active && m.launch_info) add("note", m.launch_info);   // under Strata's refusal: how to get a build it cannot download
  if (m.active && m.error) add("error", `${m.error} (${m.active})`);
  if (status.unload.error) add("error", status.unload.error);
  if (run.error && !run.running) add("error", `${run.error} (update of ${run.label})`);
  if (status.unload.result && status.unload.result.error) add("error", status.unload.result.error);
  if (status.unload.result && status.unload.result.state !== "stopped")
    add("error", `Strata error: Unload did not finish: the model is ${status.unload.result.state}. A new model can be loaded only after it is stopped.`);
}

function setCrumb(...parts) {
  $("crumb").replaceChildren(...parts.flatMap((p, i) => [
    i ? el("span", { class: "rest" }, " / ") : null,
    p.href ? el("a", { href: p.href }, p.text) : el("span", { class: i ? "rest" : "" }, p.text)]).filter((x) => x !== null));
}

// ---- page: dashboard (the start page)

// The live card, and below it every config with its model: Strata's build (on disk when its files are in Strata's
// models folder) or the own GGUF folder in /models (GET /api/model-files).
function dashboardPage() {
  setCrumb({ text: "Dashboard" });
  const box = el("div", { class: "stack" });
  $("view").replaceChildren(box);
  let files = null;
  let error = null;
  let live = null;       // GET /api/live: { name, metrics, error }
  let liveError = null;  // the request itself failed
  const liveBox = el("div");
  const memBox = el("div");
  const tableBox = el("div", { class: "stack" });
  box.append(liveBox, memBox, tableBox);

  async function load() {
    try { files = await api("/api/model-files"); error = null; } catch (e) { error = e.message; }
    render();
  }

  async function poll() {
    try { live = await api("/api/live"); liveError = null; } catch (e) { liveError = e.message; }
    renderLive();
  }

  // Strata also counts a build as installed when a config of it runs from an own GGUF folder (--model-path), so
  // only rows with their files in Strata's models folder count here. Families with their own engine keep all builds
  // in one folder: a build is there when its own file is (the one with the version in its name, also an older name).
  function onDisk(row) {
    if (!files) return false;
    const folder = String(row.folder || "").toLowerCase();
    const names = new Set((files.strata || []).map((e) => e.name.toLowerCase()));
    if (!nativeKind(row)) return names.has(folder);
    const own = [...(row.files || []).map((x) => x.name), ...(row.old_files || [])].filter((n) => n.includes(row.model));
    return own.some((n) => names.has(`${folder}/${n}`.toLowerCase()));
  }

  // One row per config (the main thing, user 2026-12-04), its model below it: Strata's build or the own GGUF folder,
  // and whether its files are on disk. A click on the row opens the config.
  function render() {
    const configs = models ? models.configs : [];
    const catalog = models ? models.catalog : { rows: [] };
    const own = files && files.own ? files.own : [];
    const configRows = configs.map((c) => {
      const cfg = c.config;
      let modelText, where, kind, onDiskNow = null, extra = null;
      if (!cfg) {
        modelText = el("span", { class: "error-text" }, c.error);
      } else if (cfg.model_path) {
        const entry = own.find((e) => e.path === cfg.model_path);
        modelText = entry ? entry.name : cfg.model_path;
        where = cfg.model_path;
        kind = "own GGUF";
        onDiskNow = files ? Boolean(entry) : null;
      } else {
        const row = catalogRow(cfg);
        modelText = row ? `${groupOf(row).title} · ${versionLabel(row)}` : [cfg.family, cfg.model].filter(Boolean).join(" ");
        where = row ? `${row.family} ${row.model}` : "";
        kind = "Strata";
        // The files only: Strata's "installed" follows its run settings, which can be gone while the files are there
        // (removed at an image update, host/startup.py) and stays old in the catalog cache until it is read again.
        onDiskNow = files && row ? onDisk(row) : null;
        if (row && !row.offered) extra = badge("no longer offered by Strata", "warn");
      }
      const st = modelState(c.name);
      return el("div", { class: "row", onclick: () => go(`#/configs/${c.name}`), title: `Open ${c.name}` },
        el("span", { class: "dot " + st }),
        el("div", { class: "grow" },
          el("div", { class: "title mono" }, c.name),
          el("div", { class: "sub" }, modelText, where ? el("span", { class: "mono" }, ` · ${where}`) : null)),
        extra,
        onDiskNow === false ? badge("not downloaded yet", "warn") : null,
        kind ? badge(kind, "plain") : null,
        picturesBadge(cfg),
        stateBadge(st),
        // far right: load, greyed while another model is loaded; stop (or cancel) only on the loaded one (user, 2026-12-05)
        loadButton(c.name, false));
    });
    const notes = [
      catalog.error ? el("div", { class: "banner error" }, catalog.error) : null,
      error ? el("div", { class: "banner error" }, error) : null,
    ].filter(Boolean);
    const empty = !models ? "Loading…" : "No model configs yet. Use “New config”.";
    tableBox.replaceChildren(
      ...notes,
      el("section", { class: "card" },
        cardHead({ title: "Model configs", extra: [el("span", { class: "count" }, `(${configs.length})`)], hint: "Each with its model" }),
        el("div", { class: "rows" }, ...(configRows.length ? configRows : [el("div", { class: "empty" }, empty)]))));
  }

  // The live card: what the loaded model does right now, from Strata's /metrics (strata/metrics.py). At most one model
  // is loaded. Fields an engine does not fill are left out.
  function renderLive() {
    const name = status && status.model.active;
    const st = name ? modelState(name) : "stopped";
    const extra = name ? [el("a", { href: `#/configs/${name}`, class: "mono" }, name), stateBadge(st)] : [badge("none loaded")];
    const m = live && live.name === name ? live.metrics : null;
    const head = { title: "Loaded model", extra, hint: m && m.engine.engine ? m.engine.engine : null };
    const err = liveError || (live && live.error);
    if (!name || st === "stopped") { liveBox.replaceChildren(card(head, el("div", { class: "muted" }, "No model is loaded."))); return; }
    if (st === "loading") {
      // the same progress line and bar as the config page's header (progressOf: Strata's download line)
      const prog = progressOf(activeLaunch);
      // right of the progress line: the loading config's Logs tab, to watch Strata's output (user, 2026-12-05)
      const logs = logsButton(name);
      liveBox.replaceChildren(card(head, el("div", { style: "display:flex;align-items:center;gap:10px" },
        el("div", { class: "grow", style: "display:grid;gap:6px" },
          el("div", { class: "small muted" }, prog ? prog.text : "Live figures show up when the model is ready."),
          prog && prog.pct !== null ? meter(prog.pct) : null),
        logs)));
      return;
    }
    if (!m) {
      liveBox.replaceChildren(card(head, err ? el("div", { class: "banner error" }, err)
        : el("div", { class: "muted" }, st === "ready" ? "Reading Strata’s figures…"
          : st === "unloading" ? "Unloading." : "Live figures show up when the model is ready.")));
      return;
    }
    liveBox.replaceChildren(card(head, err ? el("div", { class: "banner error" }, err) : null, liveTiles(m)));
  }

  // The config's Logs tab, from the loading card and next to "Test chat" (user, 2026-12-05)
  function logsButton(name) {
    return el("button", { onclick: () => go(`#/configs/${name}/logs`) }, icon("logs"), "Logs");
  }

  function liveTiles(m) {
    const l = m.live, e = m.engine, last = m.last;
    const num = (x) => (typeof x === "number" ? x.toLocaleString("en") : "–");
    const rate = (x) => (typeof x === "number" ? `${x.toFixed(1)} tok/s` : "–");
    const share = (a, b) => (typeof a === "number" && b ? meter((100 * a) / b) : null);
    const tile = (title, badges, text, bar) => el("div", { class: "tile" },
      el("div", { class: "h" }, title, el("span", { class: "grow" }), ...badges), el("p", {}, text), bar);

    let phase;
    if (l.state === "reading") {
      phase = tile("Phase", [badge("reading the prompt", "loading")],
        l.prompt_total ? `${num(l.prompt_read)} of ${num(l.prompt_total)} tokens read` : "Reading the prompt.", share(l.prompt_read, l.prompt_total));
    } else if (l.state === "generating") {
      phase = tile("Phase", [badge(l.phase || "generating", "loading")],
        `${num(l.generated)}${l.max_tokens ? ` of at most ${num(l.max_tokens)}` : ""} tokens written` +
        (typeof l.elapsed_s === "number" ? `, ${l.elapsed_s.toFixed(1)} s` : ""), share(l.generated, l.max_tokens));
    } else {
      phase = tile("Phase", [badge(l.state || "unknown", l.state === "idle" ? "" : "warn")], "Waiting for a request.", null);
    }
    const busy = l.state === "generating" || l.state === "reading";
    const speed = tile("Speed", [badge(busy && typeof l.tok_s === "number" ? rate(l.tok_s) : last ? rate(last.decode_tok_s) : "–", "plain")],
      busy ? `Writing now; mean of this request ${rate(l.tok_s_mean)}, prompt ${rate(l.prefill_tok_s_mean)}.`
        : last ? `Last request: ${num(last.output_tokens)} token${last.output_tokens === 1 ? "" : "s"} in ${typeof last.duration_s === "number" ? last.duration_s.toFixed(1) : "–"} s.`
          : "No request yet.", null);
    const queueCount = (l.queued || 0) + (l.waiting || 0);
    const queue = tile("Queue", [badge(queueCount ? `${queueCount} waiting` : "empty", queueCount ? "warn" : "")],
      `${num(l.running || 0)} running` + (l.parallel ? ` of ${num(l.parallel)} at once` : "") +
        (e.parallel && e.parallel !== l.parallel ? ` (up to ${num(e.parallel)})` : "") + ".", null);
    const ctx = e.max_context ? (100 * m.context_used) / e.max_context : null;
    const context = tile("Context", [badge(ctx !== null ? `${ctx.toFixed(ctx < 10 ? 1 : 0)} %` : "–", "plain")],
      `${num(m.context_used)} of ${num(e.max_context)} tokens ${busy ? "in this request" : last ? "in the last request" : "used"}` +
        (typeof l.reused === "number" && l.reused && busy ? `, ${num(l.reused)} from the cache` : "") + ".",
      ctx !== null ? meter(ctx) : null);
    const t = m.totals;
    const totals = typeof t.requests === "number" ? el("p", { class: "muted small", style: "margin:0" },
      `Since the load: ${num(t.requests)} request${t.requests === 1 ? "" : "s"}, ${num(t.prompt_tokens)} tokens in, ${num(t.output_tokens)} out.`) : null;
    // bottom right, under the Context tile: the config's test chat (user, 2026-12-04) and its logs
    const chat = el("button", { onclick: () => go(`#/configs/${live.name}/chat`) }, icon("chat"), "Test chat");
    return el("div", { class: "stack" }, el("div", { class: "tiles four" }, phase, speed, queue, context),
      el("div", { style: "display:flex;align-items:center;gap:10px" }, totals, el("div", { class: "grow" }), chat, logsButton(live.name)));
  }

  // Memory in one line (user, 2026-12-05): each card's VRAM, RAM and swap, the same figures as the Hardware page,
  // from /api/status. The card title opens the Hardware page.
  function renderMemory() {
    if (!status) { memBox.replaceChildren(); return; }
    const gib = (bytes) => (bytes / GIB).toFixed(1);
    const item = (label, used, total, unit) => el("div", { class: "mem-item", title: `${label}: ${used} of ${total} ${unit} used` },
      el("div", { class: "mem-h" }, el("span", { class: "mem-label" }, label), el("span", { class: "mono" }, `${used} / ${total} ${unit}`)),
      meter(Number(total) ? (100 * Number(used)) / Number(total) : 0));
    const mem = status.memory || {};
    const items = [
      ...status.gpus.map((g) => g.vram_total_mib
        ? item(`${g.index} · ${g.name}`, ((g.vram_used_mib || 0) / 1024).toFixed(1), (g.vram_total_mib / 1024).toFixed(1), "GiB")
        : el("div", { class: "mem-item" }, el("div", { class: "mem-h" }, el("span", { class: "mem-label" }, `${g.index} · ${g.name}`), "VRAM unknown"))),
      mem.total ? item("RAM", gib(mem.total - mem.available), gib(mem.total), "GiB") : null,
      mem.swap_total ? item("Swap", gib(mem.swap_total - mem.swap_free), gib(mem.swap_total), "GiB")
        : el("div", { class: "mem-item" }, el("div", { class: "mem-h" }, el("span", { class: "mem-label" }, "Swap"), "none")),
    ].filter(Boolean);
    memBox.replaceChildren(el("section", { class: "card" },
      el("div", { class: "card-body mem-line" }, el("a", { class: "mem-title", href: "#/hardware", title: "Open the Hardware page" }, "Memory"),
        el("div", { class: "mem-grid" }, ...items))));
  }

  // A load can download a model and an unload ends one: read the files again when the loaded model or its state changes.
  let seen = status ? `${status.model.active}|${status.model.state}|${status.model.launch_running}` : "";
  function update() {
    const now = status ? `${status.model.active}|${status.model.state}|${status.model.launch_running}` : "";
    if (now !== seen) { seen = now; load(); } else render();
    renderLive();
    renderMemory();
  }

  renderMemory();
  load();
  poll();
  return { update, poll };
}

// ---- page: model list

function modelsPage() {
  setCrumb({ text: "Model configs" });
  const rows = el("div", { class: "rows" });
  let head = el("div");
  const box = el("section", { class: "card" }, head, rows);
  $("view").replaceChildren(box);

  function update() {
    const list = models ? models.configs : [];
    const ready = list.filter((c) => modelState(c.name) === "ready").length;
    head.replaceWith(head = cardHead({ title: "Model configs", extra: [
      el("span", { class: "count" }, `(${list.length})`),
      ready ? badge("1 ready", "ok") : badge("none loaded"),
      el("div", { class: "grow" }),
      el("button", { disabled: !(status && status.model.active) || (status && status.model.busy), onclick: unloadActive }, icon("stop"), "Unload"),
      el("button", { class: "primary", onclick: () => go("#/new") }, icon("plus"), "New config")] }));
    const ignored = (models && models.invalid_files) || [];
    const ignoredNote = ignored.length ? el("div", { class: "row", style: "cursor:default" }, el("div", { class: "banner warn grow" },
      `Ignored in /config/models: ${ignored.join(", ")}. Model names use lowercase letters, digits, '-' and '_' and start with a letter. Rename the file to use it.`)) : null;
    if (!list.length) {
      rows.replaceChildren(...[el("div", { class: "empty" }, "No model configs yet. Use “New config”."), ignoredNote].filter(Boolean));
      return;
    }
    rows.replaceChildren(...[...list.map((c) => {
      const st = modelState(c.name);
      const prog = st === "loading" ? progressOf(activeLaunch) : null;
      return el("div", { class: "row", onclick: () => go(`#/configs/${c.name}`) },
        el("div", { class: "grow" },
          el("div", { class: "title" }, titleOf(c.config, c.name)),
          el("div", { class: "sub" }, c.error ? el("span", { class: "error-text" }, c.error)
            : [el("span", { class: "mono" }, c.name), ` · ${c.config.context} · ${ramModeLabel(c.config)}`])),
        prog ? el("div", { style: "width:280px;display:grid;gap:4px" },
          el("div", { class: "progress", title: prog.text }, prog.text),
          prog.pct !== null ? meter(prog.pct) : null) : null,
        picturesBadge(c.config),
        stateBadge(st),
        el("button", { class: "icon", title: "Open", onclick: (e) => { e.stopPropagation(); go(`#/configs/${c.name}`); } }, icon("open")),
        loadButton(c.name, false));
    }), ignoredNote].filter(Boolean));
  }
  update();
  return { update };
}

function ramModeLabel(cfg) {
  if (!cfg) return "";
  const mode = RAM_MODES.find((x) => x.id === cfg.ram_mode);
  return cfg.ram_mode === "budget" ? `RAM budget ${cfg.ram_budget_gib} GiB` : (mode ? mode.title : cfg.ram_mode);
}

// ---- page: one model

function modelPage(name, tab) {
  const entry = models && models.configs.find((c) => c.name === name);
  setCrumb({ text: "Model configs", href: "#/configs" }, { text: name });
  if (!entry) {
    $("view").replaceChildren(el("section", { class: "card" }, el("div", { class: "empty" }, `There are no settings named ${name}.`)));
    return null;
  }
  tab = tab || "overview";
  let head = el("div");
  const headProgress = el("div", { class: "card-body hidden" });
  const header = el("section", { class: "card" }, head, headProgress);
  const tabs = el("div", { class: "seg" }, ...["overview", "chat", "logs", "settings"].map((t) =>
    el("a", { class: "chip" + (t === tab ? " on" : ""), href: `#/configs/${name}/${t}` }, t[0].toUpperCase() + t.slice(1))));
  const body = el("div", { class: "stack" });
  $("view").replaceChildren(el("div", { class: "stack" }, header, tabs, body));

  function updateHeader() {
    const st = modelState(name);
    head.replaceWith(head = cardHead({ title: titleOf(entry.config, name), big: true, extra: [
      el("span", { class: "mono muted" }, name), picturesBadge(entry.config), stateBadge(st), el("div", { class: "grow" }), loadButton(name, true)] }));
    const prog = st === "loading" ? progressOf(activeLaunch) : null;
    headProgress.classList.toggle("hidden", !prog);
    if (prog) headProgress.replaceChildren(el("div", { style: "display:grid;gap:6px" },
      el("div", { class: "small muted" }, prog.text), prog.pct !== null ? meter(prog.pct) : null));
  }
  updateHeader();
  const inner = tab === "logs" ? modelLogsTab(body, name) : tab === "settings" ? settingsForm(body, name, entry)
    : tab === "chat" ? chatTab(body, name, entry) : overviewTab(body, name, entry);
  return {
    update() { updateHeader(); if (inner && inner.update) inner.update(); },
    poll() { if (inner && inner.poll) inner.poll(); },
  };
}

function overviewTab(body, name, entry) {
  const cfg = entry.config;
  if (!cfg) {
    body.append(el("div", { class: "banner error" }, entry.error), el("p", {}, "Fix the file by hand or open ", el("a", { href: `#/configs/${name}/settings` }, "Settings"), "."));
    return null;
  }
  const roleText = () => {
    if (!cfg.gpu_roles) return "Strata's choice";
    return cfg.gpu_roles.split(",").map((part) => {
      const [i, r] = part.split("=");
      const g = status && status.gpus.find((x) => String(x.index) === i);
      return `${r}: card ${i}${g ? " (" + g.name + ")" : ""}`;
    }).join(", ");
  };
  const mono = (t) => el("span", { class: "mono" }, t);
  const row = catalogRow(cfg);
  const native = nativeKind(row);
  // Qwen3.6 and the native .strata families: their own engines skip KV format, RAM mode and VRAM reserve
  const own = isOwnPath(row) || Boolean(native);
  const unused = el("span", { class: "muted" }, "not used by this model");
  const settings = facts([
    ["Model", titleOf(cfg, name)], ["Version", cfg.model ? mono([cfg.family, cfg.model].filter(Boolean).join(" ")) : "—"],
    ["Own model files", cfg.model_path ? mono(cfg.model_path) : "—"], ["Context", mono(cfg.context)],
    ["KV format", kvText()], ["Pictures", cfg.vision],
    MTP_SIDECAR.has(native) ? ["MTP file", cfg.mtp || NATIVE_DRAFTER_DEFAULT[native]]
      : native ? ["Drafter", cfg.mtp === "off" ? "off" : NATIVE_DRAFTER_DEFAULT[native]] : ["Draft layer", cfg.mtp || "Strata's choice"],
    ["Parallel requests", cfg.parallel || "fit to the cards"], ["Cards", roleText()],
    ["RAM mode", own ? unused.cloneNode(true) : ramModeLabel(cfg)],
    ["VRAM reserve", own ? unused.cloneNode(true) : reserveText(cfg)],
    // the family's own options (FAMILY_OPTIONS), each with Strata's choice when empty
    ...(FAMILY_OPTIONS[native] || []).map((o) => [o.label, familyOptionText(o, cfg[o.name])]),
    ["Advanced", cfg.extra_set.length ? mono(cfg.extra_set.join(" ")) : "—"],
  ]);
  function kvText() {
    const list = kvChoices(row, status && status.checks.backend);
    if (!list) return unused.cloneNode(true);
    if (list === FLASH_KV) return mono(cfg.kv);
    const pick = cfg.kv && list.find(([v]) => v === cfg.kv);
    return pick ? mono(cfg.kv) : list[0][1];  // anything else in the file means Strata's default
  }
  const notes = cfg.notes ? el("p", { class: "muted", style: "white-space:pre-wrap;margin:0" }, cfg.notes) : null;
  const memBody = el("div", { style: "display:grid;gap:12px" });
  const memHint = el("span", { class: "hint" });
  let measured = null;
  const checkResult = el("div", { style: "display:grid;gap:8px" });
  const checkBtn = el("button", { onclick: runCheck }, "Check download");
  body.append(
    card({ title: "Settings", extra: [el("div", { class: "grow" }), el("a", { href: `#/configs/${name}/settings`, class: "small" }, "Edit")] }, settings, notes),
    card({ title: "Memory", extra: [memHint] }, memBody),
    card({ title: "Download and warnings", extra: [el("div", { class: "grow" }), checkBtn] },
      el("p", { class: "hint", style: "margin:0" }, "Asks Strata what loading this model would need: how much is still to download, and warnings such as a tight fit or a context beyond the trained length. Nothing is downloaded or started."),
      checkResult));

  function renderMemory() {
    const est = memoryEstimate(cfg);
    const live = status && status.model.active === name;
    const m = measured || {};
    const mGib = (x) => (typeof x === "number" ? gib(x) : "—");
    memHint.textContent = !measured ? "not loaded yet" : live ? "measured: running now" : `measured: last run, ${m.started || "?"}`;
    const measuredTotal = typeof m.ram_experts_gib === "number"
      ? m.ram_experts_gib + (m.conversation_gib || 0) + EST.baseGib : null;
    if (est && est.native) {
      // Left: Strata's own placement (hy4_fit / inkling_fit) at the family's default context. Right: the limits Strata's
      // setup gave the engine at the last start (engine_report.py, NATIVE_FLAGS), for this config's own context and cards.
      const cap = (x) => (typeof x === "number" ? `up to ${gib(x)}` : "—");
      const started = measured && typeof m.started === "string";
      const ssdNow = !started ? "—" : m.native_ssd ? "yes, what fits in neither" : typeof m.native_vram_cap_gib === "number" ? "nothing" : "—";
      // A start with a card limit but no RAM limit: Strata left the RAM tier open (every expert planned on the card).
      // Ling-3.2-Air and Qwen4-35B-A3B: no limits on the start line; the engine logs where the experts went (engine_report.py)
      const seen = (x) => (typeof x === "number" ? `experts ${gib(x)}` : null);
      const ramNow = typeof m.native_ram_cap_gib === "number" ? cap(m.native_ram_cap_gib)
        : started && typeof m.native_vram_cap_gib === "number" ? "no limit set" : seen(m.ram_experts_gib) || "—";
      const what = est.wholeModel ? "Model" : "Experts";
      const nrows = [[`${what} on the card`, `≈ ${gib(est.onCards)}`, typeof m.native_vram_cap_gib === "number" ? cap(m.native_vram_cap_gib) : seen(m.vram_experts_gib) || "—"],
        [`${what} in RAM`, `≈ ${gib(est.inRam)}`, ramNow],
        ["Read from the SSD", est.ssd > 0 ? `≈ ${gib(est.ssd)}` : est.ssdMode ? "a part" : "nothing", ssdNow]];
      if (!measured) memHint.textContent = "Strata's figures";
      memBody.replaceChildren(el("div", { style: "display:grid;grid-template-columns:max-content 1fr 1fr;gap:7px 24px" },
        el("span"), el("b", { class: "small" }, "Strata's plan"), el("b", { class: "small" }, MTP_SIDECAR.has(native) ? "Seen at the last start" : "Set at the last start"),
        ...nrows.flatMap(([k, a, b]) => [el("span", { class: "muted" }, k), el("span", { class: "mono" }, a), el("span", { class: "mono" }, b)])),
        el("p", { class: "hint", style: "margin:0" }, (est.wholeModel
          ? `What Strata plans for the whole build on this computer (weights, PLE table, context cache), at a context of ${est.contextText}, with the PLE table Strata would choose. `
          : `Where Strata places this build's experts on this computer, at a context of ${est.contextText} `
            + "and with pictures on. The engine, its buffers and the context cache come on top. ")
          + (est.ssd > 0 ? "What does not fit in VRAM and RAM is read from the SSD while the model answers: that is much slower. " : "")
          + (native === "hy4" ? "Hy4-Flash also reads its Engram file from the SSD all the time, so it needs a fast SSD. " : "")
          + (MTP_SIDECAR.has(native)
            ? "After a load, the right column shows where the engine put the experts, from its log."
            : "After a load, the right column shows the limits Strata gave the engine for this config (its context, cards and parallel requests). "
              + "On several cards Strata sets none and the engine places the experts itself.")));
      return;
    }
    const rows = [
      [est && est.ownPath ? "Experts on the main card" : "Experts on the cards", est ? `≈ ${gib(est.onCards)}` : "—", mGib(m.vram_experts_gib)],
      ...(est && est.ownPath ? [["Context cache (main card)", `≈ ${gib(est.cardCacheGib)}`, typeof m.session_gib === "number" ? gib(m.session_gib * (m.sessions || 1)) : "—"]] : []),
      ["Experts in RAM", est ? `≈ ${gib(est.ramExperts[cfg.ram_mode] ?? est.ramExperts.normal)}` : "—", mGib(m.ram_experts_gib)],
      ["Conversation cache", est && est.ownPath ? "none on this engine" : `up to ${gib(conversationCapGib())}`, mGib(m.conversation_gib)],
      ["Engine itself", `≈ ${gib(EST.baseGib)}`, "≈ " + gib(EST.baseGib)],
      ["RAM in total", est ? `≈ ${gib(est.total(cfg.ram_mode))}` : "unknown", measuredTotal !== null ? "≈ " + gib(measuredTotal) : "—"],
    ];
    const table = el("div", { style: "display:grid;grid-template-columns:max-content 1fr 1fr;gap:7px 24px" },
      el("span"), el("b", { class: "small" }, "Estimate"), el("b", { class: "small" }, "Strata reported"),
      ...rows.flatMap(([k, a, b], i) => [el("span", { class: i === rows.length - 1 ? "" : "muted" }, k),
        el("span", { class: "mono" }, a), el("span", { class: "mono" }, b)]));
    const usage = status && status.container_memory;
    const now = live && usage && usage.anon !== undefined ? el("div", { class: "seg", style: "gap:6px;align-items:center" }, "Container now:",
      badge(`${gib((usage.anon + usage.shmem) / GIB)} held`, "plain"), badge(`${gib(usage.file_cache / GIB)} file cache`, "plain")) : null;
    memBody.replaceChildren(...[table, now].filter(Boolean),
      el("p", { class: "hint", style: "margin:0" }, (est && est.ownPath
        ? "This model runs on Strata's own engine path on the main card only. When not every expert fits there, the engine keeps all of them in RAM. "
        : "") + "The estimate follows Strata's rules with sizes measured on one card; the real values come from the engine log after a load. "
        + "The file cache (model files read at load) is not counted: the system frees it when RAM is needed."));
  }
  async function loadMeasured() {
    try { measured = (await api(`/api/logs/${name}`)).memory; } catch (e) { /* keep the last */ }
    renderMemory();
  }
  renderMemory();
  loadMeasured();

  async function runCheck() {
    checkBtn.disabled = true;
    checkResult.replaceChildren(el("span", { class: "muted" }, "Asking Strata…"));
    try { renderPlan(checkResult, await api(`/api/models/${name}/plan`, {})); }
    catch (e) { checkResult.replaceChildren(el("div", { class: "banner error" }, e.message)); }
    finally { checkBtn.disabled = false; }
  }
  // While the model runs, read the engine's figures every 5th poll (about 10 s); once more right after it stops.
  let wasLive = false, polls = 0;
  return {
    poll() {
      const live = Boolean(status && status.model.active === name && status.model.state === "ready");
      if ((live && polls++ % 5 === 0) || (live && !wasLive) || (!live && wasLive)) loadMeasured(); else renderMemory();
      wasLive = live;
    },
  };
}

/** Strata's answer to `--plan --output json`: {"schema_version", "ok", "plan": {...}}, a refusal is {"ok": false, "error": {...}}. */
function renderPlan(box, r) {
  box.replaceChildren();
  if (!r.plan) { box.append(el("div", { class: "banner error" }, r.text || `Strata error: strata launch --plan ended with exit code ${r.exit_code}.`)); return; }
  if (r.plan.ok === false && r.plan.error) { box.append(el("div", { class: "banner error" }, r.plan.error.message || JSON.stringify(r.plan.error))); return; }
  const p = r.plan.plan || {};
  const warnings = p.warnings || [];
  warnings.forEach((w) => box.append(el("div", { class: "banner warn" }, w)));
  if (!warnings.length) box.append(el("div", { class: "banner note" }, "No warnings."));
  const rows = [];
  if (p.model && p.model.title) rows.push(["Model", p.model.title]);
  if (p.download) rows.push(["Download", p.download.text || (p.download.gb != null ? p.download.gb + " GB" : "unknown")]);
  if (p.drafting) rows.push(["Draft layer", String(p.drafting)]);
  if (p.speed) rows.push(["Speed", String(p.speed)]);
  if (p.flags) rows.push(["Strata settings", el("span", { class: "mono" }, String(p.flags))]);
  box.append(facts(rows));
}

/**
 * GB a native build downloads with these settings: Strata's file list for this computer, changed by the options the
 * config sets (no MTP file with mtp off; Qwen4's PLE table and Loop file, catalog.py option_files). Mirrors
 * _with_options in web/api.py. The catalog's figure for every other row.
 */
function downloadGb(row, cfg) {
  if (!row.native || !Array.isArray(row.files) || !row.files.every((x) => typeof x.bytes === "number")) return row.download_gb;
  let files = row.files.filter((x) => cfg.vision !== "off" || !/vision/i.test(x.name));
  if (MTP_SIDECAR.has(row.native) && cfg.mtp === "off") files = files.filter((x) => !/-mtp\./i.test(x.name));
  const extra = row.option_files || {};
  if (cfg.ple && extra[cfg.ple]) files = [...files.filter((x) => !/-ple-/i.test(x.name)), extra[cfg.ple]];
  if (cfg.loop === "on" && extra.loop) files = [...files, extra.loop];
  return files.reduce((sum, x) => sum + (x.bytes || 0), 0) / 1e9;
}

/** One family option as the overview shows it: the chosen value, or what an empty one means. */
function familyOptionText(o, value) {
  if (o.number) return value ? `${value} ${o.unit}` : o.name === "cpu_coexec" ? "off" : "Strata's choice";
  const hit = o.choices.find(([v]) => v === (value || ""));
  return hit ? hit[1] : String(value);
}

function reserveText(cfg) {
  const parts = [];
  if (cfg.vram_reserve_mib !== null && cfg.vram_reserve_mib !== undefined) parts.push(`first card ${cfg.vram_reserve_mib} MiB`);
  if (cfg.vram_reserve_later_mib !== null && cfg.vram_reserve_later_mib !== undefined) parts.push(`later cards ${cfg.vram_reserve_later_mib} MiB`);
  return parts.length ? parts.join(", ") : "Strata's default";
}

// ---- log panels (model page and Logs page)

function logPanel(title, hintNode) {
  const pre = el("pre");
  const node = el("section", { class: "card logpanel" }, cardHead({ title, extra: [hintNode] }), pre);
  return { node, pre };
}

function logSwitcher(container, grid, options, panels, start) {
  let mode = start;
  function layout() {
    container.replaceChildren(chips(options, mode, (id) => { mode = id; layout(); }));
    const shown = mode === "both" ? [panels.launch, panels.engine] : [panels[mode]];
    grid.className = "logs" + (shown.length === 2 ? " two" : "");
    grid.replaceChildren(...shown.map((p) => p.node));
  }
  layout();
}

// ---- config page: a small test chat with the loaded model

// The conversation of each config while the page stays open (switching tabs keeps it; a reload clears it). Nothing is
// stored on the server. Requests go to /v1/chat/completions on this port (web/proxy.py) with the API key, streamed.
// Strata sends the thinking part as delta.reasoning_content and the answer as delta.content; the last chunk carries
// usage and timings (checked with Inkling-2-Mini, Strata 0.2.24).
const chats = new Map();  // config name -> [{ role, content, reasoning, stats, error }]
let apiKeyCache = null;

function chatTab(body, name, entry) {
  if (!chats.has(name)) chats.set(name, []);
  const list = chats.get(name);
  let controller = null;
  // Pictures: only for a config with the picture reader on whose build reads pictures (catalog `images`). They go to
  // Strata as data: URLs inside the request (OpenAI image_url parts; serve/frontend.py reads them; JPEG/PNG/BMP/GIF as
  // they are, other formats converted by Strata) and are kept nowhere but in this page's memory.
  const cfg = entry && entry.config;
  const row = cfg && catalogRow(cfg);
  const canSee = seesPictures(cfg);
  let pending = [];  // pictures for the next message: { name, url }
  const thumbs = el("div", { style: "display:flex;gap:8px;flex-wrap:wrap" });
  const picker = el("input", { type: "file", accept: "image/*", multiple: true, class: "hidden" });
  const attach = el("button", { class: canSee ? "" : "hidden", title: "Add pictures (or paste one into the message field)",
    onclick: () => picker.click() }, icon("image"), "Picture");
  const pictureNote = el("div");
  const log = el("div", { class: "chat" });
  const note = el("div");
  const input = el("textarea", { rows: 3, placeholder: "Message (Enter sends, Shift+Enter for a new line)" });
  const send = el("button", { class: "primary", onclick: () => submit() }, icon("play"), "Send");
  const stop = el("button", { class: "danger hidden", onclick: () => controller && controller.abort() }, icon("stop"), "Stop");
  const clear = el("button", { onclick: () => { if (controller) controller.abort(); list.length = 0; pending = []; renderThumbs(); renderLog(); } }, icon("trash"), "New chat");
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); } });
  function addFiles(files) {
    const images = [...files].filter((f) => f.type.startsWith("image/"));
    if (!images.length) return false;
    if (!canSee) {
      pictureNote.replaceChildren(el("div", { class: "banner note" },
        "Strata Supervisor info: This config reads no pictures. Turn on “Pictures (vision)” in its Settings and load it again."));
      return true;
    }
    for (const file of images) {
      const reader = new FileReader();
      reader.onload = () => { pending.push({ name: file.name || "pasted picture", url: reader.result }); renderThumbs(); };
      reader.readAsDataURL(file);
    }
    return true;
  }
  picker.addEventListener("change", () => { addFiles(picker.files); picker.value = ""; });
  input.addEventListener("paste", (e) => { if (e.clipboardData && addFiles(e.clipboardData.files)) e.preventDefault(); });
  function renderThumbs() {
    thumbs.replaceChildren(...pending.map((p, i) => el("div", { class: "thumb", title: p.name },
      el("img", { src: p.url, alt: p.name }),
      el("button", { class: "icon", title: "Remove", onclick: () => { pending.splice(i, 1); renderThumbs(); } }, icon("trash")))));
    fit();
  }
  body.append(card({ title: "Chat", hint: canSee ? "A quick test with the loaded model. Pictures go along with a message. Not saved."
    : "A quick test with the loaded model. Not saved." }, note, log, pictureNote, thumbs, input,
    el("div", { style: "display:flex;gap:10px;align-items:center" }, send, stop, attach, picker, el("div", { class: "grow" }), clear)));

  // The message list takes the window's height below its top, minus the input and buttons and a margin, so the
  // card ends 40 px (the page's bottom padding) above the window's bottom edge and follows a resize (user, 2026-12-04).
  const chatCard = body.lastElementChild;
  function fit() {
    if (!log.isConnected) { window.removeEventListener("resize", fit); return; }
    const top = log.getBoundingClientRect().top + window.scrollY;
    const below = chatCard.getBoundingClientRect().bottom - log.getBoundingClientRect().bottom;
    log.style.height = `${Math.max(200, Math.floor(window.innerHeight - top - below - 40))}px`;
  }
  window.addEventListener("resize", fit);

  const ready = () => modelState(name) === "ready";
  function update() {
    const ok = ready();
    note.replaceChildren(...(ok ? [] : [el("div", { class: "banner note" },
      "Strata Supervisor info: The chat works only while this config is loaded. Load it first.")]));
    input.disabled = !ok;
    send.disabled = !ok || Boolean(controller);
    fit();
  }

  function bubble(m) {
    if (m.role === "user") return el("div", { class: "msg user" }, ...(m.images || []).map((p) => el("img", { src: p.url, alt: p.name, title: p.name })),
      m.content ? el("div", {}, m.content) : null);
    const parts = [];
    if (m.reasoning) {
      const d = el("details", { class: "think" }, el("summary", { onclick: () => { m.thinkOpen = !d.open; } },
        m.content || m.error ? "Thinking" : "Thinking…"), el("div", {}, m.reasoning));
      // open while it thinks, closed once the answer starts, unless the user clicked it (the toggle event also fires
      // when the code sets open, so only a click counts)
      d.open = m.thinkOpen !== undefined ? m.thinkOpen : !m.content && !m.error;
      parts.push(d);
    }
    if (m.content) parts.push(el("div", {}, m.content));
    if (!m.content && !m.reasoning && !m.error) parts.push(el("div", { class: "muted" }, "…"));
    if (m.error) parts.push(el("div", { class: "banner error" }, m.error));
    if (m.stats) parts.push(el("div", { class: "small muted" }, m.stats));
    return el("div", { class: "msg bot" }, ...parts);
  }

  function renderLog() {
    log.replaceChildren(...(list.length ? list.map(bubble) : [el("div", { class: "empty" }, "No messages yet.")]));
    log.scrollTop = log.scrollHeight;
    update();
  }

  function statsOf(chunk) {
    const t = chunk.timings || {}, u = chunk.usage || {};
    const out = [];
    if (typeof u.prompt_tokens === "number") out.push(`${u.prompt_tokens} tokens in`);
    if (typeof u.completion_tokens === "number") out.push(`${u.completion_tokens} out`);
    if (typeof t.predicted_per_second === "number") out.push(`${t.predicted_per_second.toFixed(1)} tok/s`);
    if (typeof t.prompt_per_second === "number") out.push(`prompt ${t.prompt_per_second.toFixed(1)} tok/s`);
    return out.join(" · ");
  }

  async function submit() {
    const text = input.value.trim();
    if ((!text && !pending.length) || controller || !ready()) return;
    input.value = "";
    list.push({ role: "user", content: text, images: pending });
    pending = [];
    pictureNote.replaceChildren();
    renderThumbs();
    const answer = { role: "assistant", content: "", reasoning: "", stats: "", error: "" };
    list.push(answer);
    controller = new AbortController();
    stop.classList.remove("hidden");
    renderLog();
    try {
      if (apiKeyCache === null) apiKeyCache = (await api("/api/key", {})).api_key || "";
      const messages = list.filter((m) => m !== answer && !m.error).map((m) => ({ role: m.role,
        content: m.images && m.images.length ? [...(m.content ? [{ type: "text", text: m.content }] : []),
          ...m.images.map((p) => ({ type: "image_url", image_url: { url: p.url } }))] : m.content }));
      const response = await fetch("/v1/chat/completions", { method: "POST", signal: controller.signal,
        headers: { "Content-Type": "application/json", ...(apiKeyCache ? { Authorization: `Bearer ${apiKeyCache}` } : {}) },
        body: JSON.stringify({ model: name, stream: true, messages }) });
      if (!response.ok) {
        let msg = "";
        try { const d = await response.json(); msg = (d.error && (d.error.message || d.error)) || ""; } catch (e) { /* no JSON */ }
        // The placeholder's and the proxy's texts come tagged; anything else is Strata's answer.
        throw new Error(/^Strata/.test(msg) ? msg : `Strata error: ${msg || `HTTP ${response.status}`}`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, cut).trim();
          buffer = buffer.slice(cut + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let chunk;
          try { chunk = JSON.parse(data); } catch (e) { continue; }
          if (chunk.error) throw new Error(`Strata error: ${chunk.error.message || JSON.stringify(chunk.error)}`);
          const delta = (chunk.choices && chunk.choices[0] && chunk.choices[0].delta) || {};
          if (delta.reasoning_content) answer.reasoning += delta.reasoning_content;
          if (delta.content) answer.content += delta.content;
          if (chunk.usage || chunk.timings) answer.stats = statsOf(chunk);
        }
        renderLog();
      }
    } catch (e) {
      answer.error = e.name === "AbortError" ? "Strata Supervisor info: Stopped." : e.message;
    }
    controller = null;
    stop.classList.add("hidden");
    renderLog();
  }

  renderLog();
  return { update };
}

function modelLogsTab(body, name) {
  const switcher = el("div");
  const engineNote = el("span", { class: "hint" });
  const panels = { launch: logPanel("Launch output", el("span", { class: "hint" }, "this container run")), engine: logPanel("Engine log", engineNote) };
  const grid = el("div", { class: "logs" });
  body.append(switcher, grid);
  logSwitcher(switcher, grid, [["both", "Both"], ["launch", "Launch"], ["engine", "Engine"]], panels, "both");
  async function poll() {
    try {
      const r = await api(`/api/logs/${name}`);
      setPre(panels.launch.pre, r.launch, "No launch of this model since the container started.");
      setPre(panels.engine.pre, r.engine, "No engine log for this model yet.");
      engineNote.textContent = r.active ? "live"
        : r.engine_mtime ? `from the last run, ${new Date(r.engine_mtime * 1000).toLocaleString()}` : "";
    } catch (e) { setPre(panels.launch.pre, [], e.message); }
  }
  poll();
  return { poll };
}

// ---- settings form (edit and new), DESIGN.md sections 1 to 4

function settingsForm(body, name, entry) {
  const cfg = { ...DEFAULTS, ...((entry && entry.config) || {}) };
  if (!entry && status && status.gpus.length) cfg.gpu_roles = defaultRoles();
  const cat = models ? models.catalog : { rows: [], contexts: [], error: null };
  const limits = (status && status.limits) || {};
  let source = cfg.model_path ? "gguf" : "prepared";
  let roles = parseRoles(cfg.gpu_roles);
  // No roles saved (gpu_roles ""): Strata picks the cards at load time (no --gpu-roles). Kept until a role is picked.
  let autoRoles = Boolean(status && status.gpus.length) && !cfg.gpu_roles;
  let kvWanted = cfg.kv;  // the KV format asked for, kept while the list changes with the family (syncOwnPath)
  let autoName = "";  // the last suggested name; replaced on the next pick as long as nobody typed over it
  let ownMode = null; // the chosen version runs on an engine of its own: no KV format, RAM modes or VRAM reserve (syncOwnPath)
  let oneCard = false; // ... and on the main card only
  let ownKey = null;   // what syncOwnPath last set up the form for
  let native = null;   // "hy4" or "inkling": a family with .strata files and an engine program of its own
  let nativeRow = null; // ... and its catalog row (Qwen4-35B-A3B: parallel_max of the build)

  const input = (attrs) => el("input", { autocomplete: "off", ...attrs });
  const select = (fname, value, options) => el("select", { name: fname },
    ...options.map(([v, t]) => el("option", { value: v, selected: v === value }, t)));
  /** The fields of every family's own options (FAMILY_OPTIONS), basic or advanced; syncOwnPath shows those of the chosen family. */
  function familyFields(basic) {
    return Object.entries(FAMILY_OPTIONS).flatMap(([kind, opts]) => opts.filter((o) => Boolean(o.basic) === basic).map((o) => {
      const control = o.number
        ? input({ name: o.name, class: "mono", type: "number", min: o.number[0], max: o.number[1], placeholder: o.unit, value: cfg[o.name] || "" })
        : select(o.name, cfg[o.name] || "", o.choices);
      return el("label", { class: "f hidden", "data-family-kind": kind }, el("b", {}, o.label), control, el("i", {}, o.hint));
    }));
  }

  // 1. Model
  const ctx = cat.contexts.length ? cat.contexts.map((t) => (t % 1024 === 0 ? t / 1024 + "k" : String(t))) : ["32k", "64k", "128k", "256k"];
  const lists = [el("datalist", { id: "dl-contexts" }, ...ctx.map((x) => el("option", { value: x })))];
  const nameInput = input({ name: "config_name", class: "mono", required: true, pattern: NAME_PATTERN.source.slice(1, -1), maxlength: 48, value: name || "", readonly: Boolean(entry) });
  // Family and version are Strata's own names (`--family`, `--model`): lists from Strata's catalog, text fields only
  // when the catalog could not be read. A value the catalog does not know (an older settings file) stays selectable.
  const useLists = cat.rows.length > 0;
  const familyInput = useLists ? el("select", { name: "family", class: "mono" }) : input({ name: "family", class: "mono", placeholder: "e.g. qwen", value: cfg.family });
  const modelInput = useLists ? el("select", { name: "model", class: "mono" }) : input({ name: "model", class: "mono", placeholder: "e.g. Q2_0", value: cfg.model });
  // The folder of own GGUF files: a list of the folders in /models, like the other lists.
  const pathInput = el("select", { name: "model_path", class: "mono" });
  const sourceTabs = el("div");
  const chosen = el("div", { class: "chosen" });
  const picker = el("div", { class: "picker hidden" });
  let ownModels = null;       // /api/own-models
  const folderNote = el("span", { class: "chosen" });   // Strata's answer for the chosen folder (pickFolder)
  const folderField = el("label", { class: "f" }, el("b", {}, "Folder"), pathInput,
    el("i", {}, "a folder in /models with the .gguf files of one model; Strata says which model it is"), folderNote);
  const versionExplain = el("i");
  const modelFields = el("div", { class: "fields" },
    field("Name", nameInput, entry ? "fixed once saved" : "lowercase, used for Strata's preset"),
    folderField,
    field("Family", familyInput, "Strata's model family; empty only when the version is unique"),
    el("label", { class: "f" }, el("b", {}, "Version"), modelInput, versionExplain));
  const preparedBox = el("div", { style: "display:grid;gap:12px" }, chosen, picker);
  const section1 = card({ num: 1, title: "Model", hint: "what to run" }, sourceTabs, preparedBox, modelFields,
    cat.error ? el("div", { class: "banner note" }, cat.error) : null);

  // 2. Run
  const ctxExplain = el("i", {}, "e.g. 32k, 128k or tokens");
  const kvExplain = el("i");
  const visionExplain = el("i");
  const mtpLabel = el("b", {}, "Draft layer (MTP)");
  const mtpExplain = el("i");
  const parallelExplain = el("i", {}, "0 = fit to the cards");
  const section2 = card({ num: 2, title: "Run", hint: "context and engine" }, el("div", { class: "fields" },
    field("Context", input({ name: "context", class: "mono", list: "dl-contexts", value: cfg.context }), ctxExplain),
    el("label", { class: "f" }, el("b", {}, "KV format"), select("kv", cfg.kv, FLASH_KV), kvExplain),
    el("label", { class: "f" }, el("b", {}, "Pictures (vision)"), select("vision", cfg.vision, [["off", "off"], ["on", "on"], ["gpu", "on, reader on the card"], ["cpu", "on, reader on the CPU"]]), visionExplain),
    el("label", { class: "f" }, mtpLabel, select("mtp", cfg.mtp, [["", "Strata's choice"], ["on", "on"], ["off", "off (saves about 1 GB VRAM, slower)"]]), mtpExplain),
    el("label", { class: "f" }, el("b", {}, "Parallel requests"), input({ name: "parallel", class: "mono", type: "number", min: 0, max: 8, value: cfg.parallel }), parallelExplain),
    ...familyFields(true)));

  // 3. Cards
  const quick = el("div");
  const gpuTiles = el("div", { class: "tiles" });
  const cardsNote = el("div", { class: "banner note hidden" });
  const cardLimitWarn = el("div", { class: "banner warn hidden" });  // more cards on than Strata uses for this model
  const section3 = card({ num: 3, title: "Cards", hint: "which GPU does what" }, cardsNote, cardLimitWarn, quick, gpuTiles,
    el("div", { class: "hint" }, status && status.gpus.length
      ? "Strata's choice, or exactly one card main. The numbers are the ones --gpu-roles expects; engine logs (CUDA0, CUDA1) and plan texts (GPU 1, GPU 2) count differently."
      : "No cards found. Strata chooses."));

  // 4. Memory
  const reserveFirst = el("b", {}, "First card");
  const reserveLater = el("b", {}, "Later cards");
  const ramTiles = el("div", { class: "tiles two" });
  const reserveFirstExplain = el("i");
  const reserveLaterExplain = el("i");
  // Qwen3.6 (an engine path of its own) has no RAM modes: the engine places the experts itself.
  const OWN_RAM_TEXT = "This model runs on Strata's own engine path: it keeps every expert it can on the main card, and when not all fit, a copy of every expert in RAM. "
    + "There are no RAM modes and no VRAM reserve. To leave VRAM free for other programs, set expert-vram=GiB (the experts' share of the card) under Advanced.";
  const ownRamNote = el("div", { class: "banner note hidden" }, OWN_RAM_TEXT);
  const budgetMax = limits.ram_bytes ? Math.floor((limits.ram_bytes + (limits.swap_bytes || 0)) / GIB) : 4096;
  const budgetDefault = cfg.ram_budget_gib || (limits.ram_bytes ? Math.max(1, Math.floor(limits.ram_bytes / GIB)) : 28);
  const budgetInput = input({ type: "number", name: "ram_budget_gib", class: "budget", min: 1, max: budgetMax, value: budgetDefault });
  // Only with the RAM tiles: the own-path engine has no conversation cache in RAM, and for Hy4-Flash and
  // Inkling-2-Mini Strata does not pass a bigger one (serve/server.py engine_args returns before it).
  const ramHint = el("div", { class: "hint" }, `Estimates include the conversation cache (up to ${gib(conversationCapGib())}) and the engine itself, not the file cache the system frees when needed. After a load, the model page shows what Strata reported.`);
  const section4 = card({ num: 4, title: "Memory", hint: "VRAM reserve and RAM" },
    el("div", { class: "fields two" },
      el("label", { class: "f" }, reserveFirst, input({ name: "vram_reserve_mib", class: "mono", type: "number", min: 0, max: 262144, placeholder: "MiB", value: cfg.vram_reserve_mib ?? "" }),
        reserveFirstExplain),
      el("label", { class: "f" }, reserveLater, input({ name: "vram_reserve_later_mib", class: "mono", type: "number", min: 0, max: 262144, placeholder: "MiB", value: cfg.vram_reserve_later_mib ?? "" }),
        reserveLaterExplain)),
    ramTiles, ownRamNote, ramHint);

  // 5. Advanced (collapsed): the family's expert options first, then --set and notes
  const familyAdvanced = el("div", { class: "fields" }, ...familyFields(false));
  const familyAdvancedSet = Object.values(FAMILY_OPTIONS).flat().some((o) => !o.basic && cfg[o.name]);
  const advanced = el("details", { class: "card", open: Boolean(cfg.extra_set.length || cfg.notes || familyAdvancedSet) },
    el("summary", { class: "card-head" }, el("span", { class: "caret" }, icon("caret")), el("h2", {}, "Advanced"),
      el("span", { class: "hint" }, "engine settings (--set) and notes")),
    el("div", { class: "card-body" },
      familyAdvanced,
      field("Engine settings", el("textarea", { name: "extra_set", class: "mono", placeholder: "prefill=65536" }, cfg.extra_set.join("\n")), "one KEY=VALUE per line, passed as --set"),
      field("Notes", el("textarea", { name: "notes" }, cfg.notes))));

  const planBox = el("div", { style: "display:grid;gap:8px" });
  const planCard = el("section", { class: "card hidden" }, cardHead({ title: "Plan", hint: "what loading these settings would need" }), el("div", { class: "card-body" }, planBox));
  const err = el("span", { class: "error-text" });
  const planBtn = el("button", { type: "button", class: "big", onclick: plan }, "Plan");
  const form = el("form", { autocomplete: "off", novalidate: true },
    entry && status && status.model.active === name ? el("div", { class: "banner note" }, "This model is loaded. Saved changes apply at its next load.") : null,
    section1, section2, section3, section4, advanced, planCard,
    el("div", { class: "actionbar" }, el("button", { type: "submit", class: "primary big" }, "Save"), planBtn, err,
      el("span", { class: "hint" }, entry ? "Saved changes apply at the next load." : "Nothing is loaded until you press Load on the model page.")),
    ...lists);
  body.append(form);
  if (entry) {
    body.append(el("div", { class: "danger-zone" }, el("div", { class: "grow" }, el("strong", {}, "Delete these settings"),
      el("div", { class: "hint" }, "Removes only the settings file. The model files in /data stay.")),
      el("button", { class: "danger", disabled: status && status.model.active === name, onclick: () => deleteConfig(name) }, "Delete")));
  }
  const f = form.elements;

  // ---- checks while typing: a field turns red as soon as its value is wrong, and back when it is right.
  // The rules mirror model_config.py, so most mistakes show before Save. Hovering a red field tells why.
  const CONTEXT_RE = /^(\d{1,8}|\d{1,5}[kKmM])$/;
  const SET_RE = /^[A-Za-z0-9_][A-Za-z0-9_.-]*(=[^\s\x00-\x1f\x7f]*)?$/;
  const MANAGED = new Set(["resident-experts", "resident-budget-gib", "mmap-experts", "vram-reserve-mib", "vram-reserve-later-mib",
    "host", "port", "parallel", "gpu", "gpu-roles", "api-key", "vision", "mtp", "kv", "max-context"]);
  const whole = (v, lo, hi) => /^\d+$/.test(v) && Number(v) >= lo && Number(v) <= hi;
  const rules = new Map([
    [nameInput, (v, saving) => !v ? (saving ? "Give the settings a name." : "")
      : NAME_PATTERN.test(v) ? "" : "Only lowercase letters, digits, '-' and '_', starting with a letter (no capitals, no spaces)."],
    [pathInput, (v, saving) => saving && source === "gguf" && !v ? "Choose the folder with your GGUF files." : ""],
    [modelInput, (v, saving) => saving && !v ? (source === "gguf" ? "Choose which of Strata's versions these files are." : "Choose a model.") : ""],
    [f.context, (v) => CONTEXT_RE.test(v) ? "" : "A context size such as 32k, 128k, 1m or a number of tokens."],
    [f.parallel, (v) => { const top = maxParallel(); return v === "" || whole(v, 0, top) ? "" : top === 1 ? "0 or 1: this model answers one request at a time." : `0 (fit to the cards) or 1 to ${top}.`; }],
    [f.vram_reserve_mib, (v) => v === "" || whole(v, 0, 262144) ? "" : "Empty or a whole number of MiB, 0 to 262144."],
    [f.vram_reserve_later_mib, (v) => v === "" || whole(v, 0, 262144) ? "" : "Empty or a whole number of MiB, 0 to 262144."],
    [budgetInput, (v) => whole(v, 1, budgetMax) ? "" : `1 to ${budgetMax} GiB, the RAM plus swap this container has.`],
    [f.extra_set, (v) => {
      const lines = v.split("\n").map((x) => x.trim()).filter(Boolean);
      if (lines.length > 32) return "At most 32 lines.";
      for (const line of lines) {
        if (!SET_RE.test(line)) return `${line}: not KEY=VALUE (no spaces).`;
        const key = line.split("=")[0].replace(/^-+/, "").toLowerCase().replace(/_/g, "-");
        if (MANAGED.has(key)) return `${key} is set by the form, not here.`;
      }
      return "";
    }],
    [f.notes, (v) => v.length > 2000 ? "At most 2000 characters." : ""],
    ...Object.values(FAMILY_OPTIONS).flat().filter((o) => o.number).map((o) => [f[o.name],
      (v) => v === "" || whole(v, o.number[0], o.number[1]) ? "" : `Empty, 0 or a whole number up to ${o.number[1]} ${o.unit}.`]),
  ]);

  /** Check one field; marks it red with the reason as tooltip, or clears the mark. Returns the reason or "". */
  function check(node, saving = false) {
    const rule = rules.get(node);
    const why = rule ? rule(node.value.trim(), saving) : "";
    markField(node, why);
    return why;
  }

  function markField(node, why) {
    node.classList.toggle("invalid", Boolean(why));
    if (why) node.title = why; else node.removeAttribute("title");
  }

  /** The field a message from the server is about, so it can be marked as well. */
  function fieldOfMessage(text) {
    const t = text.toLowerCase();
    const map = [[/context size/, f.context], [/is not a version|set a version/, modelInput], [/model family/, familyInput],
      [/model folder/, pathInput], [/^parallel/, f.parallel], [/ram budget/, budgetInput], [/^vram_reserve_later_mib/, f.vram_reserve_later_mib],
      [/^vram_reserve_mib/, f.vram_reserve_mib], [/key=value|advanced|set by the form|extra_set/, f.extra_set], [/^notes/, f.notes],
      [/card role|one card the role main|two roles/, gpuTiles], [/^kv /, f.kv], [/^vision /, f.vision], [/^mtp /, f.mtp]];
    const hit = map.find(([re]) => re.test(t));
    if (hit) return hit[1];
    const opt = Object.values(FAMILY_OPTIONS).flat().find((o) => t.startsWith(o.name + " "));
    return opt ? f[opt.name] : null;
  }

  function showError(e) {
    err.textContent = e.message;
    const node = e.field || fieldOfMessage(e.message);
    if (!node) return;
    markField(node, e.message);
    if (node.closest("details")) node.closest("details").open = true;
    node.scrollIntoView({ behavior: "smooth", block: "center" });
    if (node.focus) node.focus({ preventScroll: true });
  }

  for (const node of rules.keys()) node.addEventListener("input", () => check(node));
  for (const node of [pathInput, modelInput]) node.addEventListener("change", () => check(node));

  // ---- section 1 behaviour

  function renderSource() {
    sourceTabs.replaceChildren(chips([["prepared", "Prepared Strata model"], ["gguf", "GGUF file"]], source, (id) => { source = id; renderSource(); }));
    preparedBox.classList.toggle("hidden", source !== "prepared");
    folderField.classList.toggle("hidden", source !== "gguf");
    versionExplain.textContent = source === "gguf"
      ? "which of Strata's versions these files are; Strata needs it for its prepared data"
      : "Strata's name for the version, e.g. Q2_0, IQ3_S, Gyro-S";
    renderChosen();
    if (source === "gguf" && !ownModels) loadOwnModels();
  }

  // ---- family and version lists

  function fillFamilies(selected) {
    if (!useLists) return;
    const fams = new Map();
    for (const r of cat.rows) if (r.family && !fams.has(r.family)) fams.set(r.family, r.family_title || r.family);
    const opts = [["", "— Strata's choice —"], ...[...fams].map(([id, title]) => [id, `${id} · ${title}`])];
    if (selected && !fams.has(selected)) opts.push([selected, `${selected} (not in Strata's list)`]);
    familyInput.replaceChildren(...opts.map(([v, t]) => el("option", { value: v, selected: v === selected }, t)));
  }

  function fillVersions(selected) {
    if (!useLists) return;
    const fam = familyInput.value;
    const seen = new Set();
    const rows = cat.rows.filter((r) => (!fam || r.family === fam) && !seen.has(r.model) && seen.add(r.model));
    const opts = [["", "— choose —"], ...rows.map((r) => {
      const label = VERSION_LABELS[r.model];
      return [r.model, label && label !== r.model ? `${r.model} · ${label}` : r.model];
    })];
    if (selected && !rows.some((r) => r.model === selected)) opts.push([selected, `${selected} (not in Strata's list${fam ? " for " + fam : ""})`]);
    modelInput.replaceChildren(...opts.map(([v, t]) => el("option", { value: v, selected: v === selected }, t)));
  }

  function setModel(family, model) {
    if (useLists) { fillFamilies(family); familyInput.value = family; fillVersions(model); }
    else familyInput.value = family;
    modelInput.value = model;
  }

  // ---- own GGUF folders under /models (DESIGN.md, section 1: chosen from a list, no free path)

  async function loadOwnModels() {
    fillFolders("loading");
    try { ownModels = await api("/api/own-models"); } catch (e) { ownModels = { error: e.message, folders: [] }; }
    fillFolders();
    updateContextInfo();
  }

  /**
   * The longest context the model offers, shown under the Context field. The model file's header is the truth
   * (own GGUF folders, and Strata models already downloaded); for a model not downloaded yet, Strata's catalog.
   */
  function contextLimit() {
    if (source === "gguf") {
      const folder = ((ownModels && ownModels.folders) || []).find((fo) => fo.path === pathInput.value);
      const n = folder && folder.header && folder.header.context_length;
      return typeof n === "number" ? { tokens: n, from: "file" } : null;
    }
    const row = catalogRow({ model: modelInput.value.trim(), family: familyInput.value.trim() });
    if (row && typeof row.trained_context === "number") return { tokens: row.trained_context, from: "file" };
    if (row && typeof row.max_context === "number") return { tokens: row.max_context, from: "catalog", installed: Boolean(row.installed) };
    return null;
  }

  function updateContextInfo() {
    const limit = contextLimit();
    const ctxField = f.context;
    const short = (n) => (n % 1048576 === 0 ? `${n / 1048576}M` : n % 1024 === 0 ? `${n / 1024}K` : String(n));
    if (!limit) ctxExplain.textContent = "e.g. 32k, 128k or tokens";
    else if (limit.from === "file") ctxExplain.textContent = `the model was trained for ${short(limit.tokens)} (${limit.tokens.toLocaleString("en")} tokens), says its file`;
    else ctxExplain.textContent = `Strata offers up to ${short(limit.tokens)} for this model${limit.installed ? "" : " (not downloaded yet)"}`;
    // More than that is allowed, Strata only warns: yellow, not red.
    const over = limit && !ctxField.classList.contains("invalid") && contextTokens(ctxField.value) > limit.tokens;
    ctxField.classList.toggle("warn-field", Boolean(over));
    if (over) ctxField.title = limit.from === "file"
      ? "More than the model was trained for: allowed, but answers can get less reliable."
      : "More than Strata offers for this model.";
    else if (!ctxField.classList.contains("invalid")) ctxField.removeAttribute("title");
  }

  /** The folder list. A folder that cannot be used stays visible but cannot be chosen; the reason is in its text. */
  function fillFolders(state) {
    const current = pathInput.value || cfg.model_path || "";
    const om = ownModels || { folders: [] };
    const opts = [];
    if (state === "loading") {
      opts.push(current ? [current, current, false] : ["", "loading…", true]);
      pathInput.replaceChildren(...opts.map(([v, t, off]) => el("option", { value: v, disabled: off, selected: true }, t)));
      return;
    }
    if (om.error) opts.push(["", `— ${om.error} —`, true]);
    else if (!om.exists) opts.push(["", "— nothing is mounted at /models —", true]);
    else if (!om.folders.length && !(om.broken || []).length) opts.push(["", "— no folders in /models —", true]);
    else opts.push(["", "— choose —", false]);
    for (const fo of om.folders || []) {
      const problem = fo.error ? "no usable .gguf files" : fo.missing.length ? `shards missing: ${fo.missing.join(", ")}` : "";
      opts.push([fo.path, problem ? `${fo.name} (${problem})` : fo.name, Boolean(problem)]);
    }
    for (const b of om.broken || []) opts.push(["", `${b.name} (a link that leads nowhere in the container)`, true]);
    for (const name of om.loose_files || []) opts.push(["", `${name} (a file, not a folder)`, true]);
    if (current && !(om.folders || []).some((fo) => fo.path === current)) opts.push([current, `${current} (not in /models)`, false]);
    pathInput.replaceChildren(...opts.map(([v, t, off]) => el("option", { value: v, disabled: off, selected: v === current && v !== "" }, t)));
  }

  /**
   * A folder was chosen: Strata says which of its models the files are (POST /api/own-models/identify), and family
   * and version follow its answer. Nothing is guessed here: when Strata does not take the folder, its own words are
   * shown and family and version stay empty for a choice by hand.
   */
  async function pickFolder() {
    const path = pathInput.value;
    const folder = ((ownModels && ownModels.folders) || []).find((fo) => fo.path === path);
    if (!folder) { folderNote.replaceChildren(); return; }
    folderNote.replaceChildren(el("span", { class: "hint" }, "Asking Strata which model these files are…"));
    let answer;
    try { answer = await api("/api/own-models/identify", { path }); } catch (e) { answer = { ok: false, failed: e.message }; }
    if (pathInput.value !== path) return;   // another folder was chosen meanwhile
    if (answer.ok) {
      setModel(answer.family || "", answer.model);
      folderNote.replaceChildren(badge("recognised", "ok"), el("span", { class: "hint" }, "Strata: ", answer.title || `${answer.family} ${answer.model}`));
    } else {
      setModel("", "");
      folderNote.replaceChildren(badge("not recognised", "bad"), el("span", { class: "hint" },
        answer.failed ? answer.failed : answer.message || "Strata error: no answer."));
    }
    if (!entry && (!nameInput.value || nameInput.value === autoName)) {
      const row = catalogRow({ model: modelInput.value, family: familyInput.value });
      autoName = row ? suggestName(row, f.context.value.trim()) : folder.name.toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^[^a-z]+/, "");
      if (!NAME_PATTERN.test(autoName)) autoName = "";
      nameInput.value = autoName;
    }
    renderChosen();
    updateEstimates();
  }

  /** The most parallel requests the chosen version takes: 1 for Hy4-Flash, 64 for Inkling-2-Mini, else 8. */
  function maxParallel() {
    if (native && nativeRow && Number.isInteger(nativeRow.parallel_max)) return nativeRow.parallel_max;
    return native ? NATIVE_PARALLEL[native] || 8 : 8;
  }

  /**
   * Qwen3.6 and other own-path families: one card, no KV format, RAM modes or VRAM reserve. Hy4-Flash and Inkling-2-Mini
   * (native): no KV format, RAM modes or VRAM reserve, pictures only on or off, the drafter on or off, their own parallel
   * limit; they keep helper cards (Strata 0.2.20). Runs when the version changes.
   */
  function syncOwnPath() {
    const row = catalogRow({ model: modelInput.value.trim(), family: familyInput.value.trim() });
    const kind = nativeKind(row);
    const own = isOwnPath(row) || Boolean(kind);
    const single = own && (!kind || MTP_SIDECAR.has(kind));  // Qwen3.6, Ling-3.2-Air, Qwen4-35B-A3B: the main card only
    // Qwen4-35B-A3B: pictures and parallel requests differ per build (catalog row, Strata 0.2.28), so they are part of the key.
    const key = `${own}|${kind}|${single}|${row && row.reads_pictures}|${row && row.parallel_max}`;
    if (key === ownKey) return;
    ownKey = key; ownMode = own; native = kind; oneCard = single; nativeRow = kind ? row : null;
    // KV format: the family's own list (kvChoices); a value it does not have becomes its default.
    const kvList = kvChoices(row, status && status.checks.backend);
    const kvNow = kvWanted;
    f.kv.replaceChildren(...(kvList || FLASH_KV).map(([v, t]) => el("option", { value: v }, t)));
    f.kv.value = (kvList || FLASH_KV).some(([v]) => v === kvNow) ? kvNow : (kvList || FLASH_KV)[0][0];
    f.kv.disabled = !kvList;
    kvExplain.textContent = !kvList ? "not used: this model's engine keeps its own cache format"
      : kind === "inkling" ? (status && status.checks.backend === "cuda" ? "the engine's context cache" : "fp16 or fp8 on this backend; k8v8 and k8v4 need CUDA")
      : kind === "qwen4" ? "the context cache of its 10 attention layers" + (status && status.checks.backend === "cuda" ? "" : "; fp8 needs CUDA")
      : own ? "the context cache on the card: fp16 halves it, fp8 quarters it" : "";
    for (const n of [f.vram_reserve_mib, f.vram_reserve_later_mib]) n.disabled = own;
    reserveFirstExplain.textContent = own ? "not used by this model" : "first card in Strata's order · empty = Strata's default";
    reserveLaterExplain.textContent = own ? "not used by this model" : "later cards · empty = Strata's default";
    ramTiles.classList.toggle("hidden", own);
    ramHint.classList.toggle("hidden", own);
    ownRamNote.textContent = kind
      ? "This model runs on its own engine program with its own model files. It places the experts itself: on the card, in RAM, and what does not fit is read from the SSD. "
        + "There are no RAM modes and no VRAM reserve. The memory figures on the model page are Strata's own."
      : OWN_RAM_TEXT;
    ownRamNote.classList.toggle("hidden", !own);
    // Pictures: the native engines read them with their own reader, so only on or off.
    for (const o of f.vision.options) if (o.value === "gpu" || o.value === "cpu") o.disabled = Boolean(kind);
    if (kind && (f.vision.value === "gpu" || f.vision.value === "cpu")) f.vision.value = "on";
    visionExplain.textContent = kind === "qwen4" && row && row.reads_pictures === false
      ? "this build reads no pictures with the installed engine: Strata switches them off"
      : kind ? "on downloads the picture reader file with the model" : "";
    // The drafter (DFly2 for Hy4-Flash in its model file, DFlash 2 for Inkling-2-Mini in a file of its own beside every
    // build). Strata's default (on for Hy4-Flash, measured for Inkling-2-Mini), or off. Ling-3.2-Air and Qwen4-35B-A3B:
    // the MTP sidecar file, auto (Strata's default: the engine decides at the start), on or off.
    const sidecar = MTP_SIDECAR.has(kind);
    mtpLabel.textContent = sidecar ? "MTP file" : kind ? "Drafter" : "Draft layer (MTP)";
    // Inkling: plain "Strata's choice" (the longer text does not fit the field); the note below says it is measured.
    const mtpText = { "": kind === "hy4" ? NATIVE_DRAFTER_DEFAULT.hy4 : sidecar ? NATIVE_DRAFTER_DEFAULT[kind] : "Strata's choice", on: "on",
      off: kind ? "off" : "off (saves about 1 GB VRAM, slower)" };
    for (const o of f.mtp.options) { o.textContent = mtpText[o.value]; if (o.value === "on") o.hidden = o.disabled = Boolean(kind) && !sidecar; }
    if (kind && !sidecar && f.mtp.value === "on") f.mtp.value = "";
    mtpExplain.textContent = !kind ? "" : kind === "hy4" ? "DFly2, built into the model file"
      : sidecar ? "a small file in the download that drafts several words per step; the answer stays the same · auto: the engine loads it only where it pays"
      : "DFlash 2, a file Strata downloads with the model (dflash2.safetensors; without it the model runs without a drafter)"
        + " · on only when it is faster on this card (measured once, the first start takes a few minutes longer); off when the layers are split over several NVIDIA cards";
    // Qwen4's DFlash2 (Strata 0.2.29): only where Strata offers it (probe field dflash2, from the installed engine and
    // the card). A saved choice stays selected, with a note, so nothing changes behind the user's back.
    if (f.drafting) {
      const no = kind === "qwen4" && row && row.dflash2 === false;
      for (const o of f.drafting.options) if (o.value === "dflash2") o.disabled = no && f.drafting.value !== "dflash2";
      f.drafting.closest("label").querySelector("i").textContent = !no ? DFLASH2_HINT
        : f.drafting.value === "dflash2" ? "Strata does not offer DFlash2 for this build on this card (NVIDIA RTX 20 and newer only); choose Strata's choice"
        : "Strata offers DFlash2 only on NVIDIA RTX 20 and newer cards";
    }
    // The family's own options: only those of the chosen family are shown and sent (formConfig).
    for (const node of form.querySelectorAll("[data-family-kind]")) node.classList.toggle("hidden", node.dataset.familyKind !== kind);
    const top = maxParallel();
    f.parallel.max = top;
    parallelExplain.textContent = top === 1 ? "this model answers one request at a time"
      : kind === "qwen4" ? `0 = Strata's choice (fit to the card on NVIDIA, 1 on AMD) · up to ${top}; one at a time with Loop on`
      : `0 = fit to the cards · up to ${top}`;
    check(f.parallel);
    // The contexts Strata offers for this model (Hy4-Flash up to 128K, Inkling-2-Mini up to 256K).
    const list = row && Array.isArray(row.contexts) && row.contexts.length ? row.contexts : cat.contexts;
    if (list.length) lists[0].replaceChildren(...list.map((t) => el("option", { value: t % 1024 === 0 ? t / 1024 + "k" : String(t) })));
    if (single) for (const k of Object.keys(roles)) if (roles[k] === "helper") roles[k] = "off";
    renderCards();
  }

  function renderChosen() {
    updateContextInfo();
    syncOwnPath();
    const row = catalogRow({ model: modelInput.value.trim(), family: familyInput.value.trim() });
    const toggle = el("button", { type: "button", onclick: () => { picker.classList.toggle("hidden"); renderPicker(); } },
      picker.classList.contains("hidden") ? (row ? "Change" : "Choose a model") : "Close list");
    if (!cat.rows.length) { chosen.replaceChildren(el("span", { class: "hint" }, "Strata's model list is not available. Type family and version below.")); return; }
    if (!row) {
      chosen.replaceChildren(...[toggle, modelInput.value.trim() ? el("span", { class: "hint" }, "Not in Strata's list. Check family and version below.") : null].filter(Boolean));
      return;
    }
    chosen.replaceChildren(toggle, el("b", {}, `${groupOf(row).title} · ${versionLabel(row)}`), el("span", { class: "mono muted" }, `${row.family} ${row.model}`),
      ...locationInfo(row));
  }

  // Strata 0.2.23: a version it no longer offers is listed only while installed (offered false); it keeps running but
  // cannot be downloaded again. "update" marks an installed file older than the one Strata has now (Inkling-2-Mini:
  // the 0.2.22 SQ-20 or picture reader, inkling_family.has_newer_file), also on a version no longer offered.
  const OLD_VERSION_TEXT = "Strata Supervisor info: Strata no longer offers this version. The files on disk keep working, but they cannot be downloaded again.";
  // Hy4-Flash's GGUF builds (catalog.py manual_download): `strata launch` refuses to download them.
  const MANUAL_TEXT = "Strata Supervisor info: Strata's launch cannot download this version. Download its files by hand into a folder under /models and choose that folder under \"GGUF file\".";
  const UPDATE_TEXT = "Strata Supervisor info: Strata has a newer file for this version (the model file or the picture reader). The file on disk keeps working. Get the newer one on the Models page.";
  function lifecycleBadges(row) {
    // "update available" leads to the Models page, where the old file has the update button (DESIGN.md, section 1)
    const toModels = (e) => { e.stopPropagation(); go("#/models"); };
    return [row.offered === false ? badge("no longer offered", "warn") : null,
      row.update ? el("a", { href: "#/models", title: UPDATE_TEXT, onclick: toModels }, badge("update available", "acc")) : null];
  }

  function locationInfo(row) {
    if (row.installed) return [badge("on disk", "ok"), ...lifecycleBadges(row).filter(Boolean),
      el("span", { class: "hint" }, "in ", el("span", { class: "mono" }, STRATA_MODELS_DIR),
        row.offered === false ? ". " + OLD_VERSION_TEXT : "", row.update ? (row.offered === false ? " " : ". ") + UPDATE_TEXT : "")];
    const dl = downloadGb(row, formConfig());
    const gb = typeof dl === "number" ? `${dl.toFixed(1)} GB` : "size unknown";
    if (row.manual_download) return [badge("manual download", "warn"), el("span", { class: "hint" }, MANUAL_TEXT)];
    return [badge("download", "acc"), el("span", { class: "hint" }, `downloaded at the first load, ${gb}`)];
  }

  function renderPicker() {
    if (picker.classList.contains("hidden")) { renderChosen(); return; }
    const current = catalogRow({ model: modelInput.value.trim(), family: familyInput.value.trim() });
    const settings = formConfig();
    const fitBadge = { ok: "ok", slow: "warn", no: "bad" };
    const legend = status && status.limits && status.limits.ram_bytes ? el("div", { class: "legend" },
      badge("fits", "ok"), "on the cards and in RAM", badge("SSD reads", "warn"), "only with RAM budget or from the model files, slower",
      badge("too big", "bad"), "for this container", el("span", { class: "hint" }, "· with the cards and context chosen below")) : null;
    picker.replaceChildren(...[legend].filter(Boolean), ...catalogGroups().flatMap((g) => [
      el("div", { class: "group" }, g.title),
      ...g.rows.map((row) => [row, fitOf({ ...settings, model: row.model, family: row.family || "" })]).map(([row, fit]) => el("div", {
          class: "item" + (row === current ? " on" : "") + (fit ? " fit-" + fit.level : ""), onclick: () => pick(row),
          title: [fit ? fit.text : "", row.offered === false ? OLD_VERSION_TEXT : "", row.update ? UPDATE_TEXT : ""].filter(Boolean).join("\n") || null },
        el("div", { class: "grow" }, el("div", {}, el("b", {}, versionLabel(row)), " ", el("span", { class: "mono muted small" }, `${row.family} ${row.model}`)),
          row.about ? el("div", { class: "about" }, row.about) : null),
        row.experimental ? badge("experimental", "warn") : null,
        readsPictures(row) ? badge("pictures") : null,
        typeof downloadGb(row, settings) === "number" ? badge(`${downloadGb(row, settings).toFixed(1)} GB`, "plain") : null,
        row.installed ? badge("on disk", "ok") : null,
        !row.installed && row.manual_download ? el("span", { title: MANUAL_TEXT }, badge("manual download", "warn")) : null,
        ...lifecycleBadges(row),
        fit ? badge(fit.label, fitBadge[fit.level]) : null)),
    ]));
    renderChosen();
  }

  function pick(row) {
    setModel(row.family || "", row.model);
    if (!entry && (!nameInput.value || nameInput.value === autoName)) {
      autoName = suggestName(row, f.context.value.trim());
      nameInput.value = autoName;
    }
    picker.classList.add("hidden");
    renderChosen();
    updateEstimates();
  }

  // ---- section 3 behaviour

  function renderCards() {
    const gpus = status ? status.gpus : [];
    const current = rolesText();
    const options = [["auto", "Strata's choice"], ...gpus.map((g) => [`only-${g.index}`, `Only ${g.index}`, g.name])];
    if (gpus.length > 1 && !oneCard) options.push(["split", "Split over all cards"]);
    const onlyText = (i) => gpus.map((x) => `${x.index}=${x.index === i ? "main" : "off"}`).join(",");
    const chosenQuick = autoRoles ? "auto" : gpus.length > 1 && current === defaultRoles() ? "split"
      : (gpus.find((g) => current === onlyText(g.index)) ? `only-${gpus.find((g) => current === onlyText(g.index)).index}` : "");
    quick.replaceChildren(gpus.length ? chips(options, chosenQuick, (id) => {
      autoRoles = id === "auto";
      roles = autoRoles ? {} : parseRoles(id === "split" ? defaultRoles() : onlyText(Number(id.slice(5))));
      renderCards();
    }) : el("span"));
    gpuTiles.classList.remove("invalid");
    gpuTiles.replaceChildren(...gpus.map((g) => {
      const role = autoRoles ? null : roles[g.index] || "off";  // null: Strata's choice, no role shown
      return el("div", { class: "tile" + (role && role !== "off" ? " on" : "") },
        el("div", { class: "h" }, el("span", { class: "idx" }, String(g.index)), el("span", {}, g.name)),
        el("div", { class: "hint" }, g.vram_total_mib ? `${(g.vram_total_mib / 1024).toFixed(0)} GiB VRAM` : "VRAM unknown"),
        el("div", { class: "roles" }, ...["main", "helper", "off"].map((r) => oneCard && r === "helper"
          ? el("a", { class: "chip disabled", title: "This model runs on the main card only." }, r)
          : el("a", { class: "chip" + (r === role ? " on" : ""), role: "button", onclick: () => setRole(g.index, r) }, r))));
    }));
    cardsNote.textContent = autoRoles
      ? "Strata's choice: Strata picks the cards and their roles when the model loads. Pick a role on a card to set them yourself."
      : MTP_SIDECAR.has(native)
        ? "This model runs on one card only, the main one: Strata plans it for one card and keeps whatever does not fit there in RAM (or on the SSD). The other cards stay off."
        : "This model runs on one card only, the main one. The other cards stay off; as helpers they would take the main card's place, because its engine uses the first card it sees. "
        + "Strata can use a second NVIDIA card for more experts (--peer-device), but in Strata 0.2.22 it then computes on the helper card and leaves the main card as the extra store, so this UI keeps this model on one card until Strata fixes that.";
    cardsNote.classList.toggle("hidden", !autoRoles && (!oneCard || gpus.length < 2));
    // Hy4-Flash and Inkling-2-Mini use only so many cards; Strata drops the last ones, and the main card is last.
    const inUse = gpus.filter((g) => (roles[g.index] || "off") !== "off").length;
    const limit = nativeCardLimit(native, status && status.checks.backend);
    cardLimitWarn.textContent = `Strata uses at most ${limit} cards for this model on this backend. Set the others to Off, or the main card may be left out.`;
    cardLimitWarn.classList.toggle("hidden", inUse <= limit);
    updateReserveLabels();
    updateEstimates();
  }

  function setRole(index, role) {
    if (autoRoles) {  // from Strata's choice to own roles: start from the usual default, then apply the pick
      autoRoles = false;
      roles = parseRoles(defaultRoles());
      if (oneCard) for (const k of Object.keys(roles)) if (roles[k] === "helper") roles[k] = "off";
    }
    if (role === "main") for (const k of Object.keys(roles)) if (roles[k] === "main") roles[k] = oneCard ? "off" : "helper";
    roles[index] = role;
    renderCards();
  }

  function rolesText() {
    if (autoRoles) return "";
    const gpus = status ? status.gpus : [];
    return gpus.map((g) => `${g.index}=${roles[g.index] || "off"}`).join(",");
  }

  function updateReserveLabels() {
    const order = engineOrder(rolesText());
    const nm = (g) => `card ${g.index} (${g.name})`;
    reserveFirst.textContent = order.length ? `VRAM reserve, ${nm(order[0])}` : "VRAM reserve, first card";
    reserveLater.textContent = order.length > 1 ? `VRAM reserve, ${order.slice(1).map(nm).join(", ")}` : "VRAM reserve, later cards (none with these roles)";
  }

  // ---- section 4 behaviour

  function renderRam(selected) {
    const avail = limits.ram_bytes ? el("p", { class: "seg", style: "gap:6px;align-items:center" }, "Available:",
      badge(`${Math.floor(limits.ram_bytes / GIB)} GiB RAM`, "plain"), badge(`${Math.floor((limits.swap_bytes || 0) / GIB)} GiB swap`, "plain")) : null;
    if (avail) avail.title = `RAM from the ${limits.ram_from === "container" ? "container limit" : "host"}, swap from the ${limits.swap_from === "container" ? "container limit" : "host"}`;
    ramTiles.replaceChildren(...RAM_MODES.map((m) => {
      const radio = el("input", { type: "radio", name: "ram_mode", value: m.id, checked: m.id === selected, onchange: () => renderRam(m.id) });
      return el("label", { class: "tile" + (m.id === selected ? " on" : "") }, radio,
        el("div", { class: "h" }, el("span", { class: "radio" }), m.title,
          m.id === "budget" ? el("span", { class: "seg", style: "gap:6px;align-items:center" }, budgetInput, "GiB") : null,
          el("span", { class: "grow" }), el("span", { class: "badge", "data-est": m.id }), m.slow ? badge("can be slower", "warn") : null),
        el("p", {}, m.text),
        m.id === "budget" ? avail : null);
    }));
    updateEstimates();
  }

  function updateEstimates() {
    const c = formConfig();
    c.ram_budget_gib = Number(budgetInput.value || 0); // show the budget even while another mode is picked
    const est = ramEstimates(c);
    for (const node of ramTiles.querySelectorAll("[data-est]")) {
      const text = est ? est[node.dataset.est] : (node.dataset.est === "normal" ? "size unknown" : "");
      node.textContent = text;
      node.classList.toggle("hidden", !text);
    }
    if (!picker.classList.contains("hidden")) renderPicker();
  }

  // ---- save, plan, delete

  function formConfig() {
    const num = (v) => (v === "" ? null : Number(v));
    const mode = form.querySelector("input[name=ram_mode]:checked");
    return {
      model: modelInput.value.trim(), family: familyInput.value.trim(), model_path: source === "gguf" ? pathInput.value.trim() : "",
      context: f.context.value.trim(), kv: f.kv.value,
      vision: native && (f.vision.value === "gpu" || f.vision.value === "cpu") ? "on" : f.vision.value,
      mtp: native && !MTP_SIDECAR.has(native) && f.mtp.value === "on" ? "" : f.mtp.value,
      parallel: Number(f.parallel.value || 0), gpu_roles: status && status.gpus.length ? rolesText() : "",
      ram_mode: mode && !ownMode ? mode.value : "normal",
      ram_budget_gib: mode && !ownMode && mode.value === "budget" ? Number(budgetInput.value || 0) : 0,
      vram_reserve_mib: ownMode ? null : num(f.vram_reserve_mib.value), vram_reserve_later_mib: ownMode ? null : num(f.vram_reserve_later_mib.value),
      extra_set: f.extra_set.value.split("\n").map((x) => x.trim()).filter(Boolean), notes: f.notes.value,
      // the options of the chosen family; every other family's stay empty (model_config refuses them)
      ...Object.fromEntries(Object.entries(FAMILY_OPTIONS).flatMap(([kind, opts]) => opts.map((o) => {
        const raw = kind === native ? f[o.name].value.trim() : "";
        return [o.name, o.number ? Number(raw || 0) : raw];
      }))),
    };
  }

  /** All checks before Save or Plan. The first wrong field is reported with the field, so it can be marked. */
  function checkForm() {
    const c = formConfig();
    for (const node of rules.keys()) {
      if (node === budgetInput && c.ram_mode !== "budget") { markField(node, ""); continue; }
      const why = check(node, true);
      if (why) throw Object.assign(new Error(why), { field: node });
    }
    gpuTiles.classList.remove("invalid");
    return [nameInput.value.trim(), c];
  }

  async function save(event) {
    event.preventDefault();
    try {
      const [target, c] = checkForm();
      if (!entry && models.configs.some((x) => x.name === target)) throw Object.assign(new Error(`Settings named ${target} already exist.`), { field: nameInput });
      await api(`/api/models/${target}`, c);
      err.textContent = "";
      await refreshModels();
      go(`#/configs/${target}`);
    } catch (e) { showError(e); }
  }

  async function plan() {
    planBtn.disabled = true;
    try {
      const [target, c] = checkForm();
      err.textContent = "";
      planCard.classList.remove("hidden");
      planBox.replaceChildren(el("span", { class: "muted" }, "Asking Strata…"));
      renderPlan(planBox, await api(`/api/models/${target}/plan`, { config: c }));
      planCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (e) { showError(e); }
    finally { planBtn.disabled = false; }
  }

  form.addEventListener("submit", save);
  nameInput.addEventListener("input", () => { autoName = ""; });
  familyInput.addEventListener("input", () => { if (useLists) fillVersions(modelInput.value); });
  for (const n of [modelInput, familyInput]) n.addEventListener("input", () => { renderChosen(); updateEstimates(); });
  f.context.addEventListener("input", updateContextInfo);
  pathInput.addEventListener("change", pickFolder);
  if (f.drafting) f.drafting.addEventListener("change", syncOwnPath);
  fillFolders("loading");
  fillFamilies(cfg.family);
  fillVersions(cfg.model);
  // The KV cache per session depends on context, format and parallel requests; the draft layer takes VRAM too.
  for (const n of ["vram_reserve_mib", "vram_reserve_later_mib", "context", "kv", "parallel", "mtp"]) f[n].addEventListener("input", updateEstimates);
  f.kv.addEventListener("input", () => { kvWanted = f.kv.value; });
  budgetInput.addEventListener("input", updateEstimates);
  renderSource();
  renderRam(cfg.ram_mode);
  renderCards();
  if (!entry && source === "prepared" && !cfg.model && cat.rows.length) { picker.classList.remove("hidden"); renderPicker(); }
  return null;
}

function newModelPage() {
  setCrumb({ text: "Model configs", href: "#/configs" }, { text: "New config" });
  const body = el("div", { class: "stack" });
  $("view").replaceChildren(body);
  settingsForm(body, "", null);
  return null;
}

function parseRoles(text) {
  const roles = {};
  for (const part of (text || "").split(",")) {
    const [i, r] = part.split("=").map((x) => (x || "").trim());
    if (i !== "" && r) roles[i] = r;
  }
  return roles;
}

function defaultRoles() {
  // Without Strata's speed rule: the card with the most VRAM is main, the others helpers (IMPLEMENTATION.md, 6).
  const sorted = [...status.gpus].sort((a, b) => (b.vram_total_mib || 0) - (a.vram_total_mib || 0));
  const roles = Object.fromEntries(sorted.map((g, i) => [g.index, i === 0 ? "main" : "helper"]));
  return status.gpus.map((g) => `${g.index}=${roles[g.index]}`).join(",");
}

/** The roles an estimate assumes. For Strata's choice (no roles saved) the usual default: biggest card main, others helpers. */
function estimateRoles(rolesText) {
  return rolesText || (status && status.gpus.length ? defaultRoles() : "");
}

function engineOrder(rolesText) {
  // Strata passes the helpers first and the main card last (IMPLEMENTATION.md, 6, "How the desktop app does it").
  const roles = parseRoles(rolesText);
  const byIndex = Object.fromEntries((status ? status.gpus : []).map((g) => [String(g.index), g]));
  const pick = (role) => Object.keys(roles).filter((i) => roles[i] === role).map((i) => byIndex[i]).filter(Boolean);
  return [...pick("helper"), ...pick("main")];
}

function contextTokens(text) {
  const m = /^(\d+)([km]?)$/i.exec(String(text || "").trim());
  if (!m) return 32768;
  return Number(m[1]) * ({ k: 1024, m: 1048576 }[m[2].toLowerCase()] || 1);
}

function sessionGib(cfg) {
  const bytes = KV_BYTES[cfg.kv] || KV_BYTES.int8;
  return (121 + contextTokens(cfg.context) * 13 * bytes * 1.054 / 2 ** 20) / 1024;
}

/** Other programs' VRAM on a card: measured now when nothing is loaded, else the last value seen while idle. */
function othersMib(g) {
  return !(status && status.model.active) ? (g.vram_used_mib || 0) : (idleVramUsed[g.index] || 0);
}

/**
 * Qwen3.6-35B-A3B and other families with an engine path of their own (Strata's strata_control/own_path_fit.py and
 * setup.py, install_own_path, v0.2.17): one card only, the main one. The card holds a fixed part (dense weights,
 * buffers, staging) and the context cache of each session; the experts get what is left. When they do not all fit,
 * the engine keeps a copy of every expert in RAM (its "hybrid" mode). No RAM modes, no VRAM reserve, no KV format.
 */
function ownPathEstimate(cfg, row, experts) {
  const fit = row.context_fit || {};
  const roles = parseRoles(estimateRoles(cfg.gpu_roles));
  const main = (status ? status.gpus : []).find((g) => roles[g.index] === "main");
  // Parallel 0: Strata fits the sessions to the card; it started 3 on the RX 7900 XTX at 32K (2026-11-20), as for Flash-Next.
  const sessions = cfg.parallel || EST.sessions;
  const full = fit.bytes_per_token || 0;
  const share = Q36_KV_SHARE[cfg.kv] || 1;
  const perToken = full > Q36_PROMPT_COPY_BYTES ? (full - Q36_PROMPT_COPY_BYTES) * share + Q36_PROMPT_COPY_BYTES : full;
  const cacheGib = (contextTokens(cfg.context) * perToken) / GIB;
  const extraStateGib = (sessions - 1) * OWN_PATH_STATE_GIB;
  let onCards = 0;
  if (main && typeof fit.fixed_gb === "number") {
    const card = ((main.vram_total_mib || 0) - othersMib(main)) / 1024;
    onCards = Math.min(experts, Math.max(0, card - fit.fixed_gb - sessions * cacheGib - extraStateGib));
  }
  const inRam = onCards >= experts ? 0 : experts;
  const ramExperts = Object.fromEntries(RAM_MODES.map((m) => [m.id, inRam]));
  // No conversation cache in RAM: that is Flash-Next's engine (generate.cpp); strata-q36 has none (measured 2026-11-20:
  // UD-Q4_K_XL held 19.2 GiB in the container with 18.75 GiB of experts pinned).
  return { experts, onCards, ramExperts, conversation: 0, base: EST.baseGib, ownPath: true,
    cardCacheGib: sessions * cacheGib, total: () => inRam + EST.baseGib };
}

/**
 * Hy4-Flash and Inkling-2-Mini: Strata's own placement for this computer (strata_mcp.py, model_table: hy4_fit.place and
 * inkling_fit.place), at the family's default context and with pictures on. It does not follow this form's cards or
 * context: the rules have many cases (unified memory, rank cuts, the engine's own plan beyond 20K), so they are not
 * copied here. null when Strata gave no placement (it needs to know the RAM).
 */
function nativeEstimate(row) {
  const fit = row.native_fit || {};
  const p = fit.placement;
  if (!p || typeof p.vram_gb !== "number") return null;
  const n = typeof fit.context === "number" ? fit.context : null;
  // Qwen4-35B-A3B (strata_mcp.py qwen4_fit_row): what the whole build needs on the card and in RAM, in GiB, and a
  // mode word ("drive": part is read from the SSD). The others: where the experts go, in GB.
  const scale = row.native === "qwen4" ? 1 : GB_PER_GIB;
  return { native: row.native, onCards: p.vram_gb / scale, inRam: (p.ram_gb || 0) / scale, ssd: (p.ssd_gb || 0) / scale,
    wholeModel: row.native === "qwen4", ssdMode: ["cross_tier_ssd", "drive"].includes(fit.mode),
    mode: fit.mode || "", contextText: n ? (n % 1024 === 0 ? `${n / 1024}K` : String(n)) : "its default" };
}

/**
 * The most RAM the conversation cache (parked conversations) can take, in GiB. The engine sizes it itself from the free
 * RAM after the load, at most 8 GiB. Since Strata v0.2.22 (#7044, strata_control/conversation_cache_size.py) Control
 * passes a bigger one on a PC with a lot of RAM: 40 % of the free RAM left after the model, at most a quarter of the
 * RAM (inside a container its limit) and 128 GiB, and only when that is above 8 GiB. So the cap is a quarter of the
 * RAM, never below the engine's own 8 GiB. Not for Hy4-Flash and Inkling-2-Mini (their engines are left out there).
 */
function conversationCapGib() {
  const ram = status && status.limits && status.limits.ram_bytes;
  return ram ? Math.max(EST.conversationGib, Math.min(ram / GIB / 4, 128)) : EST.conversationGib;
}

/** Where the experts of these settings would go, in GiB. null when the version is not in Strata's list. */
function memoryEstimate(cfg) {
  const row = catalogRow(cfg);
  if (nativeKind(row)) return nativeEstimate(row);
  let experts = null;
  if (row && typeof row.experts_gb === "number" && row.experts_gb > 0) experts = row.experts_gb;
  else if (row && typeof row.memory_gb === "number" && row.memory_gb > 1) experts = row.memory_gb - 1;
  if (experts === null) return null;
  if (isOwnPath(row)) return ownPathEstimate(cfg, row, experts);
  const cards = engineOrder(estimateRoles(cfg.gpu_roles));
  let free = 0;
  cards.forEach((g, i) => {
    const others = othersMib(g);
    const reserve = (i === 0 ? cfg.vram_reserve_mib : cfg.vram_reserve_later_mib) ?? EST.reserveMib;
    free += Math.max(0, ((g.vram_total_mib || 0) - others - reserve) / 1024 - EST.afterCacheGib);
  });
  const sessions = (cfg.parallel || EST.sessions) * sessionGib(cfg);
  const mtp = cfg.mtp === "off" ? 0 : EST.mtpGib;
  const onCards = cards.length ? Math.min(experts, Math.max(0, free - EST.denseGib - sessions - mtp)) : 0;
  const ramExperts = {
    "normal": experts,
    "resident-experts": Math.min(experts, Math.max(0, experts - onCards * (1 - EST.lendShare))),
    "budget": Math.min((cfg.ram_budget_gib || 0), experts),
    "mmap-experts": 0,
  };
  const conversation = conversationCapGib();
  return { experts, onCards, ramExperts, conversation, base: EST.baseGib,
    total: (mode) => ramExperts[mode] + conversation + EST.baseGib };
}

const gib = (x) => `${x.toFixed(1)} GiB`;

// Strata page-locks the RAM copy only with this much RAM to spare (AMD_HIP_PERFORMANCE.md: "uses 4 GiB of headroom").
const PIN_HEADROOM_GIB = 4;

/**
 * Does a model fit this container with these settings (cards, context, reserve)? Measured against what the
 * container may use: its memory limit and swap limit, the host's values only when the container has no limit.
 *   ok:   the experts fit on the cards and in RAM ("Only what no card holds"), nothing is read from the SSD
 *   slow: runs only with "RAM budget" or "From the model files", so part of the experts is read from the SSD
 *   no:   the experts that do not fit on the cards are more than the container's RAM and swap together
 * null when the version or the container's RAM is unknown.
 */
function fitOf(cfg) {
  const limits = (status && status.limits) || {};
  if (!limits.ram_bytes) return null;
  const est = memoryEstimate({ ...cfg, ram_mode: "resident-experts" });
  if (!est) return null;
  const ram = limits.ram_bytes / GIB, swap = (limits.swap_bytes || 0) / GIB;
  const where = `${limits.ram_from === "container" ? "container limit" : "host, no container limit"}`;
  if (est.native) {
    // Strata's verdict (hy4_fit.mode / inkling_fit.mode): nothing, a little or much read from the SSD.
    const text = est.wholeModel
      ? `Strata's plan at ${est.contextText}: ${gib(est.onCards)} on the card, ${gib(est.inRam)} in RAM${est.ssdMode ? ", part read from the SSD" : ""}; RAM ${gib(ram)} (${where}).`
      : `Strata's placement at ${est.contextText}: ${gib(est.onCards)} of experts on the card, ${gib(est.inRam)} in RAM, `
      + `${gib(est.ssd)} read from the SSD; RAM ${gib(ram)} (${where}).`;
    if (est.inRam > ram) return { level: "slow", label: "SSD reads", text: text + " Strata counted more RAM than this container has, so more is read from the SSD." };
    return est.ssdMode ? { level: "slow", label: "SSD reads", text } : { level: "ok", label: "fits", text };
  }
  if (est.ownPath) {
    // No SSD mode on this engine path: the experts that no card holds must fit in RAM (page-locked, swap does not help).
    const inRam = est.ramExperts.normal;
    const need = inRam + est.base + (inRam ? PIN_HEADROOM_GIB : 0);
    const text = inRam
      ? `About ${gib(need)} RAM needed: every expert is kept in RAM (${gib(inRam)}) because not all fit on the main card, engine ${gib(est.base)}, ${PIN_HEADROOM_GIB} GiB headroom; RAM ${gib(ram)} (${where}).`
      : `Every expert fits on the main card (${gib(est.onCards)}); about ${gib(need)} RAM for the engine; RAM ${gib(ram)} (${where}).`;
    return need <= ram ? { level: "ok", label: "fits", text } : { level: "no", label: "too big", text };
  }
  const need = est.ramExperts["resident-experts"] + est.base + PIN_HEADROOM_GIB;
  const text = `About ${gib(need)} RAM needed without SSD reads (experts ${gib(est.ramExperts["resident-experts"])}, engine ${gib(est.base)}, `
    + `${PIN_HEADROOM_GIB} GiB headroom); RAM ${gib(ram)} (${where}), swap ${gib(swap)}.`;
  if (need <= ram) return { level: "ok", label: "fits", text };
  if (est.experts - est.onCards > ram + swap) return { level: "no", label: "too big", text };
  return { level: "slow", label: "SSD reads", text };
}

/** Badge text per RAM mode for the form's tiles. */
function ramEstimates(cfg) {
  const est = memoryEstimate(cfg);
  if (!est || est.native) return null;  // the native families have no RAM modes
  const out = {};
  for (const m of RAM_MODES) out[m.id] = m.id === "mmap-experts" ? `≈ ${gib(est.total(m.id))} RAM + file cache` : `≈ ${gib(est.total(m.id))} RAM`;
  return out;
}

// ---- page: models (the files on disk: Strata's downloads and the own GGUF folders)

function modelFilesPage() {
  setCrumb({ text: "Models" });
  const box = el("div", { class: "stack" });
  $("view").replaceChildren(box);
  let data = null;
  let error = null;
  let wasRunning = false;
  const openShared = new Set();  // folders whose shared files are unfolded, kept across the 2 s refresh

  async function load() {
    try { data = await api("/api/model-files"); error = null; } catch (e) { error = e.message; }
    render();
    // While Strata's setup downloads a newer file, read the page again every 2 s; when it ends, the model list too.
    const running = Boolean(data && data.update_run && data.update_run.running);
    if (running) setTimeout(() => { if (view === self) load(); }, 2000);
    else if (wasRunning) await refreshModels();
    wasRunning = running;
  }

  // "Strata info: text" as two lines: who says it, bold, then the text (core/messages.py prefixes).
  function taggedBlock(text) {
    const m = /^(Strata(?: Supervisor)? (?:info|error):)\s*(.*)$/s.exec(text || "");
    return m ? el("div", {}, el("b", {}, m[1]), el("div", {}, m[2])) : el("div", {}, text);
  }

  async function update(entry) {
    const u = entry.update;
    if (!confirm(`${u.strata}\n\n${u.supervisor}\n\nRun Strata's setup for ${u.family} ${u.model} now? It downloads the newer file; ${entry.name} stays until you delete it.`)) return;
    try { await api("/api/model-files/update", { path: entry.path }); await load(); } catch (e) { alert(e.message); }
  }

  async function remove(entry, list) {
    const pack = entry.pack ? ` and its prepared data ${entry.pack} (${gib((entry.pack_bytes || 0) / GIB)})` : "";
    const what = entry.kind === "link" ? `the link ${entry.path} (the files it points to stay)` : `${entry.path} (${gib(entry.size_bytes / GIB)})${pack}`;
    const configs = (models ? models.configs : []).filter((c) => c.config && usesEntry(c.config, entry, list)).map((c) => c.name);
    const note = configs.length ? `\n\nUsed by: ${configs.join(", ")}. ${list === "strata" ? "Strata downloads it again at their next load." : "Their next load fails until the folder is back."}` : "";
    if (!confirm(`Delete ${what}?\n\nThis cannot be undone.${note}`)) return;
    try {
      const r = await api("/api/model-files/delete", { path: entry.path });
      await refreshModels();
      await load();
      if (r.freed_bytes) $("banners").append(el("div", { class: "banner note" }, `Deleted ${r.deleted}, ${gib(r.freed_bytes / GIB)} freed.`));
    } catch (e) { alert(e.message); }
  }

  function usesEntry(cfg, entry, list) {
    if (entry.kind === "partial") return false;  // a download that has not finished is used by nothing yet
    if (list === "own") return cfg.model_path === entry.path;
    const row = catalogRow(cfg);
    if (cfg.model_path || !row) return false;
    if (nativeKind(row) && Array.isArray(row.files)) {
      // One folder per family, listed file by file ("hy4-flash/Hy4-Flash-SQ-64.strata"); Hy4-Flash's Engram file is shared.
      const [folder, file] = entry.name.split("/");
      if (!folder || !file || folder.toLowerCase() !== String(row.folder || "").toLowerCase()) return false;
      const wanted = (name) => cfg.vision !== "off" || !/vision/i.test(name);
      // Qwen4-35B-A3B (qwen4_family.files_of): the PLE table is Q4 or Q8_0 (Strata picks Q8_0 itself when the RAM holds
      // it), and the Loop file is there only with Loop on.
      // Its GGUF builds (Unsloth's UD-*, ISTA-DASLab's GSQ-RCO-*): setup makes files beside the download, named by
      // Strata (probe field gguf_made): the build's trunk view, the expert profile and the draft layer folder
      // (mtp-rt/ for the Unsloth builds, mtp-rt-blk40/ for the GSQ-RCO builds, Strata 0.2.29).
      const made = row.native === "qwen4" ? row.gguf_made : null;
      if (made) {
        if (file === made.trunk || file === made.profile) return true;
        if (file === made.mtp_rt) return cfg.mtp !== "off";
      }
      if (row.native === "qwen4" && !made) {
        if (/-PLE-Q8_0\.gguf$/.test(file)) return cfg.ple !== "q4";
        if (/-PLE-Q4\.gguf$/.test(file)) return cfg.ple !== "q8";
        if (/-Loop\.safetensors$/.test(file)) return cfg.loop === "on";
      }
      if (row.files.some((x) => x.name === file && wanted(x.name))) return true;
      // A name an older Strata wrote (Inkling-2-Mini 0.2.22: picture reader, SQ-20): Strata still runs it, but only
      // while the file of the current name is not there (inkling_family.VISION_FILES, model_file_in).
      if (!(row.old_files || []).includes(file) || !wanted(file)) return false;
      const onDisk = new Set((data ? data.strata : []).filter((e) => e.kind !== "partial").map((e) => e.name));
      const sameRole = (name) => /vision/i.test(name) === /vision/i.test(file) && !/^dflash2\./.test(name);
      return !row.files.some((x) => sameRole(x.name) && onDisk.has(`${folder}/${x.name}`));
    }
    return String(row.folder || "").toLowerCase() === entry.name.toLowerCase();
  }

  // Drafter files Strata no longer uses (Inkling-2-Mini 0.2.23: DSpark and mtp.safetensors gave way to DFlash 2).
  function retiredFile(entry) {
    const [folder, file] = entry.name.split("/");
    return Boolean(file) && (models ? models.catalog.rows : []).some((r) =>
      String(r.folder || "").toLowerCase() === folder.toLowerCase() && (r.retired_files || []).includes(file));
  }

  function rows(entries, list, emptyText) {
    if (!entries.length) return [el("div", { class: "empty" }, emptyText)];
    const busy = status && (status.model.active || status.model.busy || status.model.launch_running);
    const readOnly = list === "own" && data && !data.own_writable;
    return entries.map((e) => {
      const used = (models ? models.configs : []).filter((c) => c.config && usesEntry(c.config, e, list)).map((c) => c.name);
      const blocked = busy ? "Unload the model first." : readOnly ? `${data.own_dir} is mounted read-only.` : "";
      const updateBlocked = data.update_run && data.update_run.running ? "Strata's setup is updating model files." : "";
      const updatingThis = Boolean(updateBlocked) && data.update_run.label === e.name;
      return el("div", { class: "row", style: "cursor:default" },
        el("div", { class: "grow" },
          el("div", { class: "title mono" }, e.name),
          el("div", { class: "sub mono" }, e.path, e.kind === "link" ? ` → ${e.link_target}` : "", e.pack ? ` + ${e.pack}` : ""),
          // A file an older Strata wrote that a build still uses: Strata's own words, then what the button does.
          e.update ? el("div", { class: "info-box" }, ...[e.update.strata, e.update.supervisor].map(taggedBlock)) : null),
        used.length ? badge(`used by ${used.join(", ")}`, "acc plain") : null,
        !used.length && list === "strata" && retiredFile(e) ? badge("old drafter, not used since Strata 0.2.23", "warn") : null,
        e.kind === "partial" ? badge("download not finished", "warn") : null,
        e.hard_linked ? badge("hard-linked", "warn") : null,
        e.kind === "link" ? badge("link", "warn") : null,
        badge(gib((e.size_bytes + (e.pack_bytes || 0)) / GIB), "plain"),
        e.update && updatingThis ? el("button", { class: "icon ok updating", title: "Updating: Strata's setup is downloading the newer file", disabled: true },
          el("span", { class: "spin" }, icon("busy")))
        : e.update ? el("button", { class: "icon ok", title: blocked || updateBlocked || "Update: download the newer file",
          disabled: Boolean(blocked || updateBlocked), onclick: () => update(e) }, icon("download")) : null,
        el("button", { class: "icon danger", title: blocked || updateBlocked || "Delete", disabled: Boolean(blocked || updateBlocked), onclick: () => remove(e, list) }, icon("trash")));
    });
  }

  // Families with an engine of their own keep every build in one folder (inkling-2-mini/, hy4-flash/). There the page
  // shows one row per build (its own file: the one with the version in its name, also under an older name) and one
  // folded row with the files the builds share (picture reader, drafter, Engram file, tokenizer, old files), each of
  // those with its own actions as before (user, 2026-12-04). Other folders and loose files stay one row each.
  function strataRows() {
    const entries = data.strata;
    const rowsOf = (models ? models.catalog.rows : []).filter((r) => nativeKind(r));
    const out = [];
    const done = new Set();
    const folders = [...new Set(entries.filter((e) => e.name.includes("/")).map((e) => e.name.split("/")[0]))];
    for (const folder of folders) {
      const inFolder = entries.filter((e) => e.name.split("/")[0] === folder);
      const builds = rowsOf.filter((r) => String(r.folder || "").toLowerCase() === folder.toLowerCase());
      if (!builds.length) continue;
      // A file more than one build downloads is shared, even with a build's name in it: Qwen4's Unsloth GGUF builds
      // all use the shard "…-UD-Q4_K_XL-00002-of-00002.gguf" (qwen4_family.gguf_files_of), so it must not become the
      // UD-Q4_K_XL row (shown though that build is not there, and its delete would break the others).
      const listedBy = new Map();
      for (const row of builds) {
        for (const n of new Set([...(row.files || []).map((x) => x.name), ...(row.old_files || [])])) listedBy.set(n, (listedBy.get(n) || 0) + 1);
      }
      for (const row of builds) {
        const names = [...(row.files || []).map((x) => x.name), ...(row.old_files || [])]
          .filter((n) => n.includes(row.model) && listedBy.get(n) === 1);
        // Qwen4-35B-A3B's GGUF builds: setup makes the build's trunk view beside the download (trunk40.gguf for
        // UD-Q4_K_XL, trunk40-<build>.gguf for the others), so it goes with the build; the expert profile and the
        // draft layer folder are used by several builds and stay shared.
        if (row.native === "qwen4" && row.gguf_made) names.push(row.gguf_made.trunk);
        const own = inFolder.filter((e) => !done.has(e) && names.includes(e.name.split("/")[1]));
        if (!own.length) continue;
        own.forEach((e) => done.add(e));
        out.push(buildRow(row, own));
      }
      const shared = inFolder.filter((e) => !done.has(e));
      shared.forEach((e) => done.add(e));
      if (shared.length) out.push(sharedRow(folder, builds[0], shared));
    }
    const rest = entries.filter((e) => !done.has(e));
    return [...out, ...(rest.length || !out.length ? rows(rest, "strata", "Strata has not downloaded a model yet.") : [])];
  }

  function blockedText() {
    const busy = status && (status.model.active || status.model.busy || status.model.launch_running);
    return busy ? "Unload the model first." : data.update_run && data.update_run.running ? "Strata's setup is updating model files." : "";
  }

  function buildRow(row, own) {
    const used = (models ? models.configs : []).filter((c) => c.config && !c.config.model_path && catalogRow(c.config) === row).map((c) => c.name);
    const bytes = own.reduce((n, e) => n + e.size_bytes, 0);
    const partial = own.some((e) => e.kind === "partial");
    const upd = own.find((e) => e.update);
    const updatingThis = upd && data.update_run && data.update_run.running && data.update_run.label === upd.name;
    const blocked = blockedText();
    return el("div", { class: "row", style: "cursor:default" },
      el("div", { class: "grow" },
        el("div", { class: "title" }, `${groupOf(row).title} · ${versionLabel(row)}`),
        el("div", { class: "sub mono" }, own.map((e) => e.name.split("/")[1]).join(", ")),
        upd ? el("div", { class: "info-box" }, ...[upd.update.strata, upd.update.supervisor].map(taggedBlock)) : null),
      partial ? badge("download not finished", "warn") : null,
      !row.offered ? badge("no longer offered by Strata", "warn") : null,
      used.length ? badge(`used by ${used.join(", ")}`, "acc plain") : null,
      badge(gib(bytes / GIB), "plain"),
      updatingThis ? el("button", { class: "icon ok updating", title: "Updating: Strata's setup is downloading the newer file", disabled: true },
        el("span", { class: "spin" }, icon("busy")))
      : upd ? el("button", { class: "icon ok", title: blocked || "Update: download the newer file", disabled: Boolean(blocked), onclick: () => update(upd) }, icon("download")) : null,
      el("button", { class: "icon danger", title: blocked || "Delete this build's files", disabled: Boolean(blocked),
        onclick: () => removeBuild(row, own, used) }, icon("trash")));
  }

  function sharedRow(folder, row, shared) {
    const used = [...new Set((models ? models.configs : []).filter((c) => c.config && shared.some((e) => usesEntry(c.config, e, "strata"))).map((c) => c.name))];
    const bytes = shared.reduce((n, e) => n + e.size_bytes, 0);
    const flags = [
      shared.some((e) => e.update) ? badge("update available", "ok") : null,
      shared.some((e) => e.kind === "partial") ? badge("download not finished", "warn") : null,
      shared.some((e) => retiredFile(e)) ? badge("has old files", "warn") : null];
    const d = el("details", { class: "group" },
      el("summary", {},
        el("span", { class: "caret" }, icon("caret")),
        el("div", { class: "grow" },
          el("div", { class: "title" }, `${groupOf(row).title} · shared files`),
          el("div", { class: "sub mono" }, `${folder}/ · ${shared.length} file${shared.length === 1 ? "" : "s"} the builds share`)),
        ...flags,
        used.length ? badge(`used by ${used.join(", ")}`, "acc plain") : null,
        badge(gib(bytes / GIB), "plain")),
      el("div", { class: "rows" }, ...rows(shared, "strata", "")));
    d.open = openShared.has(folder);
    d.addEventListener("toggle", () => { if (d.open) openShared.add(folder); else openShared.delete(folder); });
    return d;
  }

  async function removeBuild(row, own, used) {
    const list = own.map((e) => `${e.path} (${gib(e.size_bytes / GIB)})`).join("\n");
    const note = used.length ? `\n\nUsed by: ${used.join(", ")}. Strata downloads it again at their next load.` : "";
    if (!confirm(`Delete ${groupOf(row).title} · ${versionLabel(row)}?\n\n${list}\n\nThe files the builds share stay. This cannot be undone.${note}`)) return;
    let freed = 0;
    try {
      for (const e of own) freed += (await api("/api/model-files/delete", { path: e.path })).freed_bytes || 0;
    } catch (e) { alert(e.message); }
    await refreshModels();
    await load();
    if (freed) $("banners").append(el("div", { class: "banner note" }, `Deleted ${groupOf(row).title} · ${versionLabel(row)}, ${gib(freed / GIB)} freed.`));
  }

  function render() {
    if (error || !data) { box.replaceChildren(el("section", { class: "card" }, el("div", { class: "empty" }, error || "Loading…"))); return; }
    box.replaceChildren(
      el("section", { class: "card" }, cardHead({ title: "Strata models", hint: data.strata_dir }),
        el("div", { class: "rows" }, ...strataRows())),
      el("section", { class: "card" }, cardHead({ title: "Own GGUF files", hint: data.own_dir }),
        el("div", { class: "rows" }, ...rows(data.own, "own", data.own_exists ? "No folders in /models." : "Nothing is mounted at /models."))));
  }

  const self = { update: render };
  load();
  return self;
}

// ---- page: logs

function logsPage() {
  setCrumb({ text: "Logs" });
  const switcher = el("div");
  const engineNote = el("span", { class: "hint" });
  const launchNote = el("span", { class: "hint" });
  const panels = {
    supervisor: logPanel("Container log", el("span", { class: "hint" }, "the same as docker logs")),
    launch: logPanel("Launch output", launchNote),
    engine: logPanel("Engine log", engineNote),
  };
  const grid = el("div", { class: "logs" });
  $("view").replaceChildren(el("div", { class: "stack" }, switcher, grid));
  logSwitcher(switcher, grid, [["both", "Launch & Engine"], ["launch", "Launch"], ["engine", "Engine"], ["supervisor", "Container log"]], panels, "both");
  async function poll() {
    try {
      const r = await api("/api/logs");
      setPre(panels.supervisor.pre, r.supervisor, "Nothing yet.");
      setPre(panels.launch.pre, r.launch, "No launch or update since the container started.");
      setPre(panels.engine.pre, r.engine, r.model ? "No engine log yet." : "No model is loaded. Each model's last engine log is on its own page.");
      engineNote.textContent = r.model ? r.model : "";
      // the last output of Strata: a launch, or its setup for a newer file (update button on the Models page)
      launchNote.textContent = r.launch_label ? `last: ${r.launch_label}` : "";
    } catch (e) { setPre(panels.supervisor.pre, [], e.message); }
  }
  poll();
  return { poll };
}

// ---- page: hardware

function hardwarePage() {
  setCrumb({ text: "Hardware" });
  const box = el("div", { class: "stack" });
  $("view").replaceChildren(box);
  function update() {
    if (!status) return;
    const s = status;
    const mem = s.memory;
    const lim = s.limits || {};
    const usage = (used, total) => (total ? meter((100 * used) / total) : null);
    const memTile = (title, badges, text, bar) => el("div", { class: "tile" }, el("div", { class: "h" }, title, el("span", { class: "grow" }), ...badges), el("p", {}, text), bar);
    const memory = [
      memTile("RAM", [badge(mem.total ? fmtGiB(mem.total) : "unknown", "plain")],
        mem.total ? `${fmtGiB(mem.total - mem.available)} used` : "unknown", usage(mem.total - mem.available, mem.total)),
      memTile("Swap", [badge(mem.swap_total ? fmtGiB(mem.swap_total) : "none", "plain")],
        mem.swap_total ? `${fmtGiB(mem.swap_total - mem.swap_free)} used` : "No swap on the host.", usage(mem.swap_total - mem.swap_free, mem.swap_total)),
      memTile("Container limit", [s.checks.memory_limit_bytes ? badge(fmtGiB(s.checks.memory_limit_bytes), "plain") : badge("none")],
        lim.ram_bytes ? `Usable: ${Math.floor(lim.ram_bytes / GIB)} GiB RAM (${lim.ram_from}), ${Math.floor((lim.swap_bytes || 0) / GIB)} GiB swap (${lim.swap_from}).` : "unknown", null),
    ];
    const cards = s.gpus.map((g) => {
      const pct = g.vram_total_mib ? (100 * (g.vram_used_mib || 0)) / g.vram_total_mib : 0;
      return el("div", { class: "tile" },
        el("div", { class: "h" }, el("span", { class: "idx" }, String(g.index)), el("span", {}, g.name), el("span", { class: "grow" }),
          badge(g.vram_total_mib ? `${(g.vram_total_mib / 1024).toFixed(0)} GiB` : "VRAM unknown", "plain")),
        el("p", {}, el("span", { class: "mono" }, g.pci_bus_id || ""), g.vram_total_mib ? ` · ${g.vram_used_mib} / ${g.vram_total_mib} MiB used` : ""),
        meter(pct));
    });
    const checks = [
      ...s.checks.errors.map((t) => el("div", { class: "banner error" }, t)),
      ...s.checks.warnings.map((t) => el("div", { class: "banner warn" }, t)),
      ...s.checks.notes.map((t) => el("div", { class: "banner note" }, t)),
    ];
    const checkBadge = s.checks.errors.length ? badge(`${s.checks.errors.length} failed`, "bad")
      : s.checks.warnings.length ? badge("passed with warnings", "warn") : badge("all passed", "ok");
    box.replaceChildren(
      card({ title: "Start checks", extra: [checkBadge] },
        checks.length ? el("div", { style: "display:grid;gap:8px" }, ...checks) : null,
        facts([
          ["Engine backend", el("span", { class: "mono" }, s.checks.backend || "unknown")],
          ["Ports in the container", el("span", { class: "mono" }, `web UI and API (/v1) ${s.ports.ui} · Strata ${s.ports.api}`)],
          [`Port ${s.ports.api} now`, s.placeholder.held ? "placeholder (no model)" : s.model.active ? "Strata" : "free"],
        ])),
      card({ title: "Graphics cards", extra: [badge(`${s.gpus.length} found`, s.gpus.length ? "acc" : "")] },
        cards.length ? el("div", { class: "tiles" }, ...cards) : el("div", { class: "muted" }, "No cards found.")),
      card({ title: "Memory" }, el("div", { class: "tiles" }, ...memory)));
  }
  update();
  return { update };
}

// ---- router and polling

function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "configs" && parts[1]) view = modelPage(decodeURIComponent(parts[1]), parts[2]);
  else if (parts[0] === "models") view = modelFilesPage();
  else if (parts[0] === "new") view = newModelPage();
  else if (parts[0] === "logs") view = logsPage();
  else if (parts[0] === "hardware") view = hardwarePage();
  else if (parts[0] === "configs") view = modelsPage();
  else view = dashboardPage();
  renderShell();
}

async function refreshModels() {
  try { models = await api("/api/models"); } catch (e) { console.error(e); }
}

// Bottom of the sidebar: the Strata base and this web UI (web/api.py, versions()). Fixed per image, so set once.
// ---- versions and changelog

const STRATA_REPO = "https://github.com/Niko1221/Strata";
const external = (href, ...children) => el("a", { href, target: "_blank", rel: "noopener noreferrer" }, ...children);

function renderVersions(v) {
  const box = $("versions");
  if (!v || box.childElementCount) return;
  // Strata links to its repository, its version to that release's notes; the Supervisor version opens our changelog.
  const strataVersion = /^[0-9]+(\.[0-9]+)*$/.test(v.strata)
    ? external(`${STRATA_REPO}/releases/tag/v${v.strata}`, v.strata) : v.strata;
  box.replaceChildren(
    el("span", {}, external(STRATA_REPO, "Strata"), " version"),
    el("span", { class: "mono", title: v.flavor ? `Strata image flavor: ${v.flavor}` : null }, strataVersion),
    el("span", {}, "Supervisor version"),
    el("span", { class: "mono" }, el("a", { href: "#", title: "Show the changelog", onclick: (e) => { e.preventDefault(); showChangelog(false); } }, v.supervisor)));
  showChangelog(true);
}

/** Inline Markdown of CHANGELOG.md: `code` and [text](https://…) links. Everything becomes DOM nodes, never raw HTML. */
function mdInline(text) {
  const out = [];
  const re = /`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g;
  let last = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push(m[1] !== undefined ? el("code", {}, m[1]) : external(m[3], m[2]));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/** A changelog section: paragraphs and "- " bullets; indented lines continue the bullet or paragraph before them. */
function mdBlock(body) {
  const blocks = [];
  for (const raw of body.split("\n")) {
    const line = raw.trim();
    const last = blocks[blocks.length - 1];
    if (!line) { if (last) last.closed = true; continue; }
    const bullet = /^[-*] /.test(line);
    if (bullet) blocks.push({ bullet: true, text: line.slice(2) });
    else if (last && !last.closed && (last.bullet ? /^\s/.test(raw) : true)) last.text += " " + line;
    else blocks.push({ bullet: false, text: line });
  }
  const nodes = [];
  for (const b of blocks) {
    if (!b.bullet) { nodes.push(el("p", {}, mdInline(b.text))); continue; }
    if (!(nodes[nodes.length - 1] instanceof HTMLUListElement)) nodes.push(el("ul"));
    nodes[nodes.length - 1].append(el("li", {}, mdInline(b.text)));
  }
  return nodes;
}

let changelogOpen = false;
let popupChecked = false;

/**
 * The changelog in a dialog. `popup`: once after an update (web/changelog.py decides which sections are new); closing
 * it tells the server, which remembers the version in /config. Otherwise every section, the current one first.
 */
async function showChangelog(popup) {
  if (changelogOpen || (popup && popupChecked)) return;
  if (popup) popupChecked = true;
  let data;
  try { data = await api("/api/changelog"); } catch (e) { if (!popup) alert(e.message); return; }
  const fresh = new Set(data.unseen);
  const entries = popup ? data.entries.filter((x) => fresh.has(x.version)) : data.entries;
  if (popup && !entries.length) return;
  const section = (x) => el("section", { class: "cl-entry" + (x.version === data.current ? " current" : "") },
    el("h3", {}, `v${x.version}`, x.date ? el("span", { class: "muted" }, ` · ${x.date}`) : null,
      x.version === data.current ? badge("installed", "acc") : null),
    mdBlock(x.body));
  const dialog = el("dialog", { class: "changelog" });
  const close = () => dialog.close();
  const full = el("button", { type: "button", onclick: () => { close(); showChangelog(false); } }, "Full changelog");
  dialog.append(
    el("div", { class: "cl-head" },
      el("h2", {}, popup ? `What's new in Strata Supervisor ${data.current}` : "Changelog"),
      el("button", { type: "button", class: "icon", title: "Close", onclick: close }, "✕")),
    el("div", { class: "cl-body" }, entries.length ? entries.map(section) : el("p", { class: "muted" }, "The changelog is not available.")),
    el("div", { class: "cl-foot" }, popup ? full : null, el("button", { type: "button", class: "primary", onclick: close }, popup ? "Got it" : "Close")));
  dialog.addEventListener("close", () => {
    changelogOpen = false;
    dialog.remove();
    if (popup) api("/api/changelog/seen", {}).catch((e) => console.error(e));
  });
  dialog.addEventListener("click", (e) => { if (e.target === dialog) close(); });  // a click beside the box
  document.body.append(dialog);
  changelogOpen = true;
  dialog.showModal();
}

// Tab icon and title while the server does not answer (user, 2026-12-05): the logo with a red "!" (also on the
// sidebar logo) and "(offline)" after the name, so the name stays readable with many tabs open. The offline icon is
// built from logo.svg at the start, while the server is there: once it is gone, nothing more can be fetched from it.
const TAB_TITLE = document.title;
const TAB_ICON = document.querySelector('link[rel="icon"]');
const ONLINE_ICON = TAB_ICON.href;
let offlineIcon = null;
let tabOffline = false;
fetch("/logo.svg").then((r) => r.text()).then((svg) => {
  const badge = '<circle cx="49" cy="15" r="14" fill="#dc2626" stroke="#fff" stroke-width="2"/>'
    + '<rect x="46.5" y="5.5" width="5" height="12" rx="2.5" fill="#fff"/><circle cx="49" cy="22.5" r="2.8" fill="#fff"/>';
  offlineIcon = "data:image/svg+xml," + encodeURIComponent(svg.replace("</svg>", badge + "</svg>"));
  if (tabOffline) setTabOffline(true);
}).catch(() => { /* no offline icon; the title still says it */ });

function setTabOffline(offline) {
  tabOffline = offline;
  document.title = offline ? `${TAB_TITLE} (offline)` : TAB_TITLE;
  TAB_ICON.href = offline && offlineIcon ? offlineIcon : ONLINE_ICON;
  document.body.classList.toggle("offline", offline);   // the same "!" on the logo in the sidebar (style.css)
}

async function tick() {
  try {
    const before = status ? JSON.stringify(status.model) : "";
    status = await api("/api/status");
    renderVersions(status.versions);
    const m = status.model;
    if (!m.active) idleVramUsed = Object.fromEntries(status.gpus.map((g) => [g.index, g.vram_used_mib || 0]));
    trackDownload();
    activeLaunch = m.active && (m.launch_running || m.busy) ? (await api(`/api/logs/${m.active}`)).launch : [];
    if (before && before !== JSON.stringify(status.model)) await refreshModels();
    renderShell();
    if (view && view.update) view.update();
    if (view && view.poll) view.poll();
    if (tabOffline) setTabOffline(false);
  } catch (e) {
    console.error(e);
    if (e.offline !== tabOffline) setTabOffline(Boolean(e.offline));
    $("top-dot").className = "dot unknown";
    $("top-state").className = "badge unknown";
    $("top-state").textContent = "web UI not reachable";
  }
}

// ---- wiring

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("theme", theme); } catch (e) { /* private mode */ }
}
let savedTheme = null;
try { savedTheme = localStorage.getItem("theme"); } catch (e) { /* private mode */ }
applyTheme(savedTheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
document.querySelectorAll("[data-icon]").forEach((n) => { n.innerHTML = ICONS[n.dataset.icon]; });
$("theme").addEventListener("click", (e) => { e.preventDefault(); applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"); });
$("toggle-side").addEventListener("click", () => $("app").classList.toggle("collapsed"));

// Sidebar width: drag its right edge (180 to 480 px), double-click for the default 240 px. Kept in this browser only,
// like the theme (user, 2026-12-04).
const SIDE_W = { min: 180, max: 480, normal: 240 };
function setSideWidth(px, keep) {
  const w = Math.round(Math.max(SIDE_W.min, Math.min(SIDE_W.max, px)));
  $("app").style.setProperty("--side-w", `${w}px`);
  if (keep) try { localStorage.setItem("side-width", String(w)); } catch (e) { /* private mode */ }
}
try { const w = Number(localStorage.getItem("side-width")); if (w) setSideWidth(w, false); } catch (e) { /* private mode */ }
{
  const grip = $("side-grip");
  grip.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    grip.setPointerCapture(e.pointerId);
    grip.classList.add("dragging");
  });
  grip.addEventListener("pointermove", (e) => { if (grip.hasPointerCapture(e.pointerId)) setSideWidth(e.clientX, false); });
  grip.addEventListener("pointerup", (e) => {
    if (grip.hasPointerCapture(e.pointerId)) { grip.releasePointerCapture(e.pointerId); setSideWidth(e.clientX, true); }
  });
  grip.addEventListener("lostpointercapture", () => grip.classList.remove("dragging"));
  grip.addEventListener("dblclick", () => {
    setSideWidth(SIDE_W.normal, false);
    try { localStorage.removeItem("side-width"); } catch (e) { /* private mode */ }
  });
}
$("show-key").addEventListener("click", async () => {
  const key = $("key");
  if (!key.classList.contains("hidden")) { key.classList.add("hidden"); $("show-key").textContent = "API key"; return; }
  try { key.textContent = (await api("/api/key", {})).api_key || "none"; key.classList.remove("hidden"); $("show-key").textContent = "Hide key"; }
  catch (e) { alert(e.message); }
});
// The config list under "Model configs" folds with the caret next to the + (user, 2026-12-05); kept per browser like
// the theme. The entry itself still opens the config list page.
const foldConfigs = navAction("caret", "", () => setConfigsFolded(!$("model-nav").classList.contains("folded"), true));
foldConfigs.classList.add("fold");
function setConfigsFolded(folded, keep) {
  $("model-nav").classList.toggle("folded", folded);
  foldConfigs.classList.toggle("folded", folded);
  foldConfigs.title = folded ? "Show the configs" : "Hide the configs";
  if (keep) try { localStorage.setItem("configs-folded", folded ? "1" : ""); } catch (e) { /* private mode */ }
}
try { setConfigsFolded(localStorage.getItem("configs-folded") === "1", false); } catch (e) { setConfigsFolded(false, false); }
document.querySelector('.nav[data-route="configs"]').append(navAction("plus", "New config", () => go("#/new")), foldConfigs);
window.addEventListener("hashchange", route);

(async () => {
  await refreshModels();
  try {
    status = await api("/api/status");
    if (!status.model.active) idleVramUsed = Object.fromEntries(status.gpus.map((g) => [g.index, g.vram_used_mib || 0]));
  } catch (e) { /* tick reports it */ }
  route();
  // One request round at a time: the next starts 2 s after the last one ended, so slow answers
  // (a busy `strata runtime status`) never pile up.
  for (;;) {
    await tick();
    await new Promise((r) => setTimeout(r, 2000));
  }
})();
