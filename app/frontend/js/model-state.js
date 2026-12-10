// The state of the loaded model, its progress line, and load and unload from every page.
import { state, refresh } from "./state.js";
import { api } from "./api.js";
import { el, icon, badge, meter } from "./dom.js";
import { seesPictures, configEntry } from "./catalog.js";

export function modelState(name) {
  const status = state.status;
  if (!status) return "stopped";
  const m = status.model;
  if (m.active !== name) return "stopped"; // only the active model is asked live (IMPLEMENTATION.md, 5.5)
  if (m.busy) return "unloading";
  if (m.launch_running) return "loading";
  return m.state || "unknown";
}

export const stateText = (st) => {
  if (st === "stopped") return "idle";
  return st === "loading" && downloading() ? "loading (downloading)" : st;
};
export const stateBadge = (st) => badge(stateText(st), st);
export const picturesBadge = (cfg) => (seesPictures(cfg) ? badge("pictures", "plain") : null);

export function canLoad() {
  const status = state.status;
  if (!status) return false;
  const m = status.model;
  return status.checks.can_load && !m.busy && !m.launch_running && (!m.active || m.state === "stopped");
}

// The last progress line of the running launch. Strata says "Downloading the model files" for a new
// download and "Getting the model files" when it resumes one.
const PROGRESS = /(Downloading the model files|Getting the model files|Checking that the model files are complete[^:]*|Downloading the draft layer[^:]*):\s*([\d.]+) of ([\d.]+) GB/;
export function progressOf(lines) {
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
export function trackDownload() {
  const d = state.status && state.status.model.download;
  const bytes = d ? d.bytes : null;
  folderGrowing = bytes !== null && lastDownloadBytes !== null && bytes > lastDownloadBytes;
  lastDownloadBytes = bytes;
}

// Whether the active launch downloads right now: Strata's own progress line says so, or the folder grows.
function downloading() {
  const p = progressOf(state.activeLaunch);
  return folderGrowing || Boolean(p && /^(Downloading|Getting) the model files/.test(p.text));
}

async function load(name) {
  try { await api(`/api/models/${name}/load`, {}); await refresh(); }
  catch (e) { alert(e.message); }
}

export async function unloadActive() {
  const m = state.status.model;
  if (!m.active) return;
  if (!confirm(m.launch_running ? `Cancel loading ${m.active}?` : `Unload ${m.active}?`)) return;
  try { await api("/api/unload", {}); await refresh(); } catch (e) { alert(e.message); }
}

export function loadButton(name, withText) {
  const st = modelState(name);
  if (state.status && state.status.model.active === name && st !== "stopped") {
    const label = st === "unloading" ? "Unloading…" : st === "loading" ? "Cancel" : "Unload";
    // icon buttons in the colours of the Models page: green play like its update arrow, red stop like its trash (user, 2026-12-05)
    return el("button", { class: withText ? "danger big" : "icon danger", title: label, disabled: st === "unloading",
      onclick: (e) => { e.stopPropagation(); unloadActive(); } }, icon("stop"), withText ? label : null);
  }
  const cfg = (configEntry(name) || {}).config;
  return el("button", { class: withText ? "primary big" : "icon ok", title: "Load", disabled: !canLoad() || !cfg,
    onclick: (e) => { e.stopPropagation(); load(name); } }, icon("play"), withText ? "Load" : null);
}

/** Strata's progress line of a running launch, with a bar when it gives figures (the config's header). */
export function progressBlock(prog) {
  return el("div", { class: "col-6" }, el("div", { class: "small muted" }, prog.text), prog.pct !== null ? meter(prog.pct) : null);
}
