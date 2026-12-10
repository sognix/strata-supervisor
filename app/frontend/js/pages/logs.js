// The Logs page, and the log panels it shares with a config's Logs tab.
import { api } from "../api.js";
import { el, setPre, chips, cardHead } from "../dom.js";
import { setCrumb, showView } from "../shell.js";

export function logPanel(title, hintNode) {
  const pre = el("pre");
  const node = el("section", { class: "card logpanel" }, cardHead({ title, extra: [hintNode] }), pre);
  return { node, pre };
}

/** Chips that show one panel or two side by side ("both": launch and engine). */
export function logSwitcher(container, grid, options, panels, start) {
  let mode = start;
  function layout() {
    container.replaceChildren(chips(options, mode, (id) => { mode = id; layout(); }));
    const shown = mode === "both" ? [panels.launch, panels.engine] : [panels[mode]];
    grid.className = "logs" + (shown.length === 2 ? " two" : "");
    grid.replaceChildren(...shown.map((p) => p.node));
  }
  layout();
}

export function logsPage() {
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
  showView(el("div", { class: "stack" }, switcher, grid));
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

/** A config's Logs tab: its launch output and its engine log. */
export function configLogsTab(body, name) {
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
