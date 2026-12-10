// The Hardware page: the start checks, the graphics cards and the memory.
import { state } from "../state.js";
import { el, badge, banner, card, facts, meter, tile } from "../dom.js";
import { GIB, fmtGiB } from "../units.js";
import { setCrumb, showView } from "../shell.js";

export function hardwarePage() {
  setCrumb({ text: "Hardware" });
  const box = el("div", { class: "stack" });
  showView(box);
  function update() {
    const s = state.status;
    if (!s) return;
    box.replaceChildren(checksCard(s), cardsCard(s), memoryCard(s));
  }
  update();
  return { update };
}

function checksCard(s) {
  const checks = [
    ...s.checks.errors.map((t) => banner("error", t)),
    ...s.checks.warnings.map((t) => banner("warn", t)),
    ...s.checks.notes.map((t) => banner("note", t)),
  ];
  const checkBadge = s.checks.errors.length ? badge(`${s.checks.errors.length} failed`, "bad")
    : s.checks.warnings.length ? badge("passed with warnings", "warn") : badge("all passed", "ok");
  return card({ title: "Start checks", extra: [checkBadge] },
    checks.length ? el("div", { class: "col-8" }, ...checks) : null,
    facts([
      ["Engine backend", el("span", { class: "mono" }, s.checks.backend || "unknown")],
      ["Ports in the container", el("span", { class: "mono" }, `web UI and API (/v1) ${s.ports.ui} · Strata ${s.ports.api}`)],
      [`Port ${s.ports.api} now`, s.placeholder.held ? "placeholder (no model)" : s.model.active ? "Strata" : "free"],
    ]));
}

function cardsCard(s) {
  const cards = s.gpus.map((g) => {
    const pct = g.vram_total_mib ? (100 * (g.vram_used_mib || 0)) / g.vram_total_mib : 0;
    return el("div", { class: "tile" },
      el("div", { class: "h" }, el("span", { class: "idx" }, String(g.index)), el("span", {}, g.name), el("span", { class: "grow" }),
        badge(g.vram_total_mib ? `${(g.vram_total_mib / 1024).toFixed(0)} GiB` : "VRAM unknown", "plain")),
      el("p", {}, el("span", { class: "mono" }, g.pci_bus_id || ""), g.vram_total_mib ? ` · ${g.vram_used_mib} / ${g.vram_total_mib} MiB used` : ""),
      meter(pct));
  });
  return card({ title: "Graphics cards", extra: [badge(`${s.gpus.length} found`, s.gpus.length ? "acc" : "")] },
    cards.length ? el("div", { class: "tiles" }, ...cards) : el("div", { class: "muted" }, "No cards found."));
}

function memoryCard(s) {
  const mem = s.memory;
  const lim = s.limits || {};
  const usage = (used, total) => (total ? meter((100 * used) / total) : null);
  const limitText = lim.ram_bytes
    ? `Usable: ${Math.floor(lim.ram_bytes / GIB)} GiB RAM (${lim.ram_from}), ${Math.floor((lim.swap_bytes || 0) / GIB)} GiB swap (${lim.swap_from}).`
    : "unknown";
  return card({ title: "Memory" }, el("div", { class: "tiles" },
    tile("RAM", [badge(mem.total ? fmtGiB(mem.total) : "unknown", "plain")],
      mem.total ? `${fmtGiB(mem.total - mem.available)} used` : "unknown", usage(mem.total - mem.available, mem.total)),
    tile("Swap", [badge(mem.swap_total ? fmtGiB(mem.swap_total) : "none", "plain")],
      mem.swap_total ? `${fmtGiB(mem.swap_total - mem.swap_free)} used` : "No swap on the host.", usage(mem.swap_total - mem.swap_free, mem.swap_total)),
    tile("Container limit", [s.checks.memory_limit_bytes ? badge(fmtGiB(s.checks.memory_limit_bytes), "plain") : badge("none")], limitText, null)));
}
