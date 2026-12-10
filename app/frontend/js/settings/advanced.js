// Settings form, section 5 "Advanced" (collapsed): the family's expert options first, then --set lines and notes.
import { el, icon, field } from "../dom.js";
import { ALL_FAMILY_OPTIONS } from "../catalog.js";
import { familyFields } from "./fields.js";

const SET_RE = /^[A-Za-z0-9_][A-Za-z0-9_.-]*(=[^\s\x00-\x1f\x7f]*)?$/;
// Engine settings the form sets itself; a --set line must not set them again (model_config.py).
const MANAGED = new Set(["resident-experts", "resident-budget-gib", "mmap-experts", "vram-reserve-mib", "vram-reserve-later-mib",
  "host", "port", "parallel", "gpu", "gpu-roles", "api-key", "vision", "mtp", "kv", "max-context"]);

export function advancedSection(ctx) {
  const { cfg } = ctx;
  const extraSet = el("textarea", { name: "extra_set", class: "mono", placeholder: "prefill=65536" }, cfg.extra_set.join("\n"));
  const notes = el("textarea", { name: "notes" }, cfg.notes);
  const familySet = ALL_FAMILY_OPTIONS.some((o) => !o.basic && cfg[o.name]);
  const node = el("details", { class: "card", open: Boolean(cfg.extra_set.length || cfg.notes || familySet) },
    el("summary", { class: "card-head" }, el("span", { class: "caret" }, icon("caret")), el("h2", {}, "Advanced"),
      el("span", { class: "hint" }, "engine settings (--set) and notes")),
    el("div", { class: "card-body" },
      el("div", { class: "fields" }, ...familyFields(cfg, false, ctx.familyControls)),
      field("Engine settings", extraSet, "one KEY=VALUE per line, passed as --set"),
      field("Notes", notes)));

  return {
    node, fields: { extraSet, notes },
    values: () => ({ extra_set: extraSet.value.split("\n").map((x) => x.trim()).filter(Boolean), notes: notes.value }),
    rules: () => [
      [extraSet, (v) => {
        const lines = v.split("\n").map((x) => x.trim()).filter(Boolean);
        if (lines.length > 32) return "At most 32 lines.";
        for (const line of lines) {
          if (!SET_RE.test(line)) return `${line}: not KEY=VALUE (no spaces).`;
          const key = line.split("=")[0].replace(/^-+/, "").toLowerCase().replace(/_/g, "-");
          if (MANAGED.has(key)) return `${key} is set by the form, not here.`;
        }
        return "";
      }],
      [notes, (v) => v.length > 2000 ? "At most 2000 characters." : ""],
    ],
  };
}
