"""Strata's model lists: the installed models and the catalog of prepared models the desktop app offers."""

from __future__ import annotations

from pathlib import Path

from ..core.commands import Runner, first_json, last_json_line

CATALOG_TIMEOUT_S = 60
MODELS_TIMEOUT_S = 60


def installed_models(strata_bin: Path, runner: Runner) -> dict:
    """`strata models list --output json`: {"models": [...], "error": str | None}."""
    code, stdout = runner([str(strata_bin), "models", "list", "--output", "json"], MODELS_TIMEOUT_S)
    data = first_json(stdout)
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return {"models": [], "error": f"`strata models list` gave no readable answer (exit code {code})."}
    return {"models": data["models"], "error": None}


# Runs inside the image's Python with Strata's own modules. This is an internal interface
# (IMPLEMENTATION.md, section 6), so every field is optional and a failure only hides the catalog.
CATALOG_PROBE = r"""
import json, os, sys
terminal = os.path.dirname(os.path.dirname(os.path.realpath(sys.argv[1])))
for extra in (terminal, os.path.join(terminal, "lib")):
    if os.path.isdir(extra) and extra not in sys.path:
        sys.path.insert(0, extra)
from strata_cli.launch.catalog import Catalog
cat = Catalog()
hw = cat.hardware()
rows = []
try:
    families = cat.tables()[1]  # family -> {"tag": folder prefix, ...}: Strata's model folder is tag + model (Catalog.model_folder)
except Exception:
    families = {}
def context_list(family, model):
    try:
        return sorted({int(c) for c in cat.contexts_for(family, model)})
    except Exception:
        return []
try:
    own = cat.strata.own_families()  # families with an engine path of their own (Qwen3.6-35B-A3B): one card, no RAM modes
except Exception:
    own = {}
# Families with an engine program and .strata files of their own (Strata 0.2.18 and later): Tencent Hy4-Flash
# ("hy4") and Inkling-2-Mini ("inkling"). own_families() marks them with that key. Every build of such a family
# lives in one folder, models/<family> (Catalog.model_folder, strata_mcp.expected_files).
NATIVE_KINDS = ("hy4", "inkling")
def native_kind(family):
    entry = own.get(family) or {}
    return next((k for k in NATIVE_KINDS if entry.get(k)), None)
def family_module(kind):
    try:
        import importlib
        return importlib.import_module("strata_control." + kind + "_family")
    except Exception:
        return None
def native_files(kind, model):
    # The files Strata downloads for one build. Inkling-2-Mini (Strata 0.2.23): the DFlash 2 drafter
    # dflash2.safetensors sits beside every build and is named only with drafter=True (setup.py inkling_fetch_dflash2).
    mod = family_module(kind)
    try:
        names = mod.files_of(model, True, drafter=True) if kind == "inkling" else mod.files_of(model, True)
        return [{"name": n, "bytes": mod.size_of(n)} for n in names]
    except Exception:
        return None
def native_old_files(kind, model):
    # Names an older Strata wrote that this one still uses when they are on disk (Inkling-2-Mini 0.2.23: the
    # 0.2.22 picture reader, the 0.2.22 SQ-20 file), and drafter files it no longer uses (DSpark, mtp.safetensors).
    mod = family_module(kind)
    if kind != "inkling" or mod is None:
        return [], []
    used = [getattr(mod, "VISION_FILE_V1", None), *(getattr(mod, "LEGACY_BUILD_FILES", {}) or {}).get(model, ())]
    unused = [getattr(mod, "MTP_FILE", None), getattr(mod, "DSPARK_GGUF_FILE", None)]
    return [n for n in used if n], [n for n in unused if n]
# Every family of the table, as Catalog.rows() lists them since Strata 0.2.16 (#5869).
for fam in cat.strata.model_table(hw):
    kind = native_kind(fam.get("family"))
    for size in fam.get("sizes") or []:
        fit = size.get("context_fit")  # own-path families: the card's need before the context, and bytes per context token
        nfit = size.get(kind) if kind else None  # native families: Strata's placement for this computer (hy4_fit / inkling_fit)
        contexts = context_list(fam.get("family"), size.get("model"))
        old_used, old_unused = native_old_files(kind, size.get("model"))
        rows.append({
            "family": fam.get("family"), "family_title": fam.get("title"), "model": size.get("model"),
            "about": size.get("about"), "download_gb": size.get("download_gb"), "experts_gb": size.get("experts_gb"),
            "memory_gb": size.get("memory_gb"), "installed": bool(size.get("installed")),
            "experimental": bool(size.get("experimental") or fam.get("experimental")), "images": bool(size.get("images")),
            "own_path": bool((own.get(fam.get("family")) or {}).get("own_path")) and not kind,
            "context_fit": fit if isinstance(fit, dict) else None,
            "native": kind, "native_fit": nfit if isinstance(nfit, dict) else None,
            "files": native_files(kind, size.get("model")) if kind else None,
            "old_files": old_used, "retired_files": old_unused,
            # Strata 0.2.23: a build it no longer offers is listed only while installed (offered False); an installed
            # file older than the one offered now has update_available (Inkling-2-Mini SQ-20 of 0.2.22)
            "offered": size.get("offered", True) is not False, "update": bool(size.get("update_available")),
            "folder": str(fam.get("family") or "") if kind
                else (families.get(fam.get("family")) or {}).get("tag", "") + str(size.get("model") or ""),
            "contexts": contexts,
            "max_context": max(contexts) if contexts else None,
        })
print(json.dumps({"rows": rows, "contexts": [int(c) for c in cat.contexts()]}))
"""


def model_catalog(python_bin: Path, strata_bin: Path, runner: Runner) -> dict:
    code, stdout = runner([str(python_bin), "-I", "-c", CATALOG_PROBE, str(strata_bin)], CATALOG_TIMEOUT_S)
    data = last_json_line(stdout)
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        return {"rows": [], "contexts": [], "error": f"Strata's model list could not be read (exit code {code}). Type family and version yourself."}
    return {"rows": data["rows"], "contexts": data.get("contexts") or [], "error": None}
