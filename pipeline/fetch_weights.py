#!/usr/bin/env python3
"""One-time setup helper: verify the BindOpt install and download model weights.

Run inside the `bindopt` conda env, on a node WITH internet (login node), from the repo root:

    python pipeline/fetch_weights.py            # check + download whatever is missing
    python pipeline/fetch_weights.py --check    # check only, never download

Weights land in $BL_CACHE (default ~/.cache): torch hub under $BL_CACHE/torch, Hugging Face under
$BL_CACHE/huggingface, AbNatiV in ~/.abnativ. SLURM pilots then run with BL_OFFLINE=1 and need no
internet. Exit status is non-zero if a REQUIRED component is missing.
"""
from __future__ import annotations
import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import common

# Same cache layout the pipeline uses (common.tool_env), so what we download is what gets read.
os.environ.setdefault("TORCH_HOME", str(common.CACHE_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(common.CACHE_DIR / "huggingface"))

OK, WARN, FAIL = "ok", "warn", "FAIL"
_rows: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    _rows.append((status, name, detail))
    print(f"  [{status:>4}] {name}" + (f"  --  {detail}" if detail else ""), flush=True)


# ---------------------------------------------------------------------------- checks
def check_packages() -> None:
    print("-- Python packages (environment.yml) --")
    for mod in ("torch", "esm", "torch_geometric", "torch_scatter", "biotite", "transformers",
                "abnativ", "Bio", "omegaconf", "yaml", "numpy", "scipy"):
        try:
            m = importlib.import_module(mod)
            report(OK, mod, getattr(m, "__version__", ""))
        except Exception as e:  # noqa: BLE001
            report(FAIL, mod, f"{type(e).__name__}: {e}  (conda env update -f environment.yml)")
    try:
        import torch
        if torch.cuda.is_available():
            report(OK, "CUDA", f"{torch.cuda.device_count()} device(s): {torch.cuda.get_device_name(0)}")
        else:
            report(WARN, "CUDA", "no GPU visible here (fine on a login node; pilots run on GPU nodes)")
    except Exception:  # noqa: BLE001
        pass


def check_tools(config: str | None = None) -> None:
    print("-- Tools --")
    bin_dir = os.path.dirname(common.tool_python())
    hmm = shutil.which("hmmscan", path=bin_dir + os.pathsep + os.environ.get("PATH", ""))
    report(OK if hmm else FAIL, "hmmscan (AbNatiV)", hmm or "not found (conda install -c bioconda hmmer)")

    mpnn = common.PROTEINMPNN_DIR
    ok = (mpnn / "protein_mpnn_run.py").exists() and (mpnn / "vanilla_model_weights").is_dir()
    report(OK if ok else FAIL, "ProteinMPNN checkout", str(mpnn) if ok
           else f"{mpnn} incomplete (git submodule update --init --recursive)")

    thermo = common.THERMOMPNN_DIR
    ckpt = thermo / "models" / "thermoMPNN_default.pt"
    report(OK if ckpt.exists() else FAIL, "ThermoMPNN checkout + checkpoint", str(ckpt) if ckpt.exists()
           else f"{ckpt} missing (git submodule update --init --recursive)")

    stab = common.STABDDG_DIR / "model_ckpts" / "stabddg.pt"
    report(OK if stab.exists() else WARN, "StaB-ddG checkout + checkpoint",
           str(stab) if stab.exists() else f"{stab} missing (git submodule update --init; the StaB-ddG signal is on "
                                           f"by default, `pipeline.use_stabddg: false` turns it off)")

    scripts = common.SCRIPTS_DIR
    need = ["dms_scan.py", "batch_complex_ll.py", "batch_esm2_pll.py", "batch_thermompnn.py",
            "batch_abnativ.py", "batch_proteinmpnn_complex_ll.py", "antibody_ll.py", "batch_stabddg.py"]
    miss = [s for s in need if not (scripts / s).exists()]
    report(OK if not miss else FAIL, "entrypoint scripts", str(scripts) if not miss else f"missing {miss}")

    foldx = os.environ.get("BL_FOLDX_BINARY", "")
    if not foldx and config and os.path.exists(config):
        foldx = common.site_cfg(common.load_config(config)).get("foldx_binary", "") or ""
    report(OK if foldx and os.path.isfile(foldx) and os.access(foldx, os.X_OK) else WARN, "FoldX binary",
           foldx or "optional: set sites.<site>.foldx_binary in the config or $BL_FOLDX_BINARY "
                    "(ddg_bind / ddg_stab_foldx are absent without it)")
    ros = common.tool_python("rosetta")
    report(OK if os.path.exists(ros) else WARN, "PyRosetta interpreter",
           ros if os.path.exists(ros) else "optional (input relax only); set BL_ROSETTA_PYTHON")


# ---------------------------------------------------------------------------- weights
def _torch_ckpt(name: str) -> Path:
    return Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / name


WEIGHTS = [
    # (label, is_cached(), fetch())
    ("ESM-IF1 (esm_if1_gvp4_t16_142M_UR50)",
     lambda: _torch_ckpt("esm_if1_gvp4_t16_142M_UR50.pt").exists(),
     lambda: importlib.import_module("esm").pretrained.esm_if1_gvp4_t16_142M_UR50()),
    ("ESM-2 150M (esm2_t30_150M_UR50D)",
     lambda: _torch_ckpt("esm2_t30_150M_UR50D.pt").exists(),
     lambda: importlib.import_module("esm").pretrained.esm2_t30_150M_UR50D()),
    ("AntiBERTa2 (alchemab/antiberta2)",
     lambda: (Path(os.environ["HF_HOME"]) / "hub" / "models--alchemab--antiberta2").is_dir(),
     lambda: _fetch_antiberta2()),
    ("AbNatiV models",
     lambda: any((Path.home() / ".abnativ" / "models").glob("*")) if (Path.home() / ".abnativ" / "models").is_dir() else False,
     lambda: _fetch_abnativ()),
]


def _fetch_antiberta2() -> None:
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    AutoTokenizer.from_pretrained("alchemab/antiberta2")
    AutoModelForMaskedLM.from_pretrained("alchemab/antiberta2")


def _fetch_abnativ() -> None:
    exe = os.path.join(os.path.dirname(common.tool_python()), "abnativ")
    subprocess.run([exe, "init"], check=True, env=common.tool_env())


def check_and_fetch_weights(download: bool) -> None:
    print(f"-- Model weights (cache: {common.CACHE_DIR}) --")
    for label, cached, fetch in WEIGHTS:
        try:
            if cached():
                report(OK, label, "cached")
                continue
            if not download:
                report(FAIL, label, "not cached: run `./bindopt weights` once on a node with internet")
                continue
            print(f"  ... downloading {label}", flush=True)
            fetch()
            report(OK if cached() else WARN, label, "downloaded" if cached() else "download ran, cache not detected")
        except Exception as e:  # noqa: BLE001
            report(FAIL, label, f"{type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only; never download")
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG),
                    help="campaign config (used to look up sites.<site>.foldx_binary)")
    args = ap.parse_args()

    print(f"BindOpt install check  (python: {common.tool_python()})")
    check_packages()
    check_tools(args.config)
    check_and_fetch_weights(download=not args.check)

    n_fail = sum(1 for s, _, _ in _rows if s == FAIL)
    n_warn = sum(1 for s, _, _ in _rows if s == WARN)
    print(f"\n{'READY' if not n_fail else 'NOT READY'}: {n_fail} required item(s) missing, {n_warn} warning(s)")
    if n_fail:
        print("  usual fixes: `git submodule update --init --recursive` (tool checkouts), `./bindopt weights` "
              "(model weights, needs internet),\n  `conda env create -f environment.yml` (packages). "
              "No GPU or weights yet? `./bindopt demo --mock` shows the loop. More: docs/FAQ.md")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
