"""Shared helpers for the binder design loop.

Intentionally tiny and dependency-light. Only PyYAML is required (every
bioinformatics conda env ships it); everything else is stdlib so the
orchestration plumbing can be smoke-tested with no GPU and no model weights.
"""
from __future__ import annotations
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("PyYAML is required:  pip install pyyaml  (or: conda install pyyaml)")

REPO_ROOT = Path(__file__).resolve().parent.parent
__version__ = "0.1.0"          # keep in step with CITATION.cff (selftest checks it)
# Config the scripts use when --config is not given: the shipped, fully worked example. Your own
# campaigns live in campaigns/<name>/campaign.yaml (`bindopt init`) and are passed with --config.
DEFAULT_CONFIG = REPO_ROOT / "examples" / "egfr_scfv" / "campaign.yaml"


# --- portable base paths -------------------------------------------------
# Nothing in the repo hardcodes a cluster-specific absolute path. Repo-internal
# files (configs, inputs, work dir) are stored RELATIVE and resolved against
# REPO_ROOT at runtime.
#
# BindOpt runs every model from ONE conda environment ("bindopt", see
# environment.yml): the process that runs the orchestrator/worker is also the
# interpreter used for ESM-IF, ESM-2, ProteinMPNN, ThermoMPNN, StaB-ddG, AbNatiV and
# AntiBERTa2. Other tools run as container images (see containers.py). Optional overrides:
#
#   BL_PYTHON            interpreter for all model calls (default: sys.executable)
#   BL_SCRIPTS           dir with the model entrypoint scripts
#                        (default: tools/scripts/ in the repo)
#   BL_THERMOMPNN_DIR    ThermoMPNN checkout (default: tools/ThermoMPNN, a git submodule)
#   BL_PROTEINMPNN_DIR   ProteinMPNN checkout (default: tools/ProteinMPNN, a git submodule)
#   BL_STABDDG_DIR       StaB-ddG checkout (default: tools/StaB-ddG, a git submodule; weights inside)
#   BL_CACHE             weights cache root; TORCH_HOME / HF_HOME are placed under it
#                        (default: ~/.cache)
#   BL_OFFLINE=1         set TRANSFORMERS/HF offline flags (for compute nodes without internet;
#                        run `python pipeline/fetch_weights.py` once on a login node first)
#   BL_ROSETTA_PYTHON    interpreter with PyRosetta (optional; only for input relax / window relax)
#   BL_BOLTZ_PYTHON      interpreter with Boltz (optional; Boltz is disabled in the pipeline)
#   BL_CONDA_ENVS        parent dir used to guess the optional rosetta/boltz interpreters
#                        (default: parent of the running env)
def _env_path(var: str, default) -> Path:
    return Path(os.environ.get(var) or default).expanduser()


SCRIPTS_DIR     = _env_path("BL_SCRIPTS",         REPO_ROOT / "tools" / "scripts")
THERMOMPNN_DIR  = _env_path("BL_THERMOMPNN_DIR",  REPO_ROOT / "tools" / "ThermoMPNN")
PROTEINMPNN_DIR = _env_path("BL_PROTEINMPNN_DIR", REPO_ROOT / "tools" / "ProteinMPNN")
STABDDG_DIR     = _env_path("BL_STABDDG_DIR",     REPO_ROOT / "tools" / "StaB-ddG")
CONDA_ENVS_DIR  = _env_path("BL_CONDA_ENVS",      Path(sys.prefix).parent)
CACHE_DIR       = _env_path("BL_CACHE",           Path.home() / ".cache")


def tool_python(tool: str = "") -> str:
    """Interpreter for a model call. Everything uses the single bindopt env
    (BL_PYTHON or the running interpreter) except the two optional extras."""
    if tool in ("rosetta", "boltz"):
        override = os.environ.get(f"BL_{tool.upper()}_PYTHON")
        return override or str(CONDA_ENVS_DIR / tool / "bin" / "python")
    return os.environ.get("BL_PYTHON") or sys.executable


def tool_env(python: str | None = None) -> dict:
    """Environment for a model subprocess: the interpreter's bin dir first on PATH
    (AbNatiV needs `hmmscan` from the env) and its lib/ first on LD_LIBRARY_PATH, tool
    checkouts exported for the entrypoint scripts, caches under BL_CACHE, and optional
    offline flags."""
    env = dict(os.environ)
    bin_dir = os.path.dirname(python or tool_python())
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    # Without `conda activate`, the system libstdc++ shadows the env's newer one
    # (pandas/scipy then fail with "GLIBCXX_3.4.29 not found"): put the env's lib/ first.
    lib_dir = os.path.join(os.path.dirname(bin_dir), "lib")
    if os.path.isdir(lib_dir):
        env["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["THERMOMPNN_DIR"] = str(THERMOMPNN_DIR)
    env["BL_PROTEINMPNN_DIR"] = str(PROTEINMPNN_DIR)
    env["STABDDG_DIR"] = str(STABDDG_DIR)
    env.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    env.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    if os.environ.get("BL_OFFLINE") == "1":
        env.update(TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    return env


def resolve_repo_path(p: str | Path) -> Path:
    """Resolve a (possibly relative) path against the repo root.
    Absolute paths and ~ are honoured as-is; relative ones hang off REPO_ROOT,
    so configs can ship portable relative paths like `examples/egfr_scfv/complex.pdb`."""
    pp = Path(p).expanduser()
    return pp if pp.is_absolute() else (REPO_ROOT / pp)


def load_yaml(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_config(config_path: str | Path) -> dict:
    """Load campaign.yaml and overlay the live control/priorities.yaml.

    The control file is what teammates edit while the loop runs; values there
    win over campaign.yaml so a breakthrough can be injected without a restart.
    """
    cfg = load_yaml(config_path)
    _resolve_paths(cfg)
    work = work_dir(cfg)
    prio = work / "control" / "priorities.yaml"
    if prio.exists():
        overlay = load_yaml(prio)
        cfg.setdefault("objectives", {}).update(overlay.get("objectives", {}))
        cfg.setdefault("generators", {}).update(overlay.get("generators", {}))
        for k in ("explore_fraction", "round_budget", "focus_note"):
            if k in overlay:
                cfg[k] = overlay[k]
    return cfg


# Repo-internal file keys: shipped relative in the config, resolved to absolute
# here so downstream consumers (subprocess args, open(), …) get real paths.
_REPO_PATH_KEYS = [("parent", "scfv_fasta"), ("target", "complex_pdb"),
                   ("target", "antigen_fasta"), ("target", "s492r_complex_pdb")]


def _resolve_paths(cfg: dict) -> None:
    """In-place: turn portable relative paths in the config into absolute ones
    (resolved against REPO_ROOT)."""
    for sec, key in _REPO_PATH_KEYS:
        val = cfg.get(sec, {}).get(key)
        if val and "/path/to/" not in str(val):
            cfg[sec][key] = str(resolve_repo_path(val))


def use_stabddg(cfg: dict) -> bool:
    """StaB-ddG binding signal in phase2: on unless `pipeline.use_stabddg: false`."""
    return bool((cfg.get("pipeline") or {}).get("use_stabddg", True))


def site_cfg(cfg: dict) -> dict:
    """The active `sites:` entry: cfg["site"] if set, else "rosa" (legacy name), else the
    first entry. Lets a generic config use any site name (e.g. `default`)."""
    sites = cfg.get("sites") or {}
    name = cfg.get("site")
    if name in sites:
        return sites[name]
    return sites.get("rosa") or (next(iter(sites.values())) if sites else {})


def work_dir(cfg: dict) -> Path:
    return resolve_repo_path(cfg["paths"]["work_dir"])


def relaxed_complex_pdb(cfg: dict) -> str:
    """Return the Rosetta-relaxed WT complex PDB if it exists, else the raw complex_pdb.
    FastRelax output is written next to the input as {stem}_relaxed.pdb by
    slurm/relax_input.sbatch. Using the relaxed structure improves FoldX ΔΔG
    accuracy and gives ESM-IF / ProteinMPNN a clash-free geometry."""
    raw = cfg["target"]["complex_pdb"]
    stem = raw[:-4] if raw.endswith(".pdb") else raw
    relaxed = stem + "_relaxed.pdb"
    return relaxed if Path(relaxed).exists() else raw


def control_dir(cfg: dict) -> Path:
    return work_dir(cfg) / "control"


def stop_requested(cfg: dict) -> bool:
    return (control_dir(cfg) / "STOP").exists()


def pause_requested(cfg: dict) -> bool:
    return (control_dir(cfg) / "PAUSE").exists()


def seed_inbox(cfg: dict) -> list[Path]:
    d = control_dir(cfg) / "seeds"
    d.mkdir(parents=True, exist_ok=True)
    return [p for p in d.iterdir() if p.suffix.lower() in (".pdb", ".fasta", ".fa")]


def design_id(*parts) -> str:
    """Stable content hash -> idempotency. Re-running a unit is a no-op."""
    h = hashlib.sha1("::".join(str(p) for p in parts).encode()).hexdigest()
    return h[:12]


def get_logger(name: str) -> logging.Logger:
    lg = logging.getLogger(name)
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s",
                                         "%H:%M:%S"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
    return lg


def seconds_until(deadline_epoch: float | None) -> float:
    if not deadline_epoch:
        return float("inf")
    return deadline_epoch - time.time()
