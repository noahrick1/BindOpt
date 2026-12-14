#!/usr/bin/env python3
"""Campaign config validation — catch mistakes before a GPU job is submitted.

A wrong chain id or a missing input file used to surface hours into a SLURM run
("No CA atoms found for chain X"). This module checks the config against the
actual input files up front. It needs only PyYAML (no GPU, no model weights), so it
also runs in mock mode and in CI.

    python pipeline/config_check.py --config examples/egfr_scfv/campaign.yaml   # exit 1 on errors
    from config_check import validate_config
    errors, warnings = validate_config(cfg)

Errors  = the campaign cannot run correctly (the orchestrator refuses to start;
          override with `orchestrator.py --skip-checks`).
Warnings = it will run, but something is probably not what you want (e.g. no FoldX
          binary, so ddg_bind / ddg_stab_foldx will be absent).

In mock mode problems with real inputs (PDB, FASTA, binaries) are downgraded to warnings,
because mock runs never open them.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import common


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _writable_parent(path: Path) -> Path | None:
    """The nearest existing ancestor of `path` (path itself if it exists), or None."""
    p = path
    while not p.exists():
        if p.parent == p:
            return None
        p = p.parent
    return p


def _check_core_image(cfg: dict, sched: str, errors: list, warnings: list) -> None:
    """When the workers run in the core container image: a runtime exists, the image is pulled
    (apptainer/singularity), and SLURM pilots are not asked to use docker."""
    import containers
    try:
        spec = containers.core_spec(cfg)
    except containers.ContainerError as e:
        errors.append(str(e))
        return
    if spec is None:
        return
    rt = containers.find_runtime()
    if rt is None:
        errors.append("the core image is enabled but no container runtime was found "
                      "(apptainer, singularity, docker or podman); install one or set BL_CONTAINER_RUNTIME")
        return
    if sched == "slurm" and rt not in ("apptainer", "singularity"):
        errors.append(f"SLURM pilots need apptainer or singularity to run the core image, found {rt}; "
                      "use --scheduler local or set BL_CONTAINER_RUNTIME")
    try:
        img = containers.image_for(rt, spec["image"])
    except containers.ContainerError as e:
        errors.append(str(e))
        return
    if rt in ("apptainer", "singularity") and not os.path.exists(img):
        errors.append(f"core image not found at {img}: run `bindopt pull` on a node with internet access "
                      f"(image: {spec['image']})")


def validate_config(cfg: dict, mock: bool = False, scheduler: str | None = None,
                    container=None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) as lists of human-readable, actionable strings.

    `scheduler` is the CLI override (--scheduler); default: sites.<site>.scheduler, else slurm.
    `container` is the CLI override (--container [IMAGE]); default: sites.<site>.container."""
    errors: list[str] = []
    warnings: list[str] = []
    if container is not None:
        cfg = dict(cfg, _container_override=container)

    def real_problem(msg: str) -> None:
        """A problem with real-mode inputs: an error normally, a warning in mock mode."""
        (warnings if mock else errors).append(msg)

    # ---- required structure ------------------------------------------------
    parent = cfg.get("parent") or {}
    target = cfg.get("target") or {}
    for sec, key in (("parent", "heavy_chain"), ("target", "complex_pdb"),
                     ("target", "antigen_chain")):
        if not (cfg.get(sec) or {}).get(key):
            errors.append(f"missing `{sec}.{key}` in the config")
    if not (cfg.get("paths") or {}).get("work_dir"):
        errors.append("missing `paths.work_dir` in the config")

    # ---- structure: PDB, chains, lengths ---------------------------------
    chains: dict = {}
    pdb = target.get("complex_pdb")
    if pdb:
        pdb_path = common.resolve_repo_path(pdb)
        if not pdb_path.is_file():
            real_problem(f"target.complex_pdb not found: {pdb_path}")
        else:
            import structure  # lazy: pure stdlib, but keep import cost off the error path
            try:
                chains = structure.chain_residues(str(pdb_path))
            except Exception as e:  # noqa: BLE001  (malformed PDB)
                real_problem(f"cannot read {pdb_path}: {e}")
            if pdb_path.is_file() and not chains:
                real_problem(f"no ATOM records found in {pdb_path}")

    ab, ag = parent.get("heavy_chain"), target.get("antigen_chain")
    if chains:
        avail = ", ".join(f"{c} ({len(r)} aa)" for c, r in sorted(chains.items()))
        for label, ch in (("parent.heavy_chain", ab), ("target.antigen_chain", ag)):
            if ch and ch not in chains:
                errors.append(f"{label}={ch!r} is not a chain in the PDB; available: {avail}")
        if ab and ag and ab == ag:
            errors.append(f"parent.heavy_chain and target.antigen_chain are both {ab!r}; "
                          f"antibody and antigen must be different chains")

    ab_res = chains.get(ab, [])
    vh = parent.get("vh_length")
    if vh is not None:
        if not (isinstance(vh, int) and not isinstance(vh, bool)) or vh <= 0:
            errors.append(f"parent.vh_length must be a positive integer, got {vh!r}")
        elif ab_res and vh > len(ab_res):
            errors.append(f"parent.vh_length={vh} is longer than chain {ab} ({len(ab_res)} aa)")

    # ---- reference FASTA vs PDB chain -------------------------------------
    fasta = parent.get("scfv_fasta")
    if fasta:
        fp = common.resolve_repo_path(fasta)
        if not fp.is_file():
            warnings.append(f"parent.scfv_fasta not found: {fp} (gap check skipped)")
        elif ab_res and pdb and common.resolve_repo_path(pdb).is_file():
            try:
                import prep_structure
                gap = prep_structure.check_gaps(str(common.resolve_repo_path(pdb)), ab, str(fp))
                if gap["missing"]:
                    warnings.append(
                        f"chain {ab} is missing {len(gap['missing'])} residue(s) vs the FASTA "
                        f"(e.g. ref index {gap['missing'][0][0] + 1}); consider "
                        f"`python pipeline/prep_structure.py` to fill the gaps")
                elif not gap.get("length_match", True):
                    warnings.append(f"chain {ab} sequence does not match {fp.name} "
                                    f"(PDB {len(gap['pdb_seq'])} aa vs FASTA {len(gap['ref_seq'])} aa)")
            except Exception as e:  # noqa: BLE001
                warnings.append(f"could not compare chain {ab} with {fp.name}: {e}")

    # ---- constraints / search space ------------------------------------------
    con = cfg.get("constraints") or {}
    lo, hi = con.get("min_mutations"), con.get("max_mutations")
    if lo is not None and hi is not None and _num(lo) and _num(hi):
        if lo < 1:
            errors.append(f"constraints.min_mutations must be >= 1, got {lo}")
        if lo > hi:
            errors.append(f"constraints.min_mutations ({lo}) > max_mutations ({hi})")
    dms = ((cfg.get("pipeline") or {}).get("propose") or {}).get("esmif_dms") or {}
    sizes = dms.get("combo_sizes")
    if sizes and hi is not None and _num(hi) and min(sizes) > hi:
        errors.append(f"every pipeline.propose.esmif_dms.combo_sizes entry exceeds "
                      f"constraints.max_mutations={hi}; no design can be proposed")
    excl = dms.get("exclude_positions") or []
    if any(not isinstance(p, int) or isinstance(p, bool) for p in excl):
        errors.append("pipeline.propose.esmif_dms.exclude_positions must be a list of integers "
                      "(PDB residue numbers)")
    elif excl and ab_res:
        present = {r[0] for r in ab_res}
        outside = [p for p in excl if p not in present]
        if len(outside) == len(excl):
            warnings.append(f"none of exclude_positions exist in chain {ab} "
                            f"(residue numbers {ab_res[0][0]}..{ab_res[-1][0]}); "
                            f"is the linker numbering right?")
        elif outside:
            warnings.append(f"{len(outside)} exclude_positions are not in chain {ab}: "
                            f"{outside[:6]}{'...' if len(outside) > 6 else ''}")

    # ---- objective weights (the scorer renormalizes, so sum != 1 is only a warning)
    w = (cfg.get("objectives") or {}).get("weights") or {}
    if w:
        bad = [k for k, v in w.items() if not _num(v) or v < 0]
        if bad:
            errors.append(f"objectives.weights must be non-negative numbers; bad: {', '.join(bad)}")
        elif sum(w.values()) <= 0:
            errors.append("objectives.weights are all zero; the score would be 0 for every design")
        elif abs(sum(w.values()) - 1.0) > 1e-6:
            warnings.append(f"objectives.weights sum to {sum(w.values()):g}, not 1 "
                            f"(they are used as relative weights)")

    # ---- work dir ----------------------------------------------------------
    wd = (cfg.get("paths") or {}).get("work_dir")
    if wd:
        anc = _writable_parent(common.resolve_repo_path(wd))
        if anc is None or not os.access(anc, os.W_OK):
            errors.append(f"paths.work_dir={wd!r}: no writable parent directory "
                          f"({anc or 'none exists'})")

    # ---- real-mode runtime: scheduler site, FoldX, interpreter --------------
    if not mock:
        site = common.site_cfg(cfg)
        if not site and (scheduler or "slurm") != "local":
            errors.append("no `sites:` entry in the config (needs max_gpu_pilots / max_cpu_pilots)")
        elif not site:
            pass                                # local scheduler: the site block is optional
        else:
            sched = scheduler or site.get("scheduler", "slurm")
            if sched not in ("slurm", "local"):
                errors.append(f"scheduler must be 'slurm' or 'local', got {sched!r}")
            elif sched == "slurm":
                for k in ("max_gpu_pilots", "max_cpu_pilots"):
                    v = site.get(k)
                    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                        errors.append(f"sites.<site>.{k} must be a non-negative integer, got {v!r}")
            else:
                g = site.get("gpus")
                if g is not None and (not isinstance(g, list) or any(
                        not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in g)):
                    errors.append(f"sites.<site>.gpus must be a list of GPU indices like [0, 1], got {g!r}")
        _check_core_image(cfg, scheduler or (site.get("scheduler") if site else None) or "slurm",
                          errors, warnings)
        fx = (site.get("foldx_binary") if site else "") or os.environ.get("BL_FOLDX_BINARY", "")
        if fx:
            if not (os.path.isfile(fx) and os.access(fx, os.X_OK)):
                errors.append(f"FoldX binary is not an executable file: {fx} "
                              f"(fix sites.<site>.foldx_binary / $BL_FOLDX_BINARY or leave both empty)")
        else:
            warnings.append("no FoldX binary configured: ddg_bind and ddg_stab_foldx will be absent "
                            "(scoring renormalizes over the remaining signals)")
        us = (cfg.get("pipeline") or {}).get("use_stabddg", True)
        if not isinstance(us, bool):
            errors.append(f"pipeline.use_stabddg must be true or false, got {us!r}")
        elif us:
            if not (common.STABDDG_DIR / "model_ckpts" / "stabddg.pt").exists():
                errors.append(f"pipeline.use_stabddg is on but the StaB-ddG checkpoint is missing (it is on by default; set it to false to run without): "
                              f"{common.STABDDG_DIR / 'model_ckpts' / 'stabddg.pt'} "
                              f"(run `git submodule update --init`, or set BL_STABDDG_DIR)")
        bp = os.environ.get("BL_PYTHON")
        if bp and not os.path.isfile(bp):
            errors.append(f"$BL_PYTHON points to a missing interpreter: {bp}")

    return errors, warnings


def format_report(errors: list[str], warnings: list[str]) -> str:
    lines = [f"  [ERROR] {e}" for e in errors] + [f"  [warn]  {w}" for w in warnings]
    lines.append(f"config check: {len(errors)} error(s), {len(warnings)} warning(s)")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate a BindOpt campaign config.")
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--mock", action="store_true", help="treat real-input problems as warnings")
    ap.add_argument("--scheduler", choices=["slurm", "local"], default=None)
    args = ap.parse_args()
    cfg = common.load_yaml(args.config)
    errors, warnings = validate_config(cfg, mock=args.mock, scheduler=args.scheduler)
    print(f"config: {args.config}")
    print(format_report(errors, warnings))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
