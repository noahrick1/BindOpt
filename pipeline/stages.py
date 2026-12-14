"""Pipeline stages for ANTIBODY AFFINITY MATURATION (Cetuximab/EGFR).

Pipeline (funnel; see docs/PIPELINE.md):

  propose (GPU):      ESM-IF deep-mutational scan of the fixed Ab-Ag complex (cached per
                      parent PDB) -> combinatorial sampling of beneficial singles ->
                      zero-model-load pre-filters (add_wt floor, liability gates,
                      near-duplicate suppression) -> phase1 tasks. Refine/rescan modes
                      extend known winners from the cached landscape.
  phase1:             sequence liability rules + AntiBERTa2 plausibility + hard gates;
                      stores survivors as `phase1_done` ranked by phase1_score. Emits NO
                      phase2 task -- the orchestrator's scheduling cycle injects them.
  phase2_batch (GPU): N variants per task, one model load each: FoldX BuildModel
                      (ddg_bind, ddg_stab_foldx), ThermoMPNN, StaB-ddG (optional,
                      pipeline.use_stabddg), AbNatiV, ESM-2, ESM-IF and
                      ProteinMPNN complex log-likelihood (the AbBiBench-best affinity
                      rankers). (`phase2` = older per-variant path, no longer enqueued.)
  score (CPU):        finalize the multi-objective composite, write the leaderboard.

MOCK MODE runs the whole loop with no GPU/weights (smoke test + fallback).
Real branches call model entrypoints in tools/scripts/ with the single bindopt
interpreter (common.tool_python / common.tool_env). A missing signal is returned as
absent (None), never faked: scoring renormalizes over what is present.
"""
from __future__ import annotations
import hashlib as _hashlib
import json
import math
import os
import random
import re
import subprocess
import time as _time

import common
import models
import scoring
from common import design_id
from taskdb import DONE, FILTERED, PHASE1_DONE

_AA = "ACDEFGHIKLMNPQRSTVWY"


def _run(cmd: str):
    subprocess.run(cmd, shell=True, check=True, env=common.tool_env())


def _finite(x) -> bool:
    """True iff x is a real, finite number (not None / NaN / inf / non-numeric)."""
    try:
        return math.isfinite(x)
    except TypeError:
        return False


# ── Landscape registry ────────────────────────────────────────────────────────
# Each DMS scan (WT or rescan from a mutant) is registered with a stable key
# derived from the parent PDB path.  Variants carry this key so phase2_batch
# can apply mutations against the correct parent sequence and backbone.

def _landscape_key(parent_pdb: str) -> str:
    return _hashlib.md5(parent_pdb.encode()).hexdigest()[:10]


def _register_landscape(work_dir, parent_pdb: str, landscape_file: str,
                        parent_seq: str) -> str:
    """Record a landscape scan in the registry JSON.  Returns the key."""
    key = _landscape_key(str(parent_pdb))
    reg_path = os.path.join(str(work_dir), "tmp", "landscape_registry.json")
    try:
        with open(reg_path) as f:
            reg = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        reg = {}
    reg[key] = {
        "file":       landscape_file,
        "parent_pdb": str(parent_pdb),
        "parent_seq": parent_seq,
        "saved_at":   _time.time(),
    }
    reg["_latest"] = key
    with open(reg_path, "w") as f:
        json.dump(reg, f, indent=2)
    return key


def _lookup_landscape(work_dir, key: str = None) -> dict:
    """Return registry entry for *key* (or the latest scan if key is None).

    Returns {} when the registry doesn't exist or the key is missing.
    The returned dict includes a 'key' field for convenience.
    """
    reg_path = os.path.join(str(work_dir), "tmp", "landscape_registry.json")
    try:
        with open(reg_path) as f:
            reg = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    if key is None:
        key = reg.get("_latest")
    if not key:
        return {}
    entry = dict(reg.get(key, {}))
    if entry:
        entry["key"] = key
    return entry


def _batch_esmif_scores(cfg, complex_pdb, chain, input_file, output_file):
    """Batch ESM-IF complex log-likelihood for a whole shard in ONE model load
    (no per-variant reload). Reads {id, muts} lines; returns {id: ll} for variants
    that scored to a finite value (failures absent -> scoring renormalizes)."""
    from models import _SCRIPTS_DIR, _TOOL_PYTHON
    py_bin = _TOOL_PYTHON["esmif"]
    batch_script = os.path.join(_SCRIPTS_DIR, "batch_complex_ll.py")
    cmd = (
        f"{py_bin} {batch_script} --tool esmif "
        f"--complex {complex_pdb} --chain {chain} "
        f"--input {input_file} --output {output_file}"
    )
    _run(cmd)
    scores = {}
    with open(output_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if _finite(r.get("ll")):
                scores[r["id"]] = r["ll"]
    return scores


def _batch_proteinmpnn_scores(cfg, complex_pdb, design_chain, input_file, output_file, n_passes=8):
    """Batch ProteinMPNN complex LL (CORRECT per-variant, seed-averaged) for a shard.
    One model load; mutations applied via --path_to_fasta with the verified
    designed-chain-first chain order. Returns {id: ll} for finite scores.

    The batch script calls the ProteinMPNN checkout ($BL_PROTEINMPNN_DIR, a git
    submodule) with the same interpreter as the rest of the pipeline."""
    from models import _SCRIPTS_DIR, _TOOL_PYTHON
    py_bin = _TOOL_PYTHON["proteinmpnn"]
    script = os.path.join(_SCRIPTS_DIR, "batch_proteinmpnn_complex_ll.py")
    cmd = (
        f"{py_bin} {script} "
        f"--complex {complex_pdb} --design_chain {design_chain} "
        f"--input {input_file} --output {output_file} --n_passes {n_passes}"
    )
    _run(cmd)
    scores = {}
    with open(output_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if _finite(r.get("ll")):
                scores[r["id"]] = r["ll"]
    return scores


def _extend_seed(seed_muts, landscape_path, constraints, n_out, repeats):
    """Generate variants by extending a known-good mutation set with additional beneficial
    singles from the saved singles landscape (written by every DMS scan to a fixed path).

    seed_muts is held fixed; we sample 1-N more singles whose positions don't collide
    and whose WT delta_wt > 0.  Returns a list of mutation lists, or [] if the
    landscape isn't available yet (first-ever run) or no beneficial extras exist.
    """
    singles = {}
    try:
        with open(landscape_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                delta = rec.get("delta_wt")
                if delta is not None:
                    singles[rec["mut"]] = delta
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return []

    if not singles:
        return []

    min_muts = constraints.get("min_mutations", 5)
    max_muts = constraints.get("max_mutations", 15)
    seed_positions = {int(m[1:-1]) for m in seed_muts if len(m) >= 3}
    max_add = max_muts - len(seed_muts)

    if max_add <= 0:
        return []

    # Beneficial singles that don't collide with any seed position
    candidates = [
        (mut, delta) for mut, delta in singles.items()
        if delta > 0 and len(mut) >= 3 and int(mut[1:-1]) not in seed_positions
    ]
    if not candidates:
        return []

    min_add = max(1, min_muts - len(seed_muts))
    candidates.sort(key=lambda x: -x[1])
    weights = [max(0.01, c[1]) for c in candidates]
    rng = random.Random(",".join(sorted(seed_muts)))

    out, seen = [], set()
    for _ in range(repeats * 5):
        if len(out) >= n_out:
            break
        n_add = rng.randint(max(1, min_add), min(max_add, len(candidates)))
        chosen = rng.choices(candidates, weights=weights, k=n_add)
        seen_pos = set(seed_positions)
        extras = []
        for mut, _ in chosen:
            pos = int(mut[1:-1])
            if pos not in seen_pos:
                seen_pos.add(pos)
                extras.append(mut)
        new_muts = seed_muts + extras
        if not (min_muts <= len(new_muts) <= max_muts):
            continue
        key = tuple(sorted(new_muts))
        if key not in seen:
            seen.add(key)
            out.append(new_muts)

    return out[:n_out]


def _crossover_seeds(parents: list, landscape_path: str, constraints: dict, n_out: int = 20) -> list:
    """Generate crossover variants by merging mutation sets from pairs of top-scored parents.

    For each pair: combine mutation sets, resolving position conflicts in favour of the
    higher-scoring parent. Extend with beneficial singles from the DMS landscape if the
    combined set falls below min_mutations. Trim to max_mutations keeping highest ΔLL singles.
    Returns a list of mutation lists (ready to enqueue as phase1 tasks at priority=1).
    """
    import itertools as _it

    singles_map: dict = {}
    try:
        with open(landscape_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                delta = rec.get("delta_wt")
                if delta is not None:
                    singles_map[rec["mut"]] = delta
    except FileNotFoundError:
        pass

    min_muts = constraints.get("min_mutations", 5)
    max_muts = constraints.get("max_mutations", 15)

    out, seen = [], set()
    for p1, p2 in _it.combinations(parents, 2):
        if len(out) >= n_out:
            break
        m1 = [m for m in (p1.get("seq") or "").split(",") if m]
        m2 = [m for m in (p2.get("seq") or "").split(",") if m]
        if not m1 or not m2:
            continue

        s1 = p1.get("score") or 0.0
        s2 = p2.get("score") or 0.0
        pos_map: dict = {}
        for m, s in [(mm, s1) for mm in m1] + [(mm, s2) for mm in m2]:
            pos = int(m[1:-1])
            if pos not in pos_map or s > pos_map[pos][1]:
                pos_map[pos] = (m, s)
        combined = [v[0] for v in pos_map.values()]

        if len(combined) > max_muts:
            combined.sort(key=lambda m: singles_map.get(m, 0.0), reverse=True)
            combined = combined[:max_muts]

        if len(combined) < min_muts and singles_map:
            occupied = {int(m[1:-1]) for m in combined}
            candidates = sorted(
                [(m, d) for m, d in singles_map.items()
                 if d > 0 and len(m) >= 3 and int(m[1:-1]) not in occupied],
                key=lambda x: x[1], reverse=True,
            )
            for m, _ in candidates:
                combined.append(m)
                if len(combined) >= min_muts:
                    break

        if not (min_muts <= len(combined) <= max_muts):
            continue
        key = tuple(sorted(combined))
        if key not in seen:
            seen.add(key)
            out.append(combined)

    return out


def _sample_combos_from_landscape(landscape_path, constraints, dms_cfg, n_generate):
    """Sample mutation combos from a cached singles landscape without re-running DMS.

    Used after the first DMS scan has populated singles_landscape.jsonl — all
    subsequent propose tasks in the same campaign skip the expensive ESM-IF model
    load and sample combos in pure Python (~seconds vs ~30 min).

    Returns a list of mutation lists (each is one combo), or [] if the landscape is
    missing or has too few beneficial positions to meet min_mutations.
    """
    exclude = set(dms_cfg.get("exclude_positions", []))
    keep_wt = dms_cfg.get("keep_better_than_wt", True)
    min_muts = constraints.get("min_mutations", 5)
    max_muts = constraints.get("max_mutations", 15)
    combo_sizes = [s for s in dms_cfg.get("combo_sizes", [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
                   if min_muts <= s <= max_muts]
    if not combo_sizes:
        combo_sizes = [min_muts]

    # Load singles; keep the best mutation (highest delta_wt) per position.
    pos_best = {}  # pos -> (mut_str, delta_wt)
    try:
        with open(landscape_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mut = rec.get("mut", "")
                delta = rec.get("delta_wt")
                if not mut or len(mut) < 3 or delta is None:
                    continue
                pos = int(mut[1:-1])
                if pos in exclude:
                    continue
                if keep_wt and delta <= 0:
                    continue
                if pos not in pos_best or delta > pos_best[pos][1]:
                    pos_best[pos] = (mut, delta)
    except FileNotFoundError:
        return []

    if len(pos_best) < min_muts:
        return []

    pos_list = sorted(pos_best.keys())
    pos_muts    = [pos_best[p][0] for p in pos_list]
    pos_weights = [max(0.01, pos_best[p][1]) for p in pos_list]

    rng = random.Random(landscape_path)
    out, seen = [], set()

    for _ in range(n_generate * 20):
        if len(out) >= n_generate:
            break
        size = rng.choice(combo_sizes)
        if size > len(pos_list):
            continue
        # Weighted sampling with replacement; deduplicate by position index.
        drawn = rng.choices(range(len(pos_list)), weights=pos_weights, k=size * 3)
        seen_i, combo = set(), []
        for i in drawn:
            if i not in seen_i:
                seen_i.add(i)
                combo.append(pos_muts[i])
            if len(combo) >= size:
                break
        if not (min_muts <= len(combo) <= max_muts):
            continue
        key = tuple(sorted(combo))
        if key not in seen:
            seen.add(key)
            out.append(list(combo))

    return out[:n_generate]


def _mock_variant(boost=0.0):
    """A plausible mutated-scFv variant with metrics; boost simulates refinement."""
    n_mut = random.randint(5, 11)
    muts = [f"{random.choice(_AA)}{random.randint(1,240)}{random.choice(_AA)}" for _ in range(n_mut)]
    b = boost
    return muts, {
        "n_mut": n_mut,
        "esmif_ll":               round(random.uniform(-2.2, -0.8) + b, 3),
        "proteinmpnn_ll":         round(random.uniform(-2.2, -0.8) + b, 3),
        "ddg_bind":               round(random.uniform(2.0, -5.0) - 3 * b, 2),
        "stabddg":                round(random.uniform(3.0, -1.0) - 1.5 * b, 2),
        "iptm":                   round(min(0.9, random.uniform(0.45, 0.8) + b), 3),
        "af2_pae":                round(max(3.0, random.uniform(15.0, 3.0) - 5 * b), 2),
        "epitope_dsasa":          round(random.uniform(40, -140) - 40 * b, 1),
        "plausibility":           round(random.uniform(-0.95, -0.45) + 0.1 * b, 3),
        "plm_ll":                 round(random.uniform(-3.5, -1.2) + b, 2),
        "esm2_pll":               round(random.uniform(-3.5, -1.2) + b, 2),
        "ddg_stab":               round(random.uniform(2.0, -2.5) - b, 2),
        "ddg_stab_foldx":         round(random.uniform(2.0, -2.5) - b, 2),
        "ab_nativeness":          round(min(0.98, random.uniform(0.4, 0.9) + 0.1 * b), 3),
        "tap_flags":              random.choice([0, 0, 1, 1, 2, 3]),
        "plausibility_percentile": round(random.uniform(0.05, 0.95), 2),
    }


# ---- stages: (task, cfg, db, mock) -> list[(next_stage, payload)] ----------
def propose(task, cfg, db, mock):
    """ESM-IF DMS + masked-LM sampling -> candidate mutation sets."""
    p = task["payload"]
    boost = 0.15 if p.get("mode") == "refine" else 0.0
    if mock:
        out = []
        for _ in range(p.get("n", 3)):
            did = design_id(task["id"], random.random())
            muts, metrics = _mock_variant(boost)
            out.append(("phase1", {"variant": did, "muts": muts, "metrics": metrics,
                                   "round": task["round"], "parent": p.get("seed_variant_id"),
                                   "origin": p.get("method", "esmif_dms")}))
        return out
    # ---- REAL: ESM-IF DMS ----
    import tempfile
    cx = common.relaxed_complex_pdb(cfg)  # use Rosetta-relaxed WT if available
    chain = cfg["parent"]["heavy_chain"]
    constraints = cfg.get("constraints", {})
    dms_cfg = p.get("esmif_dms", cfg.get("pipeline", {}).get("propose", {}).get("esmif_dms", {}))
    combo_sizes = ",".join(str(s) for s in dms_cfg.get("combo_sizes", [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]))
    repeats = dms_cfg.get("repeats_per_combo", 8)
    max_pos = dms_cfg.get("max_scan_position", None)
    n_out = p.get("n", cfg.get("pipeline", {}).get("propose", {}).get("candidates_per_round", 500))
    keep_fraction = cfg.get("pipeline", {}).get("phase1_filter", {}).get("add_wt_keep_fraction", 1.0)
    # Generate extra candidates so the add_wt soft filter has a pool to cut from.
    # e.g. keep_fraction=0.7: generate ceil(n_out/0.7)=715 combos, keep top 500 by add_wt.
    n_generate = int(n_out / keep_fraction) if keep_fraction < 1.0 else n_out

    # saprot_sample is listed in campaign.yaml methods but not yet implemented;
    # all proposal falls through to ESM-IF DMS for now.
    from models import _SCRIPTS_DIR, _TOOL_PYTHON
    import subprocess

    tmp_dir = common.work_dir(cfg) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # REFINE MODE: extend a known-good seed using the cached singles landscape
    # instead of re-running the full DMS scan.  The landscape is written by every
    # explore DMS run to a fixed path (singles_landscape.jsonl in the work tmp dir),
    # so it is available from round 1 onward.  Falls through to the full DMS scan
    # if the landscape is missing (round 0) or produces no valid extensions.
    if p.get("mode") == "refine" and p.get("seed_muts"):
        # Use the registry to find the latest landscape (WT or rescan) and its parent.
        _refine_info = _lookup_landscape(common.work_dir(cfg),
                                        key=p.get("landscape_key") or None)
        _refine_lkey = _refine_info.get("key")
        _refine_parent = _refine_info.get("parent_pdb") or str(cx)
        landscape_path = _refine_info.get("file") or str(tmp_dir / "singles_landscape.jsonl")
        n_candidates = max(repeats, p.get("n", 1) * repeats)
        extended = _extend_seed(p["seed_muts"], landscape_path, constraints,
                                n_out=n_candidates, repeats=repeats)
        if extended:
            # Apply mutations against the landscape's own parent (may differ from WT).
            refine_parent_seq = models.read_chain_seq_from_pdb(_refine_parent, chain)
            out = []
            for muts in extended:
                try:
                    seq = models.apply_mutations(refine_parent_seq, muts)
                except ValueError:
                    continue
                did = design_id(task["id"], str(sorted(muts)))
                out.append(("phase1", {
                    "variant": did, "muts": muts, "seq": seq,
                    "metrics": {"n_mut": len(muts)},
                    "round": task["round"],
                    "parent": p.get("seed_variant_id"),
                    "origin": "extend_seed",
                    "landscape_key": _refine_lkey,
                }))
            if out:
                return out
        # No landscape yet or no valid extensions — fall through to full DMS scan.

    # RESCAN MODE: re-scan the DMS landscape on the FoldX mutant PDB of the current
    # best design.  Each scan is saved to singles_landscape_{key}.jsonl and registered
    # in landscape_registry.json so extend_seed and phase2_batch use the correct parent.
    _rescan_pdb = p.get("rescan_pdb") if p.get("mode") == "rescan" else None
    if _rescan_pdb:
        if not os.path.exists(_rescan_pdb):
            raise FileNotFoundError(f"rescan_pdb not found: {_rescan_pdb}")
        cx = _rescan_pdb  # override complex reference for the DMS scan below

    # The effective scan parent is cx (after any rescan override).
    # Compute a stable key from it so each parent gets its own landscape file.
    _scan_parent = str(cx)
    _lkey = _landscape_key(_scan_parent)

    models.preflight_check(cfg)

    # Write tmpfile under the work dir (shared filesystem, visible from every pilot)
    # -- NOT the compute node's local /tmp or /scratch.
    tmpfile = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, dir=str(tmp_dir))
    tmpfile.close()

    python_bin = _TOOL_PYTHON["esmif"]
    script = os.path.join(_SCRIPTS_DIR, "dms_scan.py")

    # Singles landscape file — keyed by parent PDB so rescan never overwrites the WT scan.
    # singles_landscape.jsonl is kept as a copy of the latest for backward compat.
    singles_file = str(tmp_dir / f"singles_landscape_{_lkey}.jsonl")
    _meta_file_keyed = str(tmp_dir / f"singles_landscape_meta_{_lkey}.json")
    keep_wt = str(dms_cfg.get("keep_better_than_wt", True)).lower()
    # framework-only run: positions to skip in the DMS scan (CDR + linker)
    excl = ",".join(str(x) for x in dms_cfg.get("exclude_positions", []))

    cmd = (
        f"{python_bin} {script} "
        f"--complex {cx} --chain {chain} "
        f"--combo_sizes {combo_sizes} --repeats {repeats} "
        f"--keep_better_than_wt {keep_wt} "
        f"--n_output {n_generate} "
        f"{f'--max_position {max_pos} ' if max_pos else ''}"
        f"{f'--exclude_positions {excl} ' if excl else ''}"
        f"--singles_output {singles_file} "
        f"--output {tmpfile.name}"
    )
    cleanup = [tmpfile.name]

    # Landscape mode: batch-shard variants across GPU pilots for parallel ESM-IF scoring.
    obj_filters = cfg.get("objectives", {}).get("filters", {})
    landscape_mode = float(obj_filters.get("plausibility_min_percentile",
                            cfg.get("pipeline", {}).get("phase1_filter", {}).get(
                                "keep_top_fraction", 0.2))) <= 0.0

    try:
        # --- DMS SCAN CACHING ---
        # The singles landscape (per-position delta_wt) is campaign-invariant: every
        # DMS scan on the same complex produces the same result.  After the first task
        # writes it, all subsequent propose tasks can skip the ESM-IF model load
        # (~30 min GPU) and sample combos from the cached landscape in pure Python
        # (~seconds).  Race-safe: if two tasks start before the file exists they both
        # run the scan (idempotent); later tasks see the file and skip.
        # A metadata sidecar records which PDB was scanned; if complex_pdb changes
        # (e.g. switching from unrelaxed to relaxed) the cache is automatically invalidated.
        _use_cache = (not _rescan_pdb) and os.path.exists(singles_file) and os.path.getsize(singles_file) > 1000
        if _use_cache and os.path.exists(_meta_file_keyed):
            try:
                with open(_meta_file_keyed) as _mf:
                    _meta = json.load(_mf)
                if _meta.get("complex_pdb") != cx:
                    _use_cache = False  # PDB changed; re-run to match new reference geometry
            except Exception:
                pass
        if _use_cache:
            _cached_muts = _sample_combos_from_landscape(
                singles_file, constraints, dms_cfg, n_generate)
            if not _cached_muts:
                _use_cache = False  # landscape too sparse; fall back to DMS scan

        if _use_cache:
            with open(tmpfile.name, "w") as _f:
                for _m in _cached_muts:
                    _f.write(json.dumps({"muts": _m}) + "\n")
        else:
            _run(cmd)
            # Write metadata sidecar so future tasks know which PDB this landscape covers.
            try:
                with open(_meta_file_keyed, "w") as _mf:
                    json.dump({"complex_pdb": cx, "ts": _time.time()}, _mf)
            except Exception:
                pass

        # Register this landscape in the registry and update the latest pointer.
        # Also keep singles_landscape.jsonl as a copy of the latest for backward compat.
        parent_seq = models.read_chain_seq_from_pdb(cx, chain)
        _register_landscape(common.work_dir(cfg), _scan_parent, singles_file, parent_seq)
        try:
            import shutil as _shutil_lm
            _shutil_lm.copy2(singles_file, str(tmp_dir / "singles_landscape.jsonl"))
        except Exception:
            pass

        # Load DMS output and filter by mutation count.
        # parent_seq already read above for landscape registration.
        variants = []
        with open(tmpfile.name) as f:
            for line in f:
                v = json.loads(line.strip())
                muts = v["muts"]
                n = len(muts)
                if not (constraints.get("min_mutations", 5) <= n <= constraints.get("max_mutations", 15)):
                    continue
                did = design_id(task["id"], str(muts))
                try:
                    seq = models.apply_mutations(parent_seq, muts)
                except ValueError:
                    continue
                entry = {"id": did, "muts": muts, "seq": seq, "n_mut": n}
                # Only carry esmif_ll forward if it was actually computed (DMS additive
                # estimate or prior batch score). Defaulting to 0.0 poisons per-variant
                # phase2, which skips inverse_folding_ll when the key is already present.
                prior_ll = v.get("wt_ll", v.get("esmif_ll"))
                if prior_ll is not None:
                    entry["esmif_ll"] = prior_ll
                variants.append(entry)

        # ---- ADDITIVE ΔLL SOFT FILTER ----
        # Compute add_wt = Σ delta_wt(single) for each combo from the singles landscape.
        # Sort by add_wt descending and keep the top n_out (the requested budget).
        # Falls back gracefully if the landscape isn't written yet (round 0, refine path).
        _singles_map = {}
        try:
            with open(singles_file) as _sf:
                for _line in _sf:
                    _rec = json.loads(_line)
                    if _rec.get("delta_wt") is not None:
                        _singles_map[_rec["mut"]] = _rec["delta_wt"]
        except (FileNotFoundError, KeyError, ValueError):
            pass

        def _add_wt(muts_list):
            if not _singles_map:
                return 0.0
            return sum(_singles_map.get(m, 0.0) for m in muts_list)

        if _singles_map and keep_fraction < 1.0:
            variants.sort(key=lambda v: _add_wt(v["muts"]), reverse=True)
            variants = variants[:n_out]

        for v in variants:
            v["add_wt"] = round(_add_wt(v["muts"]), 4)

        if landscape_mode:
            # ---- LANDSCAPE BATCH MODE ----
            # Per-variant scoring reloads the ESM-IF model once PER VARIANT (~200x
            # overhead). Instead shard the combos across the GPU pilots; phase2
            # batch-scores each shard with ONE model load (dual-target ESM-IF).
            # ProteinMPNN is omitted this round: its scorer ignores the mutations
            # (constant for every variant -> no ranking signal, only dilutes ESM-IF).
            # ESM-IF is the AbBiBench primary ranker; a real per-variant ProteinMPNN
            # rejoins in a refined run.
            if not variants:
                return []
            # Free additive deltaLL reference from the singles landscape (sum of
            # single-mutation deltaLLs); logged for epistasis/calibration, NOT the ranker.
            add = {}
            try:
                with open(singles_file) as sf:
                    for line in sf:
                        srec = json.loads(line)
                        add[srec["mut"]] = srec.get("delta_wt")
            except (FileNotFoundError, KeyError, ValueError):
                add = {}

            def _add_sum(muts):
                if not add or not all(mm in add and add[mm] is not None for mm in muts):
                    return None
                return round(sum(add[mm] for mm in muts), 4)

            # Shard count = max parallelism. Decoupled from max_gpu_pilots so we can
            # spread across more GPUs than the auto-submitted pilot cap (e.g. a second, manually
            # submitted GPU pool) without over-submitting. Falls back to max_gpu_pilots if unset.
            rosa = common.site_cfg(cfg)
            n_shards = max(1, min(len(variants),
                                  int(rosa.get("phase2_n_shards",
                                               rosa.get("max_gpu_pilots", 12)))))
            out = []
            for k in range(n_shards):
                shard = variants[k::n_shards]
                if not shard:
                    continue
                shard_path = str(tmp_dir / f"shard_{task['id']}_{k}.jsonl")
                with open(shard_path, "w") as sfh:
                    for v in shard:
                        sfh.write(json.dumps({
                            "id": v["id"], "muts": v["muts"], "n_mut": v["n_mut"],
                            "add_wt": _add_sum(v["muts"]),
                        }) + "\n")
                out.append(("phase2", {"variant": f"shard_{task['id']}_{k}",
                                       "batch_shard": shard_path,
                                       "round": task["round"],
                                       "parent": p.get("seed_variant_id"),
                                       "origin": "esmif_dms"}))
            return out

        # --- PROPOSE-STAGE PRE-FILTERS (no model loading) ---

        # 1. add_wt hard floor — drop the bottom half of the pool by additive ESM-IF ΔLL.
        #    add_wt is already computed for free from the DMS landscape and is a better
        #    predictor of phase2 outcome than any sequence-only plausibility model.
        if _singles_map and len(variants) > 1:
            _add_vals = sorted(_add_wt(v["muts"]) for v in variants)
            _floor = _add_vals[len(_add_vals) // 2]
            variants = [v for v in variants if _add_wt(v["muts"]) >= _floor]

        # 2. Strict liability hard gates (pure Python, instant).
        #    These are clear developability dealbreakers that no amount of affinity
        #    improvement can overcome.
        def _hard_veto(v):
            flags = models.sequence_liability_flags(v["seq"])
            if flags.get("unpaired_cys"):           # broken disulfide network
                return True
            if flags.get("glycan_sites", 0) > 1:   # unexpected N-linked glycosylation
                return True
            if abs(flags.get("net_charge", 0.0)) > 10:  # extreme charge
                return True
            return False

        variants = [v for v in variants if not _hard_veto(v)]

        # 3. Near-duplicate suppression: skip variants whose mutation positions overlap
        #    >80% (Jaccard) with any already-scored design. Avoids re-scoring sequences
        #    effectively identical to known leaderboard entries.
        try:
            _scored_pos_sets = []
            for d in db.top(500):
                _muts = [m.strip() for m in (d.get("seq") or "").split(",") if m.strip()]
                if _muts:
                    _scored_pos_sets.append(
                        frozenset(int(re.search(r'\d+', m).group()) for m in _muts))
        except Exception:
            _scored_pos_sets = []

        def _near_dup(muts):
            if not _scored_pos_sets:
                return False
            pos = frozenset(int(re.search(r'\d+', m).group()) for m in muts)
            for sc in _scored_pos_sets:
                inter = len(pos & sc)
                union = len(pos | sc)
                if union and inter / union > 0.8:
                    return True
            return False

        if _scored_pos_sets:
            variants = [v for v in variants if not _near_dup(v["muts"])]

        origin = "rescan_dms" if _rescan_pdb else "esmif_dms"
        out = []
        for v in variants:
            out.append(("phase1", {"variant": v["id"], "muts": v["muts"],
                                   "metrics": {"n_mut": v["n_mut"], "add_wt": v.get("add_wt", 0.0)},
                                   "seq": v["seq"],
                                   "round": task["round"], "parent": p.get("seed_variant_id"),
                                   "origin": origin,
                                   "landscape_key": _lkey}))
        return out
    finally:
        for f in cleanup:
            try: os.unlink(f)
            except (FileNotFoundError, NameError): pass


def _phase1_composite(m: dict) -> float:
    """Rank proxy used to order the phase1-done pool for phase2 injection (best-first).

    Primary: additive ΔLL from the singles landscape — the best free predictor of
    whether combining these mutations helps (range ~[-5, +5] nats).
    Small liability penalty to deprioritise flagged sequences.
    """
    add = m.get("add_wt", 0.0)
    if not _finite(add):
        add = 0.0
    liability = m.get("liability_score", 0.0)
    if not _finite(liability):
        liability = 0.0
    return add - 0.05 * liability


def phase1(task, cfg, db, mock):
    """Cheap screen of EVERY candidate: plausibility + fast ddG. Keep top fraction.
    NB: ranking-vs-threshold for 'top 20%' is applied by the orchestrator/selection
    over the round; here we attach the cheap metrics and gate obvious failures."""
    p = task["payload"]
    if mock:
        m = dict(p["metrics"])
        ok, _ = scoring.passes_filters(m, cfg.get("objectives", {}).get("filters"))
        if not ok:
            db.upsert_design({"id": p["variant"], "round": p["round"], "parent": p.get("parent"),
                              "origin": p["origin"], "seq": ",".join(p["muts"]),
                              "metrics": m, "score": None, "status": "filtered"})
            db.finish(task["id"], FILTERED)
            return []
        return [("phase2", {**p})]

    # ---- REAL: cheap pre-screening before expensive phase2 ----
    # Signals computed here (all batch-scored in propose for efficiency):
    #   plausibility   — AntiBERTa2 LL (antibody-LM)
    #   ab_nativeness  — AbNatiV VH nativeness (batch)
    #   esm2_pll       — ESM-2 masked PLL (batch)
    #   liability_*    — sequence liability rules (pure Python, instant)
    m = dict(p.get("metrics", {}))
    m["n_mut"] = len(p["muts"])
    _cx = common.relaxed_complex_pdb(cfg)
    _chain = cfg["parent"]["heavy_chain"]
    seq = p.get("seq") or models.apply_mutations(
        models.read_chain_seq_from_pdb(_cx, _chain), p["muts"])

    # Fallback individual scoring for seeds not pre-scored in propose
    if "plausibility" not in m:
        m["plausibility"] = models.antibody_plausibility(seq, cfg, mock=False, model="antiberta2")

    # Sequence liability rules — pure Python, no model, milliseconds per variant.
    # Flags deamidation, isomerization, N-glycosylation sequons, free cysteines,
    # hydrophobic patches. Recorded as metrics; liability_score is a soft penalty
    # (higher = more concerning). See models.sequence_liability_flags() for refs.
    liability = models.sequence_liability_flags(seq)
    m.update(liability)

    # Hard gates
    f = {**scoring.DEFAULT_FILTERS, **(cfg.get("objectives", {}).get("filters") or {})}
    if not (f["min_mutations"] <= m["n_mut"] <= f["max_mutations"]):
        db.upsert_design({"id": p["variant"], "round": p["round"], "parent": p.get("parent"),
                          "origin": p["origin"], "seq": ",".join(p["muts"]),
                          "metrics": m, "score": None, "status": "filtered"})
        db.finish(task["id"], FILTERED)
        return []

    # Unpaired cysteine veto: reliably breaks the disulfide network. Hard filter.
    if liability.get("unpaired_cys", False):
        db.upsert_design({"id": p["variant"], "round": p["round"], "parent": p.get("parent"),
                          "origin": p["origin"], "seq": ",".join(p["muts"]),
                          "metrics": m, "score": None, "status": "filtered"})
        db.finish(task["id"], FILTERED)
        return []

    # ESM-IF fixed-backbone pre-screen: drop variants below the configured percentile.
    # The percentile is computed in propose() across the AntiBERTa2 survivor pool, so
    # it's a relative rank, not an absolute threshold. Variants not scored by ESM-IF
    # (non-survivors of the AntiBERTa2 gate) have no percentile and are also dropped.
    esmif_min_pct = (cfg.get("pipeline", {}).get("phase1_filter", {})
                     .get("esmif_min_percentile", 0.0))
    if esmif_min_pct > 0.0:
        esmif_pct = m.get("esmif_ll_percentile")
        if esmif_pct is None or esmif_pct < esmif_min_pct:
            db.upsert_design({"id": p["variant"], "round": p["round"], "parent": p.get("parent"),
                              "origin": p["origin"], "seq": ",".join(p["muts"]),
                              "metrics": m, "score": None, "status": "filtered"})
            db.finish(task["id"], FILTERED)
            return []

    if db.has_heavy_score(",".join(p["muts"])):
        return []

    # Carry landscape_key into metrics so it survives the DB round-trip and reaches phase2_batch.
    if p.get("landscape_key"):
        m["landscape_key"] = p["landscape_key"]

    # Compute phase1 composite for pool ordering: the orchestrator reads phase1_score DESC
    # to decide which designs enter phase2 first.  Store as phase1_done and return nothing —
    # phase2 scheduling is driven by the orchestrator's scheduling cycle, not by this task.
    p1_score = _phase1_composite(m)
    db.upsert_design({
        "id":           p["variant"],
        "round":        p["round"],
        "parent":       p.get("parent"),
        "origin":       p["origin"],
        "seq":          ",".join(p["muts"]),
        "metrics":      m,
        "score":        None,
        "phase1_score": p1_score,
        "status":       PHASE1_DONE,
    })
    return []


def phase2(task, cfg, db, mock):
    """Structure-heavy scoring of survivors: inverse-folding complex LL (best
    ranker) + variant complex prediction + ddG_bind + epitope dSASA."""
    p = task["payload"]
    if mock:
        return [("score", {**p})]
    if db.has_heavy_score(",".join(p.get("muts", []))):
        return []
    # ---- REAL: affinity ensemble on the FIXED Fv complex ----
    # Use the Rosetta-relaxed complex if available (produced by slurm/relax_input.sbatch);
    # otherwise fall back to the raw complex_pdb from config.
    cx = common.relaxed_complex_pdb(cfg)
    if (not cx) or ("/path/to/" in cx) or (not os.path.exists(cx)):
        # Never run the structure-conditioned scorers on a missing or placeholder PDB: they would
        # score nonsense (or the constant domains of a Fab) and the ranking would be meaningless.
        raise NotImplementedError(
            f"phase2(): target.complex_pdb is missing or a placeholder ({cx!r}). Set it to the "
            "antibody-target complex PDB (trimmed to the variable domains + antigen); "
            "`bindopt init --pdb ...` does this for you, examples/egfr_scfv/ shows a complete setup.")

    # ---- LANDSCAPE BATCH: ESM-IF complex LL on a whole shard, ONE model load.
    # ProteinMPNN omitted in batch mode (its scorer ignores mutations -> constant).
    # Each scored variant becomes one cheap score task. ----
    if "batch_shard" in p:
        shard_file = p["batch_shard"]
        rows = [json.loads(l) for l in open(shard_file) if l.strip()]
        tmp_dir = common.work_dir(cfg) / "tmp"
        sid = p.get("variant", "shard")
        wt_chain = cfg["parent"]["heavy_chain"]
        wt_scores = _batch_esmif_scores(cfg, cx, wt_chain, shard_file,
                                        str(tmp_dir / f"{sid}_wt.jsonl"))
        # Optional ESM-IF complement: ProteinMPNN complex LL on the WT axis (CORRECT
        # per-variant, seed-averaged). Flag-gated: the lean ESM-IF-only round leaves
        # it off; the refined round enables use_proteinmpnn_wt.
        mpnn_wt = {}
        if cfg.get("pipeline", {}).get("phase2_score", {}).get("use_proteinmpnn_wt", True):
            try:
                mpnn_wt = _batch_proteinmpnn_scores(cfg, cx, wt_chain, shard_file,
                                                    str(tmp_dir / f"{sid}_mpnn_wt.jsonl"))
            except Exception as e:  # noqa: BLE001 -- ESM-IF remains the primary ranker
                common.get_logger("phase2").warning("ProteinMPNN WT batch failed (%s): %s", sid, e)
        out = []
        for r in rows:
            m = {"n_mut": r.get("n_mut", len(r["muts"]))}
            if _finite(wt_scores.get(r["id"])): m["esmif_ll"] = wt_scores[r["id"]]
            if _finite(mpnn_wt.get(r["id"])): m["proteinmpnn_ll"] = mpnn_wt[r["id"]]
            if _finite(r.get("add_wt")): m["esmif_dms_additive_wt"] = r["add_wt"]
            wt_s = scoring._affinity_wt(m)
            if wt_s is not None: m["wt_score"] = round(wt_s, 4)
            out.append(("score", {"variant": r["id"], "muts": r["muts"], "metrics": m,
                                  "round": p["round"], "parent": p.get("parent"),
                                  "origin": p.get("origin", "esmif_dms")}))
        return out

    m = dict(p.get("metrics", {}))
    chain = cfg["parent"]["heavy_chain"]
    parent_seq = p.get("seq") or models.apply_mutations(
        models.read_chain_seq_from_pdb(cx, chain), p["muts"])
    vh_len = cfg["parent"].get("vh_length")

    # ---- Parallel execution: FoldX (CPU) and sequence signals (CPU/GPU) overlap ----
    # Thread A: FoldX BuildModel + optional Rosetta window relax (CPU-bound, ~2-4 min)
    # Thread B: ESM-2 pll, ThermoMPNN, AbNatiV (all independent of FoldX mutant PDB)
    # After both join: ESM-IF + ProteinMPNN (need scoring_cx from Thread A)
    # Boltz removed: returns None on this cluster (MSA server unreachable); skipping
    # eliminates the 5-min thread wait that blocked ESM-IF on every task.
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    _foldx_result: list = [None, None, None]   # ddg_bind, ddg_stab, mutant_pdb
    _seq_results: dict = {}

    def _run_foldx():
        ddg_bind, ddg_stab, mutant_pdb = models.foldx_scores(cx, p["muts"], cfg, mock=False)
        _foldx_result[:] = [ddg_bind, ddg_stab, mutant_pdb]
        scoring_cx = cx
        if mutant_pdb and os.path.exists(mutant_pdb):
            relaxed = models.rosetta_relax_window(mutant_pdb, p["muts"], cfg, mock=False)
            if relaxed and os.path.exists(relaxed):
                scoring_cx = relaxed
        _foldx_result.append(scoring_cx)  # index 3

    def _run_seq_signals():
        esm2 = models.esm2_pll(parent_seq, cfg, mock=False)
        if esm2 is not None:
            _seq_results["esm2_pll"] = esm2
        ddg_s = models.thermompnn_stability(cx, p["muts"], cfg, mock=False, chain=chain)
        if ddg_s is not None:
            _seq_results["ddg_stab"] = ddg_s
        nat = models.ab_nativeness(
            parent_seq[:vh_len] if vh_len else parent_seq, cfg, mock=False)
        if nat is not None:
            _seq_results["ab_nativeness"] = nat

    t_foldx = threading.Thread(target=_run_foldx, daemon=True)
    t_seq   = threading.Thread(target=_run_seq_signals, daemon=True)
    t_foldx.start()
    t_seq.start()
    t_foldx.join()
    t_seq.join()

    ddg_bind, ddg_stab, mutant_pdb = _foldx_result[0], _foldx_result[1], _foldx_result[2]
    scoring_cx = _foldx_result[3] if len(_foldx_result) > 3 else cx

    if ddg_bind is not None:  m["ddg_bind"]       = ddg_bind
    if ddg_stab is not None:  m["ddg_stab_foldx"] = ddg_stab
    m.update(_seq_results)
    if "esm2_pll" in m:
        m["plm_ll"] = m["esm2_pll"]

    # ---- ESM-IF + ProteinMPNN on relaxed mutant complex (GPU, sequential) ----
    # ESM-IF uses the persistent server process (model loaded once per worker).
    # ProteinMPNN called directly; both score P(mut_seq | relaxed_mutant_coords).
    m["esmif_ll"]      = models.inverse_folding_ll(scoring_cx, [], cfg, mock=False, tool="esmif")
    m["proteinmpnn_ll"] = models.inverse_folding_ll(scoring_cx, [], cfg, mock=False, tool="proteinmpnn")
    m["ensemble_spread_wt"] = scoring.ensemble_spread(
        {k: m[k] for k in ("esmif_ll", "proteinmpnn_ll") if k in m})
    wt_s = scoring._affinity_wt(m)
    m["wt_score"] = round(wt_s, 4) if wt_s is not None else None

    m["epitope_dsasa"] = models.epitope_dsasa(cx, p["muts"], cfg, mock=False)

    return [("score", {**p, "metrics": m, "pdb": mutant_pdb or p.get("pdb")})]


def phase2_batch(task, cfg, db, mock):
    """Batch phase2: score N variants in one FoldX BuildModel call + parallel neural signals.

    Payload: {"variants": [{"id", "muts", "seq", "metrics", "round", "parent", "origin"}, ...]}

    All variants are scored together:
      - FoldX BuildModel (one call, N variants) → ddg_bind + ddg_stab_foldx
      - ThermoMPNN batch               → ddg_stab
      - AbNatiV batch                  → ab_nativeness
      - ESM-2 batch                    → esm2_pll / plm_ll
      - ESM-IF per-variant via server  → esmif_ll
      - ProteinMPNN per-variant        → proteinmpnn_ll
      - Backbone relax: skipped unless pipeline.use_backbone_relax: true

    Returns one ("score", {...}) successor task per variant.
    """
    p = task["payload"]
    variants = p.get("variants", [])
    if not variants:
        return []

    if mock:
        out = []
        for v in variants:
            m = dict(v.get("metrics", {}))
            m["n_mut"] = len(v.get("muts", []))
            m["esmif_ll"] = round(models._rng("esmif", v["id"]).uniform(-2.2, -0.8), 3)
            m["proteinmpnn_ll"] = round(models._rng("mpnn", v["id"]).uniform(-2.2, -0.8), 3)
            m["ddg_bind"] = round(models._rng("ddg", v["id"]).uniform(-5.0, 2.0), 2)
            m["ddg_stab_foldx"] = round(models._rng("stab", v["id"]).uniform(-2.5, 2.0), 2)
            m["ddg_stab"] = round(models._rng("thermo", v["id"]).uniform(-2.5, 2.0), 2)
            if common.use_stabddg(cfg):
                m["stabddg"] = round(models._rng("stabddg", v["id"]).uniform(-2.0, 3.0), 2)
            m["ab_nativeness"] = round(models._rng("nat", v["id"]).uniform(0.3, 0.95), 3)
            m["esm2_pll"] = round(models._rng("esm2", v["id"]).uniform(-3.5, -1.2), 3)
            m["plm_ll"] = m["esm2_pll"]
            out.append(("score", {"variant": v["id"], "muts": v["muts"],
                                  "metrics": m, "round": v.get("round", 0),
                                  "parent": v.get("parent"), "origin": v.get("origin", "esmif_dms"),
                                  "pdb": None}))
        return out

    cx = common.relaxed_complex_pdb(cfg)
    chain = cfg["parent"]["heavy_chain"]
    vh_len = cfg["parent"].get("vh_length")
    use_relax = cfg.get("pipeline", {}).get("use_backbone_relax", False)
    use_stabddg = common.use_stabddg(cfg)

    # Write a shard file for batch ESM-IF / ProteinMPNN scoring
    import tempfile as _tf
    tmp_dir = common.work_dir(cfg) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    batch_id = task["id"]

    # ── Resolve parent PDB per variant from landscape registry ──────────────────
    # Variants from a rescan carry a landscape_key pointing to the mutant PDB that
    # was scanned.  Mutations are expressed relative to that parent, not the WT.
    import threading
    _log = common.get_logger("phase2_batch")
    work_dir = common.work_dir(cfg)
    _parent_seq_cache: dict = {}

    def _resolve_parent(v):
        key = v.get("landscape_key") or (v.get("metrics") or {}).get("landscape_key")
        if key:
            info = _lookup_landscape(work_dir, key)
            pdb = info.get("parent_pdb")
            if pdb and os.path.exists(pdb):
                if pdb not in _parent_seq_cache:
                    _parent_seq_cache[pdb] = (
                        info.get("parent_seq")
                        or models.read_chain_seq_from_pdb(pdb, chain))
                return pdb, _parent_seq_cache[pdb]
        # Default: WT relaxed complex
        if cx not in _parent_seq_cache:
            _parent_seq_cache[cx] = models.read_chain_seq_from_pdb(cx, chain)
        return cx, _parent_seq_cache[cx]

    bad_ids: set = set()
    for v in variants:
        if "seq_str" not in v:
            parent_pdb, parent_seq = _resolve_parent(v)
            try:
                v["seq_str"] = models.apply_mutations(parent_seq, v["muts"])
                v["_parent_pdb"] = parent_pdb
            except ValueError as e:
                _log.warning("skipping variant %s — bad mutations: %s", v["id"], e)
                bad_ids.add(v["id"])
    # Ensure _parent_pdb is populated for variants that already had seq_str
    for v in variants:
        if "_parent_pdb" not in v:
            v["_parent_pdb"], _ = _resolve_parent(v)
    variants = [v for v in variants if v["id"] not in bad_ids]
    if not variants:
        return []

    # Group variants by parent PDB — each group gets its own FoldX/ESM-IF/MPNN run.
    from collections import defaultdict as _defaultdict
    by_parent: dict = _defaultdict(list)
    for v in variants:
        by_parent[v["_parent_pdb"]].append(v)

    _foldx_res: dict  = {}
    _thermo_res: dict = {}
    _stab_res: dict = {}      # StaB-ddG binding ddG (optional, pipeline.use_stabddg)
    _nat_res: dict    = {}
    _esm2_res: dict   = {}
    esmif_scores: dict = {}
    mpnn_scores: dict  = {}
    _group_shards: list = []  # temp shard files to clean up

    # ── Sequence-only signals (AbNatiV + ESM-2) run across all variants in one pass ──
    def _run_seq_only():
        nat_inp = _tf.NamedTemporaryFile(mode="w", suffix=".jsonl", dir=str(tmp_dir),
                                         delete=False, prefix=f"batch_nat_{batch_id}_")
        nat_out = nat_inp.name.replace(".jsonl", "_out.jsonl")
        with nat_inp:
            for v in variants:
                seq = v["seq_str"]
                if vh_len:
                    seq = seq[:vh_len]
                nat_inp.write(json.dumps({"id": v["id"], "seq": seq}) + "\n")
        _nat_res.update(models.batch_abnativ_scores(nat_inp.name, nat_out, cfg, mock=False))
        for _p in (nat_inp.name, nat_out):
            try: os.unlink(_p)
            except OSError: pass

        e2_inp = _tf.NamedTemporaryFile(mode="w", suffix=".jsonl", dir=str(tmp_dir),
                                        delete=False, prefix=f"batch_e2_{batch_id}_")
        e2_out = e2_inp.name.replace(".jsonl", "_out.jsonl")
        with e2_inp:
            for v in variants:
                e2_inp.write(json.dumps({"id": v["id"], "seq": v["seq_str"]}) + "\n")
        _esm2_res.update(models.batch_esm2_pll_scores(e2_inp.name, e2_out, cfg, mock=False))
        for _p in (e2_inp.name, e2_out):
            try: os.unlink(_p)
            except OSError: pass

    t_seq_only = threading.Thread(target=_run_seq_only, daemon=True)
    t_seq_only.start()

    # ── Per-parent-group: FoldX + ThermoMPNN (parallel) + ESM-IF + ProteinMPNN ──
    for group_pdb, group in by_parent.items():
        _gfoldx: dict = {}
        _gthermo: dict = {}
        _gstab: dict = {}

        def _grp_foldx(_gpdb=group_pdb, _gv=group):
            fv = [{"id": v["id"], "muts": v["muts"]} for v in _gv]
            _gfoldx.update(models.foldx_scores_batch(_gpdb, fv, cfg, mock=False))

        def _grp_thermo(_gpdb=group_pdb, _gv=group):
            tv = [{"id": v["id"], "muts": v["muts"]} for v in _gv]
            _gthermo.update(models.thermompnn_stability_batch(
                _gpdb, tv, cfg, mock=False, chain=chain))

        def _grp_stab(_gpdb=group_pdb, _gv=group):
            sv = [{"id": v["id"], "muts": v["muts"]} for v in _gv]
            _gstab.update(models.stabddg_batch(_gpdb, sv, cfg, mock=False, chain=chain))

        threads = [threading.Thread(target=_grp_foldx, daemon=True),
                   threading.Thread(target=_grp_thermo, daemon=True)]
        if use_stabddg:
            threads.append(threading.Thread(target=_grp_stab, daemon=True))
        for t in threads: t.start()
        for t in threads: t.join()
        _foldx_res.update(_gfoldx)
        _thermo_res.update(_gthermo)
        _stab_res.update(_gstab)

        # Write a shard for this group's backbone tools
        g_hash = abs(hash(group_pdb)) % 10**8
        with _tf.NamedTemporaryFile(mode="w", suffix=".jsonl", dir=str(tmp_dir),
                                    delete=False, prefix=f"batch_{batch_id}_g{g_hash}_") as gsf:
            for v in group:
                gsf.write(json.dumps({"id": v["id"], "muts": v["muts"],
                                      "seq": v["seq_str"]}) + "\n")
            g_shard = gsf.name
        _group_shards.append(g_shard)

        if use_relax:
            for v in group:
                fr = _foldx_res.get(v["id"], (None, None, None))
                mutant_pdb = fr[2] if fr else None
                scoring_cx = group_pdb
                if mutant_pdb and os.path.exists(mutant_pdb):
                    relaxed = models.rosetta_relax_window(mutant_pdb, v["muts"], cfg, mock=False)
                    if relaxed and os.path.exists(relaxed):
                        scoring_cx = relaxed
                try:
                    esmif_scores[v["id"]] = models.inverse_folding_ll(
                        scoring_cx, [], cfg, mock=False, tool="esmif")
                    mpnn_scores[v["id"]]  = models.inverse_folding_ll(
                        scoring_cx, [], cfg, mock=False, tool="proteinmpnn")
                except Exception:
                    pass
        else:
            g_esmif_out = str(tmp_dir / f"{batch_id}_g{g_hash}_esmif.jsonl")
            esmif_scores.update(
                _batch_esmif_scores(cfg, group_pdb, chain, g_shard, g_esmif_out))
            try:
                g_mpnn_out = str(tmp_dir / f"{batch_id}_g{g_hash}_mpnn.jsonl")
                mpnn_scores.update(
                    _batch_proteinmpnn_scores(cfg, group_pdb, chain, g_shard, g_mpnn_out))
            except Exception as e:
                _log.warning("ProteinMPNN batch failed: %s", e)

    t_seq_only.join()

    # ── Assemble per-variant result dicts ────────────────────────────────────
    out = []
    for v in variants:
        m = dict(v.get("metrics", {}))
        m["n_mut"] = len(v["muts"])

        fr = _foldx_res.get(v["id"], (None, None, None))
        if _finite(fr[0]): m["ddg_bind"]       = fr[0]
        if _finite(fr[1]): m["ddg_stab_foldx"] = fr[1]

        ddg_s = _thermo_res.get(v["id"])
        if _finite(ddg_s): m["ddg_stab"] = ddg_s

        sb = _stab_res.get(v["id"])
        if _finite(sb): m["stabddg"] = sb

        nat = _nat_res.get(v["id"])
        if _finite(nat): m["ab_nativeness"] = nat

        e2 = _esm2_res.get(v["id"])
        if _finite(e2):
            m["esm2_pll"] = e2
            m["plm_ll"]   = e2

        el = esmif_scores.get(v["id"])
        if _finite(el): m["esmif_ll"] = el

        ml = mpnn_scores.get(v["id"])
        if _finite(ml): m["proteinmpnn_ll"] = ml

        m["ensemble_spread_wt"] = scoring.ensemble_spread(
            {k: m[k] for k in ("esmif_ll", "proteinmpnn_ll") if k in m})
        wt_s = scoring._affinity_wt(m)
        if wt_s is not None:
            m["wt_score"] = round(wt_s, 4)

        mutant_pdb = (fr[2] if fr else None) or v.get("pdb")
        out.append(("score", {
            "variant": v["id"],
            "muts":    v["muts"],
            "metrics": m,
            "round":   v.get("round", 0),
            "parent":  v.get("parent"),
            "origin":  v.get("origin", "esmif_dms"),
            "pdb":     mutant_pdb,
        }))
    for _sp in _group_shards:
        try:
            os.unlink(_sp)
        except OSError:
            pass
    return out


def score_stage(task, cfg, db, mock):
    """Finalize multi-objective score; write leaderboard row."""
    p = task["payload"]
    m = dict(p["metrics"])
    if not mock:
        # real metrics already attached by phase1/phase2; nothing extra to compute
        pass
    # Logging: persist the raw per-signal disagreement and the provenance
    # (origin is already a column; generation lets Phase-C analyse the evolutionary
    # trajectory). All raw signals are already in `m` and persisted in the metrics
    # JSON, so every Phase-C transform is post-hoc on this table -- no re-runs.
    m["ensemble_spread"] = scoring.ensemble_spread(m)
    m.setdefault("generation", p.get("generation", p.get("round")))
    s = scoring.score(m, cfg.get("objectives", {}).get("weights"))
    db.upsert_design({"id": p["variant"], "round": p["round"], "parent": p.get("parent"),
                      "origin": p["origin"], "seq": ",".join(p["muts"]), "pdb": p.get("pdb"),
                      "metrics": m, "score": s, "status": "scored"})
    return []


STAGES = {
    "propose":      propose,
    "phase1":       phase1,
    "phase2":       phase2,
    "phase2_batch": phase2_batch,
    "score":        score_stage,
}
