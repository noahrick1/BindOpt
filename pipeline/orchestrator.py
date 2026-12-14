#!/usr/bin/env python3
"""Orchestrator. The lightweight long-lived brain. It does NOT compute.

Funnel pipeline (two-tier phase2 queue):

  Round start:
    seed_round()  — enqueues one large explore propose task (e.g. 10k variants).
    Propose + phase1 run fast, storing survivors in the phase1_done pool ranked by
    phase1_composite (additive ΔLL + ESM-IF percentile + liability penalty).

  Continuous scheduling cycle (every 60 s while waiting):
    _inject_phase2_batch() — picks top-N from the phase1_done pool (priority 0)
                             and enqueues them as phase2 tasks.
    _inject_refinements()  — every 5 min reads the leaderboard top-K, extends
                             each winner with additional beneficial singles via
                             _extend_seed(), and enqueues new phase1 tasks at
                             priority 1 (workers claim these before exploration).

  Round ends when open_tasks() == 0 AND phase1_done pool is empty.

Run on the cluster login node inside tmux/screen, or as a tiny CPU SLURM job
if nested sbatch is allowed (verify on day one -- see README).
"""
from __future__ import annotations
import argparse
import atexit
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import common
import config_check
import containers
from taskdb import TaskDB, PHASE1_DONE, PHASE2_QUEUED

LOG = common.get_logger("orchestrator")


def _extend_seed(seed_muts, landscape_path, constraints, n_out, repeats):
    """Thin import shim — delegates to stages._extend_seed to avoid duplication."""
    from stages import _extend_seed as _ext
    return _ext(seed_muts, landscape_path, constraints, n_out, repeats)


def _current_landscape(cfg):
    """Return (landscape_path, landscape_key) from the registry, falling back to the
    canonical singles_landscape.jsonl if no registry entry exists yet."""
    from stages import _lookup_landscape
    info = _lookup_landscape(common.work_dir(cfg))
    if info and info.get("file") and os.path.exists(info["file"]):
        return info["file"], info.get("key")
    default = str(common.work_dir(cfg) / "tmp" / "singles_landscape.jsonl")
    return default, None


def _crossover_seeds(parents, landscape_path, constraints, n_out):
    """Thin import shim — delegates to stages._crossover_seeds."""
    from stages import _crossover_seeds as _xo
    return _xo(parents, landscape_path, constraints, n_out)


def seed_round(db, cfg, rnd):
    """Enqueue explore propose tasks for this round.

    Refinement around winners is handled by _inject_refinements() in the
    scheduling cycle, not here — the leaderboard needs phase2 results first.
    """
    pipe = cfg.get("pipeline", {}).get("propose", {})
    budget = int(cfg.get("round_budget", pipe.get("candidates_per_round", 2000)))
    methods = pipe.get("methods", ["esmif_dms"])

    def enqueue_propose(method, n, mode, seed_id=None, seed_muts=None, priority=0):
        if n <= 0:
            return
        payload = {"method": method, "n": n, "mode": mode, "site": "rosa"}
        if seed_id:
            payload["seed_variant_id"] = seed_id
        if seed_muts:
            payload["seed_muts"] = seed_muts
        tid = common.design_id("propose", method, mode, seed_id, rnd, time.time())
        db.enqueue(tid, "propose", payload, rnd, priority=priority)

    # Explore: split budget across methods; max_variants_per_task caps task size
    # so multiple GPU pilots can run propose in parallel (each loads AntiBERTa2 + ESM-IF once).
    max_per_task = int(cfg.get("max_variants_per_task", budget))
    per_method = max(1, budget // max(1, len(methods)))
    for method in methods:
        remaining = per_method
        while remaining > 0:
            n_this = min(max_per_task, remaining)
            enqueue_propose(method, n_this, "explore")
            remaining -= n_this

    # External seeds from the seeds inbox (PDB/FASTA dropped by the user)
    for seed in common.seed_inbox(cfg):
        enqueue_propose("esmif_dms", int(cfg.get("seed_expand", 5)), "refine",
                        seed_id=seed.name, priority=1)
        done_dir = common.control_dir(cfg) / "seeds" / "_ingested"
        done_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(seed), str(done_dir / seed.name))
        LOG.info("ingested seed %s", seed.name)


# Stages handled by each worker role (mirrors ROLE_STAGES in worker.py)
_GPU_STAGES = {"propose", "phase1", "phase2"}
_CPU_STAGES = {"score"}


def _queued_by_role(db):
    """Count unclaimed queued tasks by worker role."""
    counts = db.stage_counts()   # keys: "stage/status"
    n_gpu = sum(counts.get(f"{s}/queued", 0) for s in _GPU_STAGES)
    n_cpu = sum(counts.get(f"{s}/queued", 0) for s in _CPU_STAGES)
    return n_gpu, n_cpu


# ---------------------------------------------------------------------------
# Local scheduler: run the pilots as plain subprocesses on THIS machine (no SLURM).
#   sites.<site>.scheduler: local        (or: orchestrator.py --scheduler local)
#   sites.<site>.gpus: [0, 1]            GPU indices to use (default: every GPU nvidia-smi sees)
#   sites.<site>.max_gpu_pilots: N       optional cap on the number of GPUs used
# Always one `gpu` worker per GPU plus one `cpu` worker (the SLURM topology). A single `all` worker would
# starve the score tasks behind the phase2 batches, so no design is scored until the pool has drained and
# refinement (which seeds from scored winners) never gets going.
# Workers write <work_dir>/logs/worker_*.log and are stopped when the orchestrator exits.
# ---------------------------------------------------------------------------
_LOCAL_SLOTS: list = []          # [{"role", "gpu", "proc", "starts"}]
_MAX_LOCAL_RESTARTS = 5


def _scheduler(cfg: dict, site: dict | None = None) -> str:
    """Active scheduler: CLI override (--scheduler) > sites.<site>.scheduler > slurm."""
    site = common.site_cfg(cfg) if site is None else site
    return cfg.get("_scheduler_override") or site.get("scheduler") or "slurm"


def _detect_gpus() -> list:
    """GPU indices visible to nvidia-smi ([] if none / no driver)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
        return list(range(sum(1 for ln in out.stdout.splitlines() if ln.startswith("GPU "))))
    except (OSError, subprocess.SubprocessError):
        return []


def _local_plan(site: dict) -> list:
    """[(role, gpu_index_or_None)] -- the workers this machine should run."""
    gpus = site.get("gpus")
    if gpus is None:
        gpus = _detect_gpus()
    cap = site.get("max_gpu_pilots")
    if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
        gpus = list(gpus)[:cap]
    if not gpus:
        return [("all", None)]               # CPU only (slow, but works for small runs)
    return [("gpu", g) for g in gpus] + [("cpu", None)]


def _spawn_local_worker(cfg: dict, slot: dict):
    logs = common.work_dir(cfg) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tag = f"{slot['role']}_{'cpu' if slot['gpu'] is None else 'gpu' + str(slot['gpu'])}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if slot["gpu"] is None else str(slot["gpu"]))
    worker_args = [str(Path(__file__).with_name("worker.py")),
                   "--config", str(Path(cfg["_config_path"]).resolve()), "--role", slot["role"]]
    if containers.core_spec(cfg):
        # core image: the worker runs from the image's python; the runtime cleans the environment,
        # so the GPU choice is handed over explicitly
        cmd = containers.core_command(cfg, ["python", *worker_args], gpu=slot["gpu"] is not None,
                                      env={"CUDA_VISIBLE_DEVICES": env["CUDA_VISIBLE_DEVICES"]})
    else:
        cmd = [sys.executable, *worker_args]
    # new session: the whole worker process group (worker + its model subprocesses) can be stopped at once
    proc = subprocess.Popen(cmd, env=env, stdout=open(logs / f"worker_{tag}.log", "ab"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    slot["starts"] = slot.get("starts", 0) + 1
    LOG.info("local worker started: role=%s gpu=%s (log: logs/worker_%s.log)", slot["role"], slot["gpu"], tag)
    return proc


def _keep_local_workers(cfg: dict, site: dict) -> None:
    """Ensure the planned local workers are running; restart dead ones (bounded)."""
    if common.stop_requested(cfg):
        return
    if not _LOCAL_SLOTS:
        _LOCAL_SLOTS.extend({"role": r, "gpu": g, "proc": None, "starts": 0} for r, g in _local_plan(site))
        atexit.register(_stop_local_workers)
    for slot in _LOCAL_SLOTS:
        proc = slot["proc"]
        if proc is not None and proc.poll() is None:
            continue
        if proc is not None:
            LOG.warning("local worker role=%s gpu=%s exited (rc=%s)", slot["role"], slot["gpu"], proc.returncode)
        if slot["starts"] > _MAX_LOCAL_RESTARTS:
            if slot["starts"] == _MAX_LOCAL_RESTARTS + 1:
                slot["starts"] += 1
                LOG.error("local worker role=%s gpu=%s keeps dying; not restarting. See <work_dir>/logs/",
                          slot["role"], slot["gpu"])
            continue
        slot["proc"] = _spawn_local_worker(cfg, slot)


def _stop_local_workers() -> None:
    """Terminate every local worker (and its model subprocesses). Safe to call repeatedly."""
    alive = [s["proc"] for s in _LOCAL_SLOTS if s["proc"] is not None and s["proc"].poll() is None]
    for p in alive:
        try:
            os.killpg(p.pid, signal.SIGTERM) if isinstance(getattr(p, "pid", None), int) else p.terminate()
        except (OSError, ProcessLookupError):
            pass
    deadline = time.time() + 10
    for p in alive:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL) if isinstance(getattr(p, "pid", None), int) else p.kill()
            except (OSError, ProcessLookupError):
                pass


def keep_pilots(cfg, rnd, mock, local_workers, db=None):
    if mock:
        procs = []
        for i in range(local_workers):
            procs.append(subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("worker.py")),
                 "--config", cfg["_config_path"], "--mock", "--role", "all",
                 "--max-idle-polls", "4"]))
        return procs
    site = common.site_cfg(cfg)
    if _scheduler(cfg, site) == "local":
        _keep_local_workers(cfg, site)
        return []
    # REAL (SLURM): submit only as many pilots as there are queued tasks of that role,
    # capped at the configured max.
    sub = str(Path(__file__).resolve().parent.parent / "pipeline" / "submit_pilots.sh")
    max_gpu = site["max_gpu_pilots"]
    max_cpu = site["max_cpu_pilots"]

    if db is not None:
        n_gpu, n_cpu = _queued_by_role(db)
        target_gpu = min(n_gpu, max_gpu)
        target_cpu = min(n_cpu, max_cpu)
    else:
        target_gpu, target_cpu = max_gpu, max_cpu

    # Optional per-site sbatch overrides (partition, gres, time, ...), e.g.
    #   sites.<site>.sbatch_args: {gpu: "--partition=gpu --gres=gpu:a100:1", cpu: "--partition=cpu"}
    extra = site.get("sbatch_args") or {}
    # Pilots must read the SAME config (hence the same work_dir / task DB) as this orchestrator.
    # The pilot templates only pass --config to the worker when $BL_CONFIG is set; without this
    # a run started as `orchestrator.py --config X` gets pilots that poll the default config.
    cfg_path = cfg.get("_config_path")
    for kind, n in (("gpu", target_gpu), ("cpu", target_cpu)):
        if n > 0:
            env = dict(os.environ, BL_SBATCH_ARGS=str(extra.get(kind, "") or ""))
            if cfg_path:
                env["BL_CONFIG"] = str(Path(cfg_path).resolve())
            if containers.core_spec(cfg):
                # pilots run from the core image (slurm/pilot_*.sbatch read BL_WORKER_PREFIX)
                scan = ["--config", env["BL_CONFIG"]] if "BL_CONFIG" in env else []
                env["BL_WORKER_PREFIX"] = shlex.join(containers.core_prefix(cfg, scan, gpu=(kind == "gpu")))
            subprocess.run([sub, kind, str(n)], check=False, env=env)
    return []


def _inject_phase2_batch(db, cfg, rnd, n):
    """Pick top-N phase1-ready designs and enqueue as phase2_batch tasks.

    Designs are grouped into batches of phase2_per_task each; one SLURM task
    processes a whole batch with a single FoldX BuildModel call.
    Returns the number of designs enqueued (not the number of tasks).
    """
    ready = db.top_phase1_ready(n)
    if not ready:
        return 0

    per_task = int(cfg.get("pipeline", {}).get("phase2_per_task", 50))
    valid = []
    for d in ready:
        muts = [m for m in (d["seq"] or "").split(",") if m]
        if not muts:
            db.set_design_status(d["id"], "filtered")
        else:
            valid.append((d, muts))

    for i in range(0, len(valid), per_task):
        chunk = valid[i: i + per_task]
        variants = [
            {"id": d["id"], "muts": muts, "seq": d.get("seq", ""),
             "metrics": d["metrics"], "round": d["round"],
             "parent": d.get("parent"), "origin": d.get("origin", "esmif_dms"),
             "landscape_key": (d.get("metrics") or {}).get("landscape_key")}
            for d, muts in chunk
        ]
        # Task id hashes every design in the batch plus their retry counts: a stuck design
        # sent back to the pool is re-batched, and an id that repeated an earlier (failed)
        # task would be silently dropped by enqueue()'s INSERT OR IGNORE.
        retries = sum(int((d.get("metrics") or {}).get("p2_retries", 0)) for d, _ in chunk)
        tid = common.design_id("phase2_batch_inject", retries, *[d["id"] for d, _ in chunk])
        db.enqueue(tid, "phase2_batch", {"variants": variants}, rnd, priority=0)
        for d, _ in chunk:
            db.set_design_status(d["id"], PHASE2_QUEUED)

    return len(valid)


def _inject_refinements(db, cfg, rnd, last_refined_ids: set) -> int:
    """Generate extend_seed and crossover variants from phase2 winners; enqueue at priority=1.

    extend_seed: adds non-overlapping beneficial singles from the DMS landscape to each winner.
    crossover:   merges mutation sets from pairs of top-K winners, resolving position conflicts
                 in favour of the higher-scoring parent, then extends to meet min_mutations.

    last_refined_ids is mutated in-place (tracks which winners were already seeded).
    Returns the number of new phase1 tasks enqueued.
    """
    pipe = cfg.get("pipeline", {})
    top_k = int(pipe.get("refinement_top_k", cfg.get("refine_top_k", 10)))
    top = db.top(top_k, status="scored")
    new_winners = [d for d in top if d["id"] not in last_refined_ids]
    if not new_winners:
        return 0

    constraints = cfg.get("constraints", {})
    landscape_path, lkey = _current_landscape(cfg)
    n_ext = int(cfg.get("seed_expand", 5))

    total = 0
    for d in new_winners:
        last_refined_ids.add(d["id"])
        muts = [m for m in (d["seq"] or "").split(",") if m]
        if not muts:
            continue
        for ext_muts in _extend_seed(muts, landscape_path, constraints, n_out=n_ext, repeats=8):
            vid = common.design_id("ext", str(sorted(ext_muts)))
            db.enqueue(common.design_id("p1_refine", vid), "phase1", {
                "variant": vid, "muts": ext_muts, "metrics": {"n_mut": len(ext_muts)},
                "round": rnd, "parent": d["id"], "origin": "extend_seed",
                "landscape_key": lkey,
            }, rnd, priority=1)
            total += 1

    # Crossover: merge pairs of winners; only when we have ≥2 new winners or the full
    # top pool has at least 2 members (allows crossing new winners with established ones).
    xo_pool = top if len(top) >= 2 else []
    n_xo = int(pipe.get("crossover_per_cycle", 20))
    for xo_muts in _crossover_seeds(xo_pool, landscape_path, constraints, n_out=n_xo):
        vid = common.design_id("xo", str(sorted(xo_muts)))
        db.enqueue(common.design_id("p1_xo", vid), "phase1", {
            "variant": vid, "muts": xo_muts, "metrics": {"n_mut": len(xo_muts)},
            "round": rnd, "parent": None, "origin": "crossover",
            "landscape_key": lkey,
        }, rnd, priority=1)
        total += 1

    if total:
        LOG.info("refinement: seeded %d variants (extend+crossover) from %d new winners",
                 total, len(new_winners))
    return total


def _check_rescan_trigger(db, cfg, rnd) -> bool:
    """Poll control/RESCAN; if present, enqueue a rescan propose task on the top design.

    The file may be empty (uses top-1 by score) or contain a design-ID prefix to target
    a specific variant. Deletes the trigger file after queuing. Returns True if triggered.
    """
    import os
    trigger = common.control_dir(cfg) / "RESCAN"
    if not trigger.exists():
        return False

    content = trigger.read_text().strip()
    trigger.unlink()

    cx = common.relaxed_complex_pdb(cfg)
    top = db.top(50, status="scored")
    if content and content not in ("", "auto"):
        top = [d for d in top if d["id"].startswith(content)] or top

    if not top:
        LOG.warning("RESCAN: no scored designs yet — ignoring trigger")
        return False

    design = top[0]
    muts = [m for m in (design.get("seq") or "").split(",") if m]
    if not muts:
        LOG.warning("RESCAN: top design %s has no mutations", design["id"])
        return False

    # Locate FoldX-persisted mutant PDB (written by foldx_scores to foldx/mutants/).
    # If the pdb column is set (populated from phase2 → score), use it directly.
    mutant_pdb = design.get("pdb")
    if not mutant_pdb or not os.path.exists(str(mutant_pdb)):
        mut_hash = common.design_id(cx, ",".join(sorted(muts)))
        mutant_pdb = str(common.work_dir(cfg) / "foldx" / "mutants" / f"{mut_hash}.pdb")

    if not os.path.exists(str(mutant_pdb)):
        LOG.warning("RESCAN: mutant PDB not found (%s) — run phase2 on the top design first",
                    mutant_pdb)
        return False

    tid = common.design_id("rescan", design["id"], str(rnd))
    db.enqueue(tid, "propose", {
        "mode":            "rescan",
        "rescan_pdb":      str(mutant_pdb),
        "seed_muts":       muts,
        "seed_variant_id": design["id"],
        "n":               int(cfg.get("round_budget", 1000)),
        "site":            "rosa",
    }, rnd, priority=1)
    LOG.info("RESCAN triggered: design=%s score=%.3f mutant_pdb=%s",
             design["id"], design.get("score") or 0.0, mutant_pdb)
    return True


def _check_stuck(db, cfg, rnd, force=False, _last=[0.0]) -> int:
    """Detect phase2_queued designs that no open task will ever process and recover them.

    Config (top level): stuck_check_interval_s=600, stuck_design_age_s=1800,
    stuck_action=requeue|warn, max_phase2_retries=2. Writes <work_dir>/stuck_report.json.
    Returns the number of designs sent back to the pool (0 when only warning)."""
    now = time.time()
    if not force and now - _last[0] < float(cfg.get("stuck_check_interval_s", 600)):
        return 0
    _last[0] = now
    age = float(cfg.get("stuck_design_age_s", 1800))
    rep = db.health_report(age)
    n_req = n_fail = 0
    if rep["n_stuck"]:
        ids = [o["id"] for o in db.stuck_designs(age)]
        if str(cfg.get("stuck_action", "requeue")) == "requeue":
            n_req, n_fail = db.requeue_stuck_designs(ids, int(cfg.get("max_phase2_retries", 2)))
        LOG.warning("round %d: %d design(s) stuck in phase2_queued with no live task "
                    "(failed tasks: %s) -> requeued=%d gave_up=%d e.g. %s",
                    rnd, rep["n_stuck"], rep["failed_tasks"] or "none", n_req, n_fail,
                    rep["stuck_sample"][:3])
    rep.update(round=rnd, requeued=n_req, gave_up=n_fail)
    try:
        import json as _json
        (common.work_dir(cfg) / "stuck_report.json").write_text(_json.dumps(rep, indent=2))
    except Exception as e:  # reporting must never take the orchestrator down
        LOG.warning("could not write stuck_report.json: %s", e)
    return n_req


def wait_for_round(db, rnd, mock, procs, timeout_s, cfg=None):
    """Wait for the round to complete, continuously injecting phase2 tasks from the pool.

    Exit condition: all open tasks drained AND the phase1_done pool is empty
    (nothing left to inject into phase2).
    """
    t0 = time.time()
    last_topup = 0.0
    last_refine_check = 0.0
    last_refined_ids: set = set()

    while True:
        open_n  = db.open_tasks()
        pool_n  = db.phase1_done_count()

        if open_n == 0 and pool_n == 0:
            # Drained -- but designs orphaned in phase2_queued would be abandoned silently.
            # Recover them (bounded retries); if any went back to the pool, keep going.
            if not mock and cfg is not None and _check_stuck(db, cfg, rnd, force=True):
                continue
            break  # all tasks drained and no candidates left to schedule

        if time.time() - t0 > timeout_s:
            LOG.warning("round %d timed out (open=%d pool=%d)", rnd, open_n, pool_n)
            break

        now = time.time()
        if not mock and cfg is not None:
            if now - last_topup >= 60:
                # Recover tasks orphaned by dead pilots (walltime/scancel/node failure)
                stale_s = float(cfg.get("task_claim_timeout_s", 6 * 3600))
                n_stale = db.requeue_stale(stale_s)
                if n_stale:
                    LOG.warning("round %d: requeued %d task(s) claimed > %.1f h ago (worker died?)",
                                rnd, n_stale, stale_s / 3600)
                # Inject next batch of phase2 tasks from the ranked phase1 pool
                max_queued = int(cfg.get("pipeline", {}).get("phase2_max_queued", 500))
                in_flight  = db.n_designs(PHASE2_QUEUED)
                batch      = max(0, max_queued - in_flight)
                n_in = _inject_phase2_batch(db, cfg, rnd, batch) if batch > 0 else 0
                if n_in:
                    LOG.info("round %d: +%d phase2 tasks (pool_left=%d open=%d)",
                             rnd, n_in, db.phase1_done_count(), db.open_tasks())
                _check_stuck(db, cfg, rnd)
                keep_pilots(cfg, rnd, mock, 0, db=db)
                last_topup = now

            refine_interval = int(cfg.get("pipeline", {}).get("refinement_cycle_s", 300))
            if now - last_refine_check >= refine_interval:
                _inject_refinements(db, cfg, rnd, last_refined_ids)
                _check_rescan_trigger(db, cfg, rnd)
                last_refine_check = now

        time.sleep(1.0 if mock else 15.0)

    for p in procs:
        try:
            p.wait(timeout=30)
        except Exception:
            p.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--rounds", type=int, default=0, help="0 = run until STOP")
    ap.add_argument("--local-workers", type=int, default=4, help="mock only")
    ap.add_argument("--scheduler", choices=["slurm", "local"], default=None,
                    help="where real-mode workers run: slurm (sbatch pilots) or local (subprocesses "
                         "on this machine); default: sites.<site>.scheduler, else slurm")
    ap.add_argument("--container", nargs="?", const=True, default=None, metavar="IMAGE",
                    help="run the workers in the core container image (default image, or IMAGE / a .sif path); "
                         "default: sites.<site>.container, else the host's conda env")
    ap.add_argument("--skip-checks", action="store_true",
                    help="do not validate the config against the input files before starting")
    args = ap.parse_args()

    if not args.skip_checks:
        # Fail fast, before any directory is created or GPU job submitted.
        errors, warnings = config_check.validate_config(common.load_yaml(args.config), mock=args.mock,
                                                         scheduler=args.scheduler, container=args.container)
        for w in warnings:
            LOG.warning("config: %s", w)
        if errors:
            for e in errors:
                LOG.error("config: %s", e)
            LOG.error("config check failed (%d error(s)); fix the config or pass --skip-checks",
                      len(errors))
            sys.exit(2)

    cfg = common.load_config(args.config)
    cfg["_config_path"] = args.config
    cfg["_scheduler_override"] = args.scheduler
    cfg["_container_override"] = args.container
    wd = common.work_dir(cfg)
    (wd / "state").mkdir(parents=True, exist_ok=True)
    (common.control_dir(cfg) / "seeds").mkdir(parents=True, exist_ok=True)
    prio = common.control_dir(cfg) / "priorities.yaml"
    if not prio.exists():
        src = common.REPO_ROOT / "control" / "priorities.yaml"
        if src.exists():
            shutil.copy(src, prio)
    db = TaskDB(wd / "state" / "taskdb.sqlite")

    # Also log to <work_dir>/orchestrator.log (tail -f it from any shell, survives tmux loss)
    _fh = logging.FileHandler(wd / "orchestrator.log")
    _fh.setFormatter(LOG.handlers[0].formatter if LOG.handlers else None)
    LOG.addHandler(_fh)

    LOG.info("campaign start  work_dir=%s mock=%s", wd, args.mock)
    if not args.mock and containers.core_spec(cfg):
        LOG.info("workers run in the core image: %s", containers.core_spec(cfg)["image"])
    if not args.mock and _scheduler(cfg) == "local":
        LOG.info("scheduler: local (workers run on this machine; logs in %s)", wd / "logs")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # `kill` -> atexit stops the workers
    if not args.mock:
        raw_cx = cfg["target"].get("complex_pdb", "")
        relaxed_cx = common.relaxed_complex_pdb(cfg)
        if relaxed_cx == raw_cx and not raw_cx.endswith("_relaxed.pdb"):
            LOG.warning(
                "No relaxed complex found (%s_relaxed.pdb missing). "
                "FoldX/ESM-IF accuracy will be lower. "
                "Run: BL_REPO=$PWD BL_INPUT=%s sbatch slurm/relax_input.sbatch",
                raw_cx[:-4], cfg["target"].get("complex_pdb", ""),
            )

    rnd = 0
    while True:
        if common.stop_requested(cfg):
            LOG.info("STOP requested before round %d", rnd); break
        while common.pause_requested(cfg):
            LOG.info("PAUSE present, waiting..."); time.sleep(10)

        cfg = common.load_config(args.config)
        cfg["_config_path"] = args.config
        cfg["_scheduler_override"] = args.scheduler
        cfg["_container_override"] = args.container
        LOG.info("=== round %d ===  focus=%s", rnd, cfg.get("focus_note", "-"))
        seed_round(db, cfg, rnd)
        procs = keep_pilots(cfg, rnd, args.mock, args.local_workers, db=db)
        wait_for_round(db, rnd, args.mock, procs,
                       timeout_s=cfg.get("round_timeout_s", 86400), cfg=cfg)

        top = db.top(5)
        db.export_csv(wd / "leaderboard.csv")
        best = f"{top[0]['score']:.3f}" if top else "n/a"
        LOG.info("round %d done | designs=%d scored=%d best=%s | %s",
                 rnd, db.n_designs(), db.n_designs("scored"), best, db.stage_counts())
        if top:
            LOG.info("  top: " + ", ".join(f"{d['id']}={d['score']:.3f}" for d in top[:3]))

        rnd += 1
        if args.rounds and rnd >= args.rounds:
            LOG.info("reached --rounds %d, stopping", args.rounds); break

    LOG.info("campaign end. leaderboard -> %s", wd / "leaderboard.csv")


if __name__ == "__main__":
    main()
