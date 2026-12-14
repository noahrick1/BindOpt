#!/usr/bin/env python3
"""Pilot worker. Runs inside a SLURM pilot job (or as a local process in mock
mode). Loops: claim a task for an allowed stage -> run it -> enqueue successors
-> mark done, until the SLURM walltime deadline nears or the queue drains.

This is the glidein pattern: one pilot holds a GPU/CPU for its walltime and
drains many work-units, instead of one SLURM job per design.
"""
from __future__ import annotations
import argparse
import os
import socket
import time
import traceback

import common
import stages
from taskdb import TaskDB, DONE, FAILED

LOG = common.get_logger("worker")
ROLE_STAGES = {
    "gpu": ["propose", "phase1", "phase2", "phase2_batch"],
    "cpu": ["score"],
    "all": ["propose", "phase1", "phase2", "phase2_batch", "score"],
}


def deadline_from_slurm(margin_s: int) -> float | None:
    # SLURM exposes end time via `scontrol`; pilots pass --deadline directly,
    # but if not, fall back to job remaining time.
    end = os.environ.get("SLURM_JOB_END_TIME")
    if end and end.isdigit():
        return float(end) - margin_s
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--role", choices=list(ROLE_STAGES), default="all")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds")
    ap.add_argument("--drain-margin", type=int, default=300, help="exit this many s before deadline")
    ap.add_argument("--max-idle-polls", type=int, default=5, help="exit after N empty polls (mock)")
    ap.add_argument("--poll", type=float, default=2.0)
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    db = TaskDB(common.work_dir(cfg) / "state" / "taskdb.sqlite")
    wid = f"{socket.gethostname()}:{os.getpid()}"
    deadline = args.deadline or deadline_from_slurm(args.drain_margin)
    allowed = ROLE_STAGES[args.role]
    LOG.info("pilot up  id=%s role=%s stages=%s mock=%s", wid, args.role, allowed, args.mock)

    idle = 0
    done = 0
    while True:
        if common.seconds_until(deadline) < args.drain_margin:
            LOG.info("near walltime, draining and exiting (did %d units)", done)
            break
        if common.stop_requested(cfg):
            LOG.info("STOP file present, exiting"); break

        task = db.claim(allowed, wid)
        if task is None:
            idle += 1
            if args.mock and idle >= args.max_idle_polls:
                LOG.info("queue empty, exiting (did %d units)", done); break
            time.sleep(args.poll)
            continue
        idle = 0
        try:
            successors = stages.STAGES[task["stage"]](task, cfg, db, args.mock)
            for stage, payload in successors:
                # Each successor MUST get a unique task id, or taskdb's
                # INSERT OR IGNORE silently collapses them all into one (and a
                # round processes ~1 candidate instead of thousands). Key off the
                # identity the stage actually threads through the payload: the
                # affinity-maturation pipeline uses "variant"+"muts"; the legacy
                # de-novo pipeline used "design"+"seq"/"backbone". (Real-mode
                # cross-run idempotency under preemption additionally needs the
                # proposer to seed its RNG per task.)
                ident = payload.get("variant") or payload.get("design")
                muts = payload.get("muts")
                mut_key = ",".join(muts) if muts else payload.get("seq")
                tid = common.design_id(stage, ident, mut_key,
                                       payload.get("backbone"), task["round"])
                db.enqueue(tid, stage, payload, task["round"])
            db.finish(task["id"], DONE)
            done += 1
        except NotImplementedError as e:
            LOG.error("stage %s not wired for real mode: %s", task["stage"], e)
            db.finish(task["id"], FAILED)
            if not args.mock:
                time.sleep(5)  # avoid hot-looping on an unimplemented stage
        except Exception as _exc:
            import subprocess as _sp
            _tb = traceback.format_exc()
            if isinstance(_exc, _sp.CalledProcessError) and _exc.stderr:
                _tb += f"\n--- subprocess stderr ---\n{_exc.stderr[-4000:]}"
            LOG.error("task %s failed:\n%s", task["id"], _tb)
            db.finish(task["id"], FAILED)


if __name__ == "__main__":
    main()
