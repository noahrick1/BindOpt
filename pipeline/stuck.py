#!/usr/bin/env python3
"""Report (and optionally recover) designs stuck in phase2_queued.

A design is stuck when its status is phase2_queued but no queued/claimed task will ever
process it -- its phase2_batch task failed, the variant was skipped, or its score task failed.
The orchestrator runs the same check automatically (stuck_action in the config); this CLI is
for inspecting a campaign by hand, or recovering after the orchestrator was down.

Usage (repo root):
  python pipeline/stuck.py --db <work_dir>/state/taskdb.sqlite               # report only
  python pipeline/stuck.py --db ... --requeue [--max-retries 2] [--dry-run]  # recover
Exit status: 1 if stuck designs remain unrecovered, else 0.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taskdb import TaskDB


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--age-h", type=float, default=0.5,
                    help="only designs queued for at least this long (default 0.5 h)")
    ap.add_argument("--requeue", action="store_true",
                    help="send stuck designs back to the pool (phase1_done); give up after --max-retries")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="with --requeue: show, change nothing")
    a = ap.parse_args()

    if not os.path.exists(a.db):
        sys.exit(f"no such DB: {a.db}")
    db = TaskDB(a.db)
    rep = db.health_report(a.age_h * 3600)
    print("designs by status:", json.dumps(rep["designs"]))
    print("failed tasks by stage:", json.dumps(rep["failed_tasks"]) or "none")
    if rep["oldest_claim_age_s"] is not None:
        print(f"oldest claimed task: {rep['oldest_claim_age_s'] / 3600:.1f} h")
    stuck = db.stuck_designs(a.age_h * 3600)
    print(f"stuck in phase2_queued with no live task: {len(stuck)}")
    for o in stuck[:10]:
        print(f"  {o['id']}  round={o['round']} origin={o['origin']} "
              f"age={o['age_s'] / 3600:.1f}h retries={o['retries']}")
    if len(stuck) > 10:
        print(f"  ... and {len(stuck) - 10} more")
    if not stuck:
        return 0
    if a.requeue and not a.dry_run:
        n_req, n_fail = db.requeue_stuck_designs([o["id"] for o in stuck], a.max_retries)
        print(f"requeued {n_req} to the pool; gave up on {n_fail} (phase2_failed)")
        return 0
    print("(dry run)" if a.requeue else "re-run with --requeue to recover")
    return 1


if __name__ == "__main__":
    sys.exit(main())
