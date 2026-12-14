#!/usr/bin/env python3
"""Re-inject scored designs missing ddg_stab as new phase2_batch tasks.

Usage (from repo root):
  python pipeline/reinject_thermompnn.py [--db work_round2/state/taskdb.sqlite] [--dry-run]
"""
import argparse
import json
import sqlite3
import sys
import time
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import common

BATCH_SIZE = 50
PRIORITY = 1  # higher than normal phase2_batch (0), picked up sooner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="work_round2/state/taskdb.sqlite")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    con = sqlite3.connect(args.db, timeout=60)
    con.row_factory = sqlite3.Row

    # Find scored designs missing ddg_stab
    rows = con.execute("""
        SELECT id, round, parent, origin, seq, metrics
        FROM designs
        WHERE json_extract(metrics, '$.ddg_stab') IS NULL
          AND status = 'scored'
        ORDER BY score DESC
    """).fetchall()

    if not rows:
        print("No scored designs missing ddg_stab — nothing to do.")
        return

    print(f"Found {len(rows)} scored designs missing ddg_stab")

    # Build variant dicts (same format as _inject_phase2_batch)
    valid = []
    for row in rows:
        muts = [m for m in (row["seq"] or "").split(",") if m]
        if not muts:
            continue
        metrics = json.loads(row["metrics"]) if row["metrics"] else {}
        valid.append({
            "id":     row["id"],
            "muts":   muts,
            "seq":    row["seq"] or "",
            "metrics": metrics,
            "round":  row["round"],
            "parent": row["parent"],
            "origin": row["origin"] or "esmif_dms",
        })

    tasks_queued = 0
    designs_queued = 0
    now = time.time()

    for i in range(0, len(valid), BATCH_SIZE):
        chunk = valid[i: i + BATCH_SIZE]
        tid = common.design_id("rethermo", chunk[0]["id"])

        if args.dry_run:
            print(f"  [dry] would enqueue task {tid} with {len(chunk)} variants")
        else:
            payload = json.dumps({"variants": chunk})
            con.execute(
                "INSERT OR IGNORE INTO tasks(id, stage, payload, round, status, ts, priority)"
                " VALUES (?,?,?,?,?,?,?)",
                (tid, "phase2_batch", payload, chunk[0]["round"],
                 "queued", now, PRIORITY)
            )
            for v in chunk:
                con.execute(
                    "UPDATE designs SET status='phase2_queued' WHERE id=?", (v["id"],)
                )

        tasks_queued += 1
        designs_queued += len(chunk)

    if not args.dry_run:
        con.commit()

    print(f"{'[dry-run] ' if args.dry_run else ''}Enqueued {tasks_queued} phase2_batch tasks"
          f" covering {designs_queued} designs (priority={PRIORITY})")


if __name__ == "__main__":
    main()
