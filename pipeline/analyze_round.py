#!/usr/bin/env python3
"""Post-round landscape analysis — surfaces full distributions, not top-N.

Reads the leaderboard and calibration output and prints:
  1. Calibration numbers (Spearman ρ, AUROC)
  2. Full WT-delta distribution (all variants)
  3. Full S492R-delta distribution (all variants)
  4. 2D WT-vs-S492R scatter summary (quadrant counts + parent anchor)
  5. Ensemble spread distributions per target

Usage: python pipeline/analyze_round.py --config examples/egfr_scfv/campaign.yaml [--round N]
"""
import argparse, json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def percentile_summary(vals, name):
    clean = [v for v in vals if v == v and v is not None]
    if not clean:
        print(f"  {name}: no data")
        return
    p = np.percentile(clean, [5, 25, 50, 75, 95])
    print(f"  {name} (n={len(clean)}):  "
          f"p5={p[0]:+.4f}  p25={p[1]:+.4f}  "
          f"median={p[2]:+.4f}  p75={p[3]:+.4f}  p95={p[4]:+.4f}")


def quadrant_counts(wt_deltas, s492r_deltas):
    q = {"++": 0, "+-": 0, "-+": 0, "--": 0}
    for w, s in zip(wt_deltas, s492r_deltas):
        if w is None or s is None or w != w or s != s:
            continue
        q[("+" if w >= 0 else "-") + ("+" if s >= 0 else "-")] += 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "examples", "egfr_scfv", "campaign.yaml"))
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--cal",   default=os.path.join(REPO, "results", "calibration_scores.jsonl"))
    args = ap.parse_args()

    import yaml
    cfg     = yaml.safe_load(open(args.config))
    work    = cfg["paths"]["work_dir"]
    db_path = os.path.join(work, "state", "taskdb.sqlite")

    print("=" * 70)
    print("LANDSCAPE ANALYSIS — ROUND", args.round if args.round is not None else "ALL")
    print("=" * 70)

    # 1. Calibration
    if os.path.exists(args.cal):
        print("\n--- Calibration ---")
        cal = [json.loads(l) for l in open(args.cal)]
        cradle = [r for r in cal if r.get("set") == "cradle"]
        if cradle:
            from scipy.stats import spearmanr
            kd_log = [-np.log10(r["kd_nM"]) for r in cradle]
            scores  = [r["score"] for r in cradle]
            rho, pv = spearmanr(scores, kd_log)
            print(f"  Spearman ρ (score vs -log KD, n={len(cradle)}): {rho:.3f}  p={pv:.3f}")
        print()
    else:
        print("\n  [calibration not run yet — run pipeline/run_calibration.py first]\n")

    # 2. Load all scored designs from DB
    import sqlite3
    if not os.path.exists(db_path):
        print(f"No database at {db_path} — run has not started yet.")
        return

    conn = sqlite3.connect(db_path, timeout=30)
    where = f"AND round={args.round}" if args.round is not None else ""
    rows = conn.execute(
        f"SELECT id, round, origin, metrics, score, status FROM designs "
        f"WHERE status='scored' {where}"
    ).fetchall()
    conn.close()

    if not rows:
        print("No scored designs found yet.")
        return

    metrics_list = []
    for row in rows:
        m = json.loads(row[3]) if row[3] else {}
        m["_id"]     = row[0]
        m["_round"]  = row[1]
        m["_origin"] = row[2]
        m["_score"]  = row[4]
        metrics_list.append(m)

    print(f"Total scored variants: {len(metrics_list)}\n")

    # Compute deltas relative to WT (pre-computed in phase2 in round1 but not guaranteed)
    # We derive them from raw LLs if wt deltas not stored
    wt_e_baseline  = None
    wt_p_baseline  = None
    # Try to get WT from calibration (if available and scored)

    wt_deltas   = []
    s492r_deltas = []
    wt_scores   = []
    s492r_scores = []
    spreads_wt  = []
    spreads_s492r = []

    for m in metrics_list:
        wt_deltas.append(m.get("delta_wt"))
        s492r_deltas.append(m.get("delta_s492r"))
        wt_scores.append(m.get("wt_score"))
        s492r_scores.append(m.get("s492r_score"))
        spreads_wt.append(m.get("ensemble_spread_wt"))
        spreads_s492r.append(m.get("ensemble_spread_s492r"))

    # 3. WT-delta distribution
    print("--- WT EGFR delta distribution (all variants) ---")
    percentile_summary(wt_deltas, "delta_wt")

    # 4. S492R-delta distribution
    print("\n--- S492R delta distribution (all variants) ---")
    percentile_summary(s492r_deltas, "delta_s492r")

    # 5. 2D scatter summary
    print("\n--- 2D WT vs S492R quadrant counts ---")
    q = quadrant_counts(wt_deltas, s492r_deltas)
    total = sum(q.values())
    for label, count in sorted(q.items(), reverse=True):
        bar = "█" * (count * 30 // max(total, 1))
        print(f"  {label}: {count:4d} ({count*100//max(total,1):2d}%)  {bar}")
    print(f"  WT+/S492R+ (dual improvers): {q['++']}/{total} = {q['++'] * 100 // max(total, 1)}%")

    # 6. Ensemble spread
    print("\n--- Ensemble spread (higher = more disagreement) ---")
    percentile_summary(spreads_wt,    "spread_wt")
    percentile_summary(spreads_s492r, "spread_s492r")

    # 7. Score distribution
    all_scores = [m["_score"] for m in metrics_list if m["_score"] is not None]
    print("\n--- Overall affinity_score distribution ---")
    percentile_summary(all_scores, "affinity_score")

    print("\n" + "=" * 70)
    print(f"KEY FINDING: {q.get('++', 0)} of {total} variants improve BOTH WT and S492R")
    pct_wt_only = q.get('+-', 0) * 100 // max(total, 1)
    print(f"WT-only improvers: {q.get('+-', 0)} ({pct_wt_only}%) — the tension is real")
    print("=" * 70)


if __name__ == "__main__":
    main()
