#!/usr/bin/env python3
"""Score calibration variants against the WT complex — run BEFORE reading results.

Scores held-out follow-up-12 variants (real KD measurements) with ESM-IF + ProteinMPNN.
Reports Spearman ρ vs KD and binder/dud AUROC. Read calibration first, leaderboard second.

Usage: python pipeline/run_calibration.py --config examples/egfr_scfv/campaign.yaml
"""
import argparse, csv, json, os, shutil, subprocess, sys
import numpy as np

import common

REPO      = str(common.REPO_ROOT)
CAL_CSV   = os.path.join(REPO, "examples", "egfr_scfv", "measured_kd", "cradle_followups.csv")
FILT_CSV  = os.path.join(REPO, "examples", "egfr_scfv", "measured_kd", "filtered_scfvs.csv")
SCRIPTS   = str(common.SCRIPTS_DIR)


def parse_evals(s):
    try:
        evals = json.loads(s)
    except Exception:
        return {}
    out = {}
    for e in evals:
        if e.get("type") != "experimental" or e.get("target", "egfr") != "egfr":
            continue
        if e["metric"] == "kd":
            out["kd_nM"] = e["value"] * 1e9
        elif e["metric"] == "binding":
            out["binding"] = bool(e["value"])
    return out


def score(script, cx, chain, muts):
    py = common.tool_python()
    m  = f"--mutations {','.join(muts)}" if muts else ""
    cmd = f"{py} {SCRIPTS}/{script} --complex {cx} {m} --chain {chain}"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=common.tool_env(py))
    if r.returncode != 0:
        return float("nan")
    try:
        return float(r.stdout.strip().splitlines()[-1])
    except Exception:
        return float("nan")


def spearman_r(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if not (np.isnan(a) or np.isnan(b))]
    if len(pairs) < 3:
        return float("nan"), float("nan")
    from scipy.stats import spearmanr
    return spearmanr(*zip(*pairs))


def auroc(sc, lb):
    pairs = [(s, l) for s, l in zip(sc, lb) if not np.isnan(s)]
    if len(pairs) < 2 or len(set(l for _, l in pairs)) < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score
    ss, ll = zip(*pairs)
    return float(roc_auc_score(list(ll), list(ss)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--out",    default=os.path.join(REPO, "results", "calibration_scores.jsonl"))
    args = ap.parse_args()

    import yaml
    cfg   = yaml.safe_load(open(args.config))
    cx    = cfg["target"]["complex_pdb"]
    chain = cfg["parent"]["heavy_chain"]
    print(f"Complex: {cx}  Chain: {chain}", flush=True)

    # WT baseline
    wt_e = score("complex_ll_esmif.py", cx, chain, [])
    wt_p = score("complex_ll_proteinmpnn.py", cx, chain, [])
    wt   = np.nanmean([wt_e, wt_p])
    print(f"WT: ESM-IF={wt_e:.4f}  ProtMPNN={wt_p:.4f}  mean={wt:.4f}\n", flush=True)

    results = []

    # follow-up-12: real KD variants — Spearman set
    print("=== follow-up-12 (Spearman vs KD) ===", flush=True)
    with open(CAL_CSV) as f:
        for row in csv.DictReader(f):
            meta = parse_evals(row["evaluations"])
            if "kd_nM" not in meta:
                continue
            muts = [m for m in row["name"].split("_") if len(m) >= 3]
            ll_e = score("complex_ll_esmif.py", cx, chain, muts)
            ll_p = score("complex_ll_proteinmpnn.py", cx, chain, muts)
            sc   = float(np.nanmean([ll_e, ll_p]))
            delta = sc - wt
            print(f"  {row['name'][:50]}  "
                  f"ESM={ll_e:.4f}  PMPNN={ll_p:.4f}  "
                  f"delta={delta:+.4f}  KD={meta['kd_nM']:.2f}nM", flush=True)
            results.append({"id": row["id"], "name": row["name"], "muts": muts,
                             "esmif_ll": ll_e, "proteinmpnn_ll": ll_p,
                             "score": sc, "delta": delta,
                             "kd_nM": meta["kd_nM"], "set": "cradle"})

    cradle   = [r for r in results if r["set"] == "cradle"]
    kd_log   = [-np.log10(r["kd_nM"]) for r in cradle]  # higher = tighter
    sc_vals  = [r["score"] for r in cradle]
    rho, pv  = spearman_r(sc_vals, kd_log)
    print(f"\nSpearman ρ = {rho:.3f}  (p={pv:.3f})  n={len(cradle)}", flush=True)

    # Filtered-36: binder/dud AUROC
    print("\n=== Filtered-36 (binder/dud AUROC — sequence-only for now) ===", flush=True)
    print("  NOTE: full VH scoring requires mutation extraction from scFv; "
          "AUROC computed on pre-computed ProteinMPNN score from evaluations.", flush=True)
    binder_sc, binder_lb = [], []
    with open(FILT_CSV) as f:
        for row in csv.DictReader(f):
            meta = parse_evals(row["evaluations"])
            if "binding" not in meta:
                continue
            evals = json.loads(row["evaluations"])
            # Use pre-computed proteinmpnn_score as proxy (available in evaluations)
            pmpnn_pre = next((e["value"] for e in evals
                              if e.get("metric") == "proteinmpnn_score"), float("nan"))
            binder_sc.append(-float(pmpnn_pre) if not np.isnan(pmpnn_pre) else float("nan"))
            binder_lb.append(meta["binding"])

    auc = auroc(binder_sc, binder_lb)
    print(f"AUROC (pre-computed ProteinMPNN proxy): {auc:.3f}  n={len(binder_lb)}", flush=True)

    # Write output
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\n{'='*60}")
    print(f"CALIBRATION SUMMARY")
    print(f"  Spearman ρ (score vs -log KD, follow-up-12): {rho:.3f}  p={pv:.3f}")
    print(f"  AUROC (binder/dud, Filtered-36, proxy):   {auc:.3f}")
    print(f"  Output: {args.out}")


if __name__ == "__main__":
    main()
