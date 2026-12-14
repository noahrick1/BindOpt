#!/usr/bin/env python3
"""review.py — see the 'product' at each pipeline stage (for the wet-lab team).

Reads the run's state DB (no models, read-only) and shows, per stage, what the loop
has produced so far: the candidate mutation sets, the full mutated sequence, the
plausibility screen, the affinity signals, the predicted-structure file, and the
final score. Also writes flat CSVs under <work_dir>/review/ that open in Excel.

(Named review.py, NOT inspect.py, to avoid shadowing Python's stdlib `inspect`,
which transformers/sklearn import in real mode.)

Stages (PIPELINE.md naming):
  proposed  -- candidate mutation sets entering the screen        (tasks queue)
  phase1    -- AntiBERTa2 plausibility screen: pass / filtered     (designs: filtered + survivors)
  phase2    -- affinity ensemble + predicted Ab-Ag structure       (designs: scored, structural signals)
  scored    -- final multi-objective score + ranking               (designs: scored)

Usage:
  python pipeline/review.py --work-dir <WORK_DIR> [--top 25] [--export]
  python pipeline/review.py --config examples/egfr_scfv/campaign.yaml --export
  (give --parent-fasta to reconstruct the FULL sequence; otherwise the mutation set is shown)
"""
from __future__ import annotations
import argparse
import csv
import json
import sqlite3
from pathlib import Path

# columns surfaced for the wet-lab team, in review order
SCREEN_SIG = ["plausibility", "plausibility_percentile"]  # n_mut is already an explicit column
AFFINITY_SIG = ["esmif_ll", "proteinmpnn_ll", "ddg_bind", "epitope_dsasa",
                "iptm", "af2_pae", "af2_ptm", "esm2_pll", "ensemble_spread"]


def _full_sequence(muts, parent_fasta):
    """Reconstruct the full mutated antibody sequence from the FASTA reference, if available."""
    if not parent_fasta or not Path(parent_fasta).exists():
        return ""
    try:
        import models
        # Read the first sequence record from the FASTA (works for single-chain scFvs and Fabs).
        seq = []
        with open(parent_fasta) as fh:
            capture = False
            for line in fh:
                if line.startswith(">"):
                    capture = not seq  # take first record only
                    continue
                if capture:
                    seq.append(line.strip())
        parent_seq = "".join(seq)
        return models.apply_mutations(parent_seq, muts) if parent_seq else ""
    except Exception:
        return ""


def gather(db_path, parent_fasta=None) -> dict:
    """Per-stage products from the state DB. Returns {summary, proposed, filtered, scored}."""
    c = sqlite3.connect(str(db_path))
    c.row_factory = sqlite3.Row
    try:
        # stage SUMMARY (live counts across the queue + leaderboard)
        tasks = {f"{r['stage']}/{r['status']}": r["n"] for r in c.execute(
            "SELECT stage, status, COUNT(*) n FROM tasks GROUP BY stage, status")}
        n_scored = c.execute("SELECT COUNT(*) n FROM designs WHERE status='scored'").fetchone()["n"]
        n_filt = c.execute("SELECT COUNT(*) n FROM designs WHERE status='filtered'").fetchone()["n"]
        summary = {"tasks_by_stage": tasks, "designs_scored": n_scored, "designs_filtered": n_filt}

        def rows(status, order):
            out = []
            for r in c.execute(f"SELECT * FROM designs WHERE status=? ORDER BY {order}", (status,)):
                m = json.loads(r["metrics"]) if r["metrics"] else {}
                muts = (r["seq"] or "").split(",") if r["seq"] else []
                out.append({
                    "id": r["id"], "round": r["round"], "generation": m.get("generation", r["round"]),
                    "origin": r["origin"], "status": r["status"], "score": r["score"],
                    "n_mut": m.get("n_mut", len(muts)), "mutations": r["seq"],
                    "sequence": _full_sequence(muts, parent_fasta),
                    "structure": r["pdb"] or "",   # AlphaFold/Boltz output path (when wired)
                    **{k: m.get(k) for k in SCREEN_SIG + AFFINITY_SIG},
                })
            return out

        return {"summary": summary,
                "scored": rows("scored", "score DESC"),
                "filtered": rows("filtered", "round, id"),
                # proposed = mutation sets that entered the screen (from the queue)
                "proposed": [json.loads(r["payload"]).get("muts")
                             for r in c.execute("SELECT payload FROM tasks WHERE stage='phase1'")]}
    finally:
        c.close()


def render(data, top=25):
    s = data["summary"]
    print("== pipeline products ==")
    print("stage counts:", s["tasks_by_stage"])
    print(f"designs: {s['designs_scored']} scored, {s['designs_filtered']} filtered, "
          f"{len(data['proposed'])} proposed\n")
    print(f"-- top {top} scored (phase2 + final) --")
    cols = ["id", "score", "n_mut", "ensemble_spread", "esmif_ll", "proteinmpnn_ll", "iptm", "structure"]
    print("  " + "  ".join(f"{c:>14}" for c in cols))
    for v in data["scored"][:top]:
        print("  " + "  ".join(f"{str(v.get(c, ''))[:14]:>14}" for c in cols))
    print(f"\n-- {len(data['filtered'])} filtered at the phase-1 screen (sample) --")
    for v in data["filtered"][:min(8, top)]:
        print(f"  {v['id']}  n_mut={v['n_mut']}  plausibility={v.get('plausibility')}")


def export(data, work_dir, parent_fasta=None):
    out = Path(work_dir) / "review"
    out.mkdir(parents=True, exist_ok=True)
    fields = (["rank", "id", "round", "generation", "origin", "status", "score", "n_mut",
               "mutations", "sequence", "structure"] + SCREEN_SIG + AFFINITY_SIG)
    for name, recs, ranked in [("scored", data["scored"], True), ("filtered", data["filtered"], False)]:
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for i, v in enumerate(recs, 1):
                w.writerow({**v, "rank": i if ranked else ""})
    (out / "summary.json").write_text(json.dumps(data["summary"], indent=2))
    print(f"wrote {out}/scored.csv, filtered.csv, summary.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir")
    ap.add_argument("--config", help="campaign.yaml (to derive work_dir if --work-dir omitted)")
    ap.add_argument("--parent-fasta", help="reconstruct full sequences (cluster: cetuximab.fasta)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    wd = args.work_dir
    pf = args.parent_fasta
    if not wd and args.config:
        import common
        cfg = common.load_config(args.config)
        wd = str(common.work_dir(cfg))
        pf = pf or cfg.get("parent", {}).get("scfv_fasta")
    if not wd:
        ap.error("give --work-dir or --config")
    db = Path(wd) / "state" / "taskdb.sqlite"
    if not db.exists():
        ap.error(f"no state DB at {db}")
    data = gather(db, pf)
    render(data, args.top)
    if args.export:
        export(data, wd, pf)


if __name__ == "__main__":
    main()
