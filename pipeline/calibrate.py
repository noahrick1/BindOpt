#!/usr/bin/env python3
"""Calibrate the zero-shot ensemble on real measured KDs.

Pure ANALYSIS (touches no model). Run it before a big campaign to see how far the signals
can be trusted on your system. Operates on:
  - examples/egfr_scfv/measured_kd/  (the 12 follow-up binders + 36 filtered scFvs; measured KD/labels)
  - a --scores JSONL the REAL run produces, one object per calibration variant:
        {"name": "...", "muts": [...], "metrics": {esmif_ll, proteinmpnn_ll, ...}}
    (so we can recompute scoring.score and ablate individual signals)

Reports:
  * Spearman(ensemble score, measured KD)         on the follow-up 12   -- can it ORDER winners?
  * AUROC(ensemble score, binder vs non-binder)   on the filtered 36 -- separate binders from duds?
  * per-signal ABLATION (drop each signal, see Spearman move)        -- does any single proxy carry/poison it?
  * gate-vs-affinity divergence (if gate metrics present)            -- the gate-metric trap, quantified
  * EPISTASIS (with --singles): dLL(set) vs sum dLL(singles), and how many winning
    singles score <= WT (i.e. how many an additive proposer would prune)

Stats are pure-Python (no scipy/sklearn) so this runs anywhere, including air-gapped.
`python pipeline/calibrate.py --self-check` validates the math on synthetic data.
"""
from __future__ import annotations
import argparse
import csv
import json
import statistics
from pathlib import Path

import scoring

REPO = Path(__file__).resolve().parent.parent
CALIB_DIR = REPO / "examples" / "egfr_scfv" / "measured_kd"


# ---- pure-python statistics --------------------------------------------------
def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys) -> float:
    if len(xs) < 2:
        return float("nan")
    rx, ry = _rank(xs), _rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def auroc(scores, labels) -> float:
    """P(score(pos) > score(neg)); labels are 0/1. Mann-Whitney form with tie=0.5."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((sp > sn) + 0.5 * (sp == sn) for sp in pos for sn in neg)
    return wins / (len(pos) * len(neg))


# ---- calibration data --------------------------------------------------------
def _median_kd_nM(ev_json: str):
    ev = json.loads(ev_json)
    ks = [e["value"] for e in ev if e.get("type") == "experimental" and e.get("metric") == "kd"
          and isinstance(e.get("value"), (int, float))]
    return statistics.median(ks) * 1e9 if ks else None


def _is_binder(ev_json: str):
    ev = json.loads(ev_json)
    bs = [e["value"] for e in ev if e.get("type") == "experimental" and e.get("metric") == "binding"]
    return (sum(bool(b) for b in bs) * 2 >= len(bs)) if bs else None


def load_calibration(calib_dir=CALIB_DIR) -> dict:
    """{name: {kd_nM, binder, source}} across both calibration CSVs."""
    out = {}
    for fn, src in [("cradle_followups.csv", "cradle12"),
                    ("filtered_scfvs.csv", "filtered36")]:
        p = Path(calib_dir) / fn
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            out[r["name"]] = {"kd_nM": _median_kd_nM(r["evaluations"]),
                              "binder": _is_binder(r["evaluations"]), "source": src}
    return out


# ---- the report --------------------------------------------------------------
def calibrate(scores_rows, calib=None, weights=None, singles=None) -> dict:
    """scores_rows: list of {name, muts, metrics}. Returns the calibration report dict."""
    calib = calib or load_calibration()
    rep = {}

    def matched(pred):
        xs = []
        for row in scores_rows:
            c = calib.get(row.get("name"))
            if c and pred(c):
                xs.append((row, c))
        return xs

    # 1. order the winners (follow-up 12): Spearman(score, -KD)  (higher score <-> lower KD)
    c12 = matched(lambda c: c["source"] == "cradle12" and c["kd_nM"])
    if c12:
        sc = [scoring.score(r["metrics"], weights) for r, _ in c12]
        nkd = [-c["kd_nM"] for _, c in c12]
        rep["cradle12_spearman_score_vs_negKD"] = round(spearman(sc, nkd), 3)
        rep["cradle12_n"] = len(c12)

    # 2. binders vs duds (filtered 36): AUROC
    f36 = matched(lambda c: c["source"] == "filtered36" and c["binder"] is not None)
    if f36:
        sc = [scoring.score(r["metrics"], weights) for r, _ in f36]
        lab = [1 if c["binder"] else 0 for _, c in f36]
        rep["filtered36_auroc_binder"] = round(auroc(sc, lab), 3)
        rep["filtered36_n"] = len(f36)
        rep["filtered36_binders"] = sum(lab)

    # 3. per-signal ablation on the follow-up 12 (drop each affinity signal, watch Spearman)
    if c12:
        base = rep.get("cradle12_spearman_score_vs_negKD")
        abl = {}
        present = set()
        for r, _ in c12:
            present |= set(scoring.affinity_signals(r["metrics"]))
        for sig in sorted(present):
            sc = [scoring.score({k: v for k, v in r["metrics"].items() if k != sig}, weights)
                  for r, _ in c12]
            abl[sig] = round(spearman(sc, nkd) - base, 3)  # delta vs full ensemble
        rep["ablation_delta_spearman"] = abl  # negative = signal HELPS; ~0 = inert; positive = signal HURTS

    # 4. gate-vs-affinity divergence (the gate-metric trap), if gate metrics were logged
    if c12 and any("af2_pae" in r["metrics"] or "esm2_pll" in r["metrics"] for r, _ in c12):
        def gate(m):
            g = []
            if "af2_pae" in m: g.append(scoring._norm(m["af2_pae"], 20.0, 5.0))
            if "af2_ptm" in m: g.append(scoring._norm(m["af2_ptm"], 0.5, 0.9))
            if "esm2_pll" in m: g.append(scoring._norm(m["esm2_pll"], -4.0, -1.0))
            return sum(g) / len(g) if g else 0.0
        rep["gate_spearman_vs_negKD"] = round(spearman([gate(r["metrics"]) for r, _ in c12], nkd), 3)
        rep["note_gate"] = ("gate << affinity Spearman => the test-selection gate does NOT track "
                            "affinity (the gate-metric trap). Test gate-passers AND best-affinity designs.")

    # 5. epistasis discovery (needs --singles: {set_name: {set_ll, singles:[ll,...], wt_ll}})
    if singles:
        epi = {}
        for name, d in singles.items():
            ssum = sum(d["singles"])
            epi[name] = {
                "dLL_set_minus_sum_singles": round(d["set_ll"] - ssum, 3),  # >0 => super-additive
                "winning_singles_below_WT": sum(1 for x in d["singles"] if x <= d["wt_ll"]),
                "n_singles": len(d["singles"]),
            }
        rep["epistasis"] = epi
        sup = [v["dLL_set_minus_sum_singles"] for v in epi.values()]
        rep["epistasis_super_additive_frac"] = round(sum(x > 0 for x in sup) / len(sup), 2) if sup else None
        rep["decision_gate"] = ("super-additive => spine='epistasis, provable in LL'; "
                                "additive-but-KD-disagrees => trigger A4 (preorganization).")
    return rep


def _self_check():
    """Validate the stats + plumbing on synthetic monotonic data (no models)."""
    calib = {f"win{i}": {"kd_nM": (i + 1) * 0.5, "binder": True, "source": "cradle12"} for i in range(8)}
    calib.update({f"dud{i}": {"kd_nM": 1000.0, "binder": False, "source": "filtered36"} for i in range(6)})
    calib.update({f"good{i}": {"kd_nM": 2.0, "binder": True, "source": "filtered36"} for i in range(6)})
    rows = []
    for name, c in calib.items():
        # make esmif_ll monotonically BETTER (less negative) for lower KD / binders
        ll = -0.5 - (c["kd_nM"] / 1000.0) * 1.7
        rows.append({"name": name, "muts": [], "metrics": {
            "esmif_ll": ll, "proteinmpnn_ll": ll, "plausibility": -0.5, "ddg_stab": -1.0}})
    rep = calibrate(rows, calib=calib)
    assert rep["cradle12_spearman_score_vs_negKD"] > 0.9, rep
    assert rep["filtered36_auroc_binder"] > 0.9, rep
    print("calibrate self-check OK:", {k: rep[k] for k in (
        "cradle12_spearman_score_vs_negKD", "filtered36_auroc_binder")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-dir", default=str(CALIB_DIR))
    ap.add_argument("--scores", help="JSONL: one {name, muts, metrics} per calibration variant (from the real run)")
    ap.add_argument("--singles", help="JSON: {set_name: {set_ll, singles:[...], wt_ll}} for the epistasis test")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        _self_check(); return
    if not args.scores:
        ap.error("--scores is required (the real-run ensemble outputs for the calibration variants)")
    rows = [json.loads(l) for l in open(args.scores) if l.strip()]
    singles = json.load(open(args.singles)) if args.singles else None
    rep = calibrate(rows, calib=load_calibration(args.calib_dir), singles=singles)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
