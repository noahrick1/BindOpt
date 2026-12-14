#!/usr/bin/env python3
"""Evaluate scorers on the SKEMPI benchmark prepared by skempi_prep.py.

Convention: a scorer returns a number where HIGHER = predicted STRONGER binding
(the pipeline's convention). SKEMPI ddg is positive for WEAKER binding, so the
true "gain" is -ddg.

Metrics, per stratum (antibody / protease / other / tcr). Complexes are the unit
of replication, so every confidence interval is a bootstrap over COMPLEXES:
  spearman   mean over complexes of the Spearman correlation of score vs gain
             (complexes with >= --min-n mutations and non-constant data)
  auroc      mean over complexes of AUROC for "improver" (ddg < -0.3) vs
             "non-improver" (ddg > 0); complexes need both classes
  top_gain   mean over complexes of: mean true ddg of the top 20 % by score minus
             the complex mean ddg (kcal/mol; NEGATIVE = the scorer's picks bind
             better than average). The number that matters for picking improvers.
  paired     paired-bootstrap difference vs --baseline (CI excluding 0 = real)

Score files: JSONL {pdb, chain, mut, score}, one file per scorer, passed as
name=path. Mutations a scorer did not score are skipped for that scorer only;
the table prints coverage so a scorer that failed on many complexes is visible.

Usage:
  python benchmark/evaluate.py --mutations M.jsonl --baseline esmif \
      esmif=scores_esmif.jsonl foldx=scores_foldx.jsonl [--md out.md] [--json out.json]
"""
from __future__ import annotations
import argparse, collections, json, math, sys
import numpy as np

IMPROVE, WORSE = -0.3, 0.0
MIN_N = 8
TOP_FRAC = 0.2


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    xs = x[order]
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc(score: np.ndarray, pos: np.ndarray) -> float:
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rank(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top_gain(score: np.ndarray, ddg: np.ndarray) -> float:
    k = max(1, int(round(TOP_FRAC * len(score))))
    idx = np.argsort(-score, kind="mergesort")[:k]
    return float(ddg[idx].mean() - ddg.mean())


def per_complex(rows: list, scores: dict) -> dict:
    """{pdb: dict(spearman, auroc, top_gain, n)} over complexes passing filters.
    A complex is (pdb, chain): the pipeline mutates one chain at a time."""
    by = collections.defaultdict(list)
    for r in rows:
        s = scores.get((r["pdb"], r["chain"], r["mut"]))
        if s is not None and math.isfinite(s):
            by[(r["pdb"], r["chain"])].append((s, r["ddg"]))
    out = {}
    for key, v in by.items():
        if len(v) < MIN_N:
            continue
        sc = np.array([x[0] for x in v])
        dd = np.array([x[1] for x in v])
        keep = (dd < IMPROVE) | (dd > WORSE)
        out[key] = dict(
            n=len(v),
            spearman=spearman(sc, -dd),
            auroc=auroc(sc[keep], (dd < IMPROVE)[keep]) if keep.sum() >= 3 else float("nan"),
            top_gain=top_gain(sc, dd),
        )
    return out


def _mean(vals) -> float:
    v = [x for x in vals if math.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def boot_ci(per: dict, metric: str, n_boot=2000, seed=0):
    keys = [k for k in per if math.isfinite(per[k][metric])]
    if not keys:
        return float("nan"), float("nan"), float("nan")
    vals = np.array([per[k][metric] for k in keys])
    rng = np.random.default_rng(seed)
    bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)]
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_ci(pa: dict, pb: dict, metric: str, n_boot=2000, seed=1):
    keys = [k for k in pa if k in pb and math.isfinite(pa[k][metric]) and math.isfinite(pb[k][metric])]
    if len(keys) < 3:
        return float("nan"), float("nan"), float("nan"), len(keys)
    d = np.array([pa[k][metric] - pb[k][metric] for k in keys])
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(keys)


def load_scores(path: str) -> dict:
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[(r["pdb"], r["chain"], r["mut"])] = r["score"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--baseline", default=None, help="scorer name to compare the others against")
    ap.add_argument("--strata", default="antibody,protease,other,tcr")
    ap.add_argument("--min-n", type=int, default=globals()["MIN_N"], help="min mutations per (pdb, chain) to count a complex")
    ap.add_argument("--subset", default="",
                    help="comma list of filters: nonala (drop mutations TO alanine), iface (COR/RIM/SUP "
                         "positions), binderside (mutated chain is on the first side of the complex id)")
    ap.add_argument("--exclude", default=None, help="JSONL of {pdb, chain, mut} to drop for ALL scorers")
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("scorers", nargs="+", help="name=scores.jsonl")
    a = ap.parse_args()
    globals()["MIN_N"] = a.min_n  # per_complex() reads the module-level value

    rows = [json.loads(l) for l in open(a.mutations) if l.strip()]
    flt = {f for f in a.subset.split(",") if f}
    if "nonala" in flt:
        rows = [r for r in rows if r["aa"] != "A"]
    if "iface" in flt:
        rows = [r for r in rows if r["location"] in ("COR", "RIM", "SUP")]
    if "binderside" in flt:
        rows = [r for r in rows if r["chain"] in r["cid"].split("_")[1]]
    if a.exclude:
        bad = {(j["pdb"], j["chain"], j["mut"]) for j in map(json.loads, open(a.exclude)) if j}
        rows = [r for r in rows if (r["pdb"], r["chain"], r["mut"]) not in bad]
    print(f"# {len(rows)} mutations after filters {sorted(flt) or 'none'}", file=sys.stderr)
    scores = {}
    for spec in a.scorers:
        name, _, path = spec.partition("=")
        scores[name] = load_scores(path)
    strata = a.strata.split(",")
    res, lines = {}, []
    lines.append("| stratum | scorer | complexes | coverage | Spearman [95% CI] | AUROC [95% CI] | top-20% ddG vs mean [95% CI] |")
    lines.append("|---|---|---|---|---|---|---|")
    for st in strata:
        srows = [r for r in rows if r["stratum"] == st]
        if not srows:
            continue
        pcs = {}
        for name, sc in scores.items():
            pc = per_complex(srows, sc)
            pcs[name] = pc
            cov = sum(1 for r in srows if (r["pdb"], r["chain"], r["mut"]) in sc) / len(srows)
            cells = []
            for met in ("spearman", "auroc", "top_gain"):
                m, lo, hi = boot_ci(pc, met)
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" if met != "auroc" else f"{m:.3f} [{lo:.3f}, {hi:.3f}]")
            lines.append(f"| {st} | {name} | {len(pc)} | {cov:.0%} | " + " | ".join(cells) + " |")
            res[(st, name)] = dict(complexes=len(pc), coverage=cov,
                                   **{m: boot_ci(pc, m) for m in ("spearman", "auroc", "top_gain")})
        if a.baseline and a.baseline in pcs:
            for name, pc in pcs.items():
                if name == a.baseline:
                    continue
                d, lo, hi, n = paired_ci(pc, pcs[a.baseline], "spearman")
                tag = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "n.s.")
                lines.append(f"| {st} | {name} - {a.baseline} (paired, {n} cx) | | | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {tag} | | |")
                res[(st, name, "paired_spearman")] = (d, lo, hi, n)
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    if a.json:
        json.dump({"|".join(k): v for k, v in res.items()}, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
