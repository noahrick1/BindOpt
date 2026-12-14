#!/usr/bin/env python3
"""Retrospective campaign replay on measured variants.

Question answered: "if the pipeline had to pick a slate of N designs out of these
variants, how many would really be among the best ones?" The pool is a set of
measured variants of one parent (AbBiBench); the truth is the measured binding score.
Nothing here is a lab test: the replay can only choose among variants someone already
measured, and the tools may have seen these structures in training.

For each assay and each selector (a single scorer, the pipeline composite, a
baseline) it takes the top-N and reports
  hit_rate     fraction of the slate that is a true "hit" (measured score in the top
               --hit-frac of the assay, default 10 %)
  enrichment   hit_rate / base rate (1.0 = random picking)
  best_pct     percentile (0-100) of the best measured variant in the slate
  top10_found  how many of the assay's true top-10 variants the slate contains
  diversity    mean pairwise (1 - Jaccard) of the slate's mutation sets
  spearman     rank correlation over ALL variants (whole-pool view, not just the slate)
Units of replication are system GROUPS (assays of the same antibody/complex are
averaged first, then groups are averaged), and every CI is a bootstrap over groups.
`--paired A,B` prints the paired difference of selector A minus B.

Selectors (higher = predicted better):
  esmif, proteinmpnn, thermompnn(-ddg_stab), esm2, add_wt   single scorers
  stabddg        -StaB-ddG binding ddG (positive ddG = weaker binding)
  rankavg3       mean rank of esmif, proteinmpnn and stabddg (a plain vote, no ranges to tune)
  composite      pipeline/scoring.py score() on the metrics WITHOUT stabddg, i.e. the pipeline as it was
  composite_stab the same composite with the stabddg signal added
  blosum62       sum of BLOSUM62 scores of the substitutions (conservative = better)
  fewer_muts     fewer mutations first (ties random)
  random         expectation computed analytically / by seeded draws
Any of --selectors may also be `name=path.jsonl` (rows {assay,id,score}) for new scorers.

Usage:
  python benchmark/replay.py --replay <dir> [--n 20,50,100] [--hit-frac 0.1]
        [--paired composite,esmif] [--groups all|tune|heldout] [--md out.md] [--json out.json]
"""
from __future__ import annotations
import argparse, json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import scoring  # noqa: E402  (the pipeline's own composite)

# assays of the same antibody/complex share a group; the group is the unit of replication
GROUPS = {
    "lysozyme_D1.3": ["1mlc", "1mlc_LC"],
    "vegf_G6": ["2fjg", "g6_LC"],
    "n8z": ["1n8z"],
    "flu_HA": ["3gbn", "4fqi"],
    "5a12": ["5a12_ang2", "5a12_vegf"],
    "aayl": ["aayl49", "aayl49_ML", "aayl50", "aayl51", "aayl52"],
}
# Score direction is undocumented in AbBiBench. In these two assays the TOP-scoring variants are the
# LEAST conservative substitutions (opposite of every other assay) and all scorers, BLOSUM62
# included, correlate at about -0.4, so "higher = stronger" is probably inverted there. Excluded
# from the headline numbers until the direction is confirmed from the source paper (--include-uncertain).
DIRECTION_UNCERTAIN = {"1mlc", "1mlc_LC"}

# fixed before any tuning: whole families go to one side so nothing leaks
SPLIT = {"tune": ["lysozyme_D1.3", "flu_HA", "aayl"], "heldout": ["vegf_G6", "n8z", "5a12"]}


# ---------------------------------------------------------------- statistics
def rank(xs):
    idx = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and xs[idx[j + 1]] == xs[idx[i]]:
            j += 1
        for k in range(i, j + 1):
            r[idx[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def boot_ci(vals, n=4000, seed=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return sum(vals) / len(vals), means[int(0.025 * n)], means[int(0.975 * n) - 1]


# ---------------------------------------------------------------- data
def load_assay(replay, assay):
    d = os.path.join(replay, assay)
    var = {j["id"]: j for j in map(json.loads, open(os.path.join(d, "variants.jsonl")))}
    sc = {j["id"]: j for j in map(json.loads, open(os.path.join(d, "scores.jsonl")))}
    info = json.load(open(os.path.join(d, "parent.json")))
    return var, sc, info


def blosum_fn():
    try:
        from Bio.Align import substitution_matrices
        M = substitution_matrices.load("BLOSUM62")
        return lambda muts: sum(M[m[0]][m[-1]] for m in muts)
    except Exception:
        return None


def selector_values(var, sc, extra, assay, blosum):
    """{selector: {id: value}} with higher = predicted better; ids lacking a value are absent."""
    out = {k: {} for k in ("esmif", "proteinmpnn", "thermompnn", "esm2", "add_wt", "composite",
                           "stabddg", "rankavg3", "composite_stab",
                           "blosum62", "fewer_muts")}
    for i, v in var.items():
        s = sc.get(i, {})
        ok = lambda x: x is not None and x == x
        if ok(s.get("esmif_ll")):
            out["esmif"][i] = s["esmif_ll"]
        if ok(s.get("proteinmpnn_ll")):
            out["proteinmpnn"][i] = s["proteinmpnn_ll"]
        if ok(s.get("ddg_stab")):
            out["thermompnn"][i] = -s["ddg_stab"]
        if ok(s.get("esm2_pll")):
            out["esm2"][i] = s["esm2_pll"]
        if ok(s.get("add_wt")):
            out["add_wt"][i] = s["add_wt"]
        if ok(s.get("stabddg")):
            out["stabddg"][i] = -s["stabddg"]
        m = {}
        for k_src, k_dst in (("esmif_ll", "esmif_ll"), ("proteinmpnn_ll", "proteinmpnn_ll"),
                             ("ddg_stab", "ddg_stab"), ("esm2_pll", "plm_ll")):
            if ok(s.get(k_src)):
                m[k_dst] = s[k_src]
        if m:
            out["composite"][i] = scoring.score(m)
            if ok(s.get("stabddg")):
                out["composite_stab"][i] = scoring.score({**m, "stabddg": s["stabddg"]})
        if blosum:
            out["blosum62"][i] = blosum(v["muts"])
        out["fewer_muts"][i] = -v["n_mut"]
    # plain vote of three signals: mean of the ranks (0..1) over the variants that have all three
    trio = [out["esmif"], out["proteinmpnn"], out["stabddg"]]
    common_ids = [i for i in var if all(i in t for t in trio)]
    if len(common_ids) >= 30:
        n = len(common_ids)
        acc = {i: 0.0 for i in common_ids}
        for t in trio:
            order = sorted(common_ids, key=lambda i: t[i])
            j = 0
            while j < n:                       # average ranks over ties
                k = j
                while k + 1 < n and t[order[k + 1]] == t[order[j]]:
                    k += 1
                for q in range(j, k + 1):
                    acc[order[q]] += (j + k) / 2 / max(n - 1, 1)
                j = k + 1
        out["rankavg3"] = {i: a / 3 for i, a in acc.items()}
    for name, table in extra.items():
        out[name] = {i: table[(assay, i)] for i in var if (assay, i) in table}
    return out


def jaccard_div(slate):
    sets = [set(v["muts"]) for v in slate]
    n, tot, cnt = len(sets), 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            u = len(sets[i] | sets[j])
            tot += 1 - (len(sets[i] & sets[j]) / u if u else 1.0)
            cnt += 1
    return tot / cnt if cnt else None


def assay_metrics(var, vals, ns, hit_frac, rng, tie_noise=True):
    ids = [i for i in var if i in vals]
    if len(ids) < 30:
        return None
    truth = {i: var[i]["score"] for i in var}
    order_truth = sorted(var, key=lambda i: -truth[i])
    n_all = len(order_truth)
    k_hit = max(1, int(round(hit_frac * n_all)))
    hits = set(order_truth[:k_hit])
    top10 = set(order_truth[:10])
    pct = {i: 100.0 * (1 - r / n_all) for r, i in enumerate(order_truth)}
    # rank by value; ties broken randomly (a clamped scorer must not win by input order)
    jitter = {i: rng.random() for i in ids}
    ranked = sorted(ids, key=lambda i: (-vals[i], jitter[i]))
    res = {"coverage": len(ids) / n_all,
           "spearman": spearman([vals[i] for i in ids], [truth[i] for i in ids]),
           "distinct_values": len({round(vals[i], 6) for i in ids}) / len(ids)}
    base = len(hits) / n_all
    for n in ns:
        n_eff = min(n, len(ranked))
        slate = ranked[:n_eff]
        hr = sum(1 for i in slate if i in hits) / n_eff
        res[f"hit@{n}"] = hr
        res[f"enrich@{n}"] = hr / base if base else None
        res[f"best_pct@{n}"] = max(pct[i] for i in slate)
        res[f"top10@{n}"] = len(top10 & set(slate))
        res[f"div@{n}"] = jaccard_div([var[i] for i in slate])
    return res


def random_metrics(var, ns, hit_frac):
    n_all = len(var)
    k_hit = max(1, int(round(hit_frac * n_all)))
    res = {"coverage": 1.0, "spearman": 0.0, "distinct_values": 1.0}
    base = k_hit / n_all
    for n in ns:
        n_eff = min(n, n_all)
        res[f"hit@{n}"] = base
        res[f"enrich@{n}"] = 1.0
        # expected best percentile of n random draws from n_all
        res[f"best_pct@{n}"] = 100.0 * n_eff / (n_eff + 1)
        res[f"top10@{n}"] = 10.0 * n_eff / n_all
        res[f"div@{n}"] = None
    return res


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--n", default="20,50,100")
    ap.add_argument("--hit-frac", type=float, default=0.10)
    ap.add_argument("--selectors", default="composite,composite_stab,esmif,proteinmpnn,stabddg,rankavg3,thermompnn,esm2,add_wt,blosum62,fewer_muts")
    ap.add_argument("--paired", default="")
    ap.add_argument("--groups", default="all", choices=["all", "tune", "heldout"])
    ap.add_argument("--include-uncertain", action="store_true",
                    help="also use assays whose score direction is doubtful (DIRECTION_UNCERTAIN)")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ns = [int(x) for x in a.n.split(",")]
    rng = random.Random(0)
    blosum = blosum_fn()

    extra = {}
    sel_names = []
    for s in a.selectors.split(","):
        if "=" in s:
            name, path = s.split("=", 1)
            extra[name] = {(j["assay"], j["id"]): j["score"] for j in map(json.loads, open(path))}
            sel_names.append(name)
        else:
            sel_names.append(s)
    if "blosum62" in sel_names and blosum is None:
        sel_names.remove("blosum62")
        print("note: biopython not available, BLOSUM62 baseline skipped")

    groups = {g: [x for x in assays if os.path.exists(os.path.join(a.replay, x, "scores.jsonl"))
                  and (a.include_uncertain or x not in DIRECTION_UNCERTAIN)]
              for g, assays in GROUPS.items()}
    if a.groups != "all":
        groups = {g: v for g, v in groups.items() if g in SPLIT[a.groups]}
    groups = {g: v for g, v in groups.items() if v}

    per_assay = {}   # (selector, assay) -> metrics
    rand_assay = {}
    info_rows = []
    for g, assays in groups.items():
        for assay in assays:
            var, sc, info = load_assay(a.replay, assay)
            vals = selector_values(var, sc, extra, assay, blosum)
            for s in sel_names:
                m = assay_metrics(var, vals.get(s, {}), ns, a.hit_frac, rng)
                if m:
                    per_assay[(s, assay)] = m
            rand_assay[assay] = random_metrics(var, ns, a.hit_frac)
            nm = sorted(v["n_mut"] for v in var.values())
            info_rows.append((g, assay, len(var), nm[0], nm[len(nm) // 2], nm[-1], info["chain"]))

    metrics = ["spearman"] + [f"{k}@{n}" for n in ns for k in ("hit", "enrich", "best_pct", "top10", "div")] + ["distinct_values", "coverage"]

    def group_means(sel, metric, src):
        vals = []
        for g, assays in groups.items():
            xs = [src[(sel, x)][metric] for x in assays if (sel, x) in src and src[(sel, x)].get(metric) is not None] \
                if src is per_assay else [rand_assay[x][metric] for x in assays if rand_assay[x].get(metric) is not None]
            if xs:
                vals.append(sum(xs) / len(xs))
        return vals

    summary = {}
    for s in sel_names + ["random"]:
        summary[s] = {}
        for mt in metrics:
            v = group_means(s, mt, per_assay) if s != "random" else group_means(None, mt, rand_assay)
            summary[s][mt] = boot_ci(v) + (v,)

    lines = []
    lines.append(f"# Replay: {len(groups)} system groups, {sum(len(v) for v in groups.values())} assays "
                 f"(hit = top {a.hit_frac:.0%} measured; N = {ns})\n")
    lines.append("| group | assay | variants | muts min/med/max | chain |")
    lines.append("|---|---|---:|---|---|")
    for g, assay, n, lo, md, hi, ch in info_rows:
        lines.append(f"| {g} | {assay} | {n} | {lo}/{md}/{hi} | {ch} |")
    lines.append("")
    for n in ns:
        lines.append(f"## Slate of {n}\n")
        lines.append("| selector | hit rate | enrichment (x random) | best pct in slate | true top-10 found | diversity |")
        lines.append("|---|---|---|---|---|---|")
        for s in sel_names + ["random"]:
            def f(mt, fmt):
                m, lo, hi, _ = summary[s][mt]
                return "-" if m is None else f"{fmt % m} [{fmt % lo}, {fmt % hi}]"
            lines.append(f"| {s} | {f(f'hit@{n}', '%.3f')} | {f(f'enrich@{n}', '%.2f')} | "
                         f"{f(f'best_pct@{n}', '%.1f')} | {f(f'top10@{n}', '%.2f')} | {f(f'div@{n}', '%.2f')} |")
        lines.append("")
    lines.append("## Whole-pool rank correlation (Spearman, all variants)\n")
    lines.append("| selector | mean over groups [95% CI] | distinct values (1 = no ties) |")
    lines.append("|---|---|---|")
    for s in sel_names:
        m, lo, hi, _ = summary[s]["spearman"]
        d = summary[s]["distinct_values"][0]
        lines.append(f"| {s} | {'-' if m is None else f'{m:.3f} [{lo:.3f}, {hi:.3f}]'} | {'-' if d is None else f'{d:.2f}'} |")
    lines.append("")
    lines.append("### Per assay Spearman\n")
    lines.append("| assay | " + " | ".join(sel_names) + " |")
    lines.append("|---|" + "---:|" * len(sel_names))
    for g, assays in groups.items():
        for x in assays:
            row = [f"{per_assay[(s, x)]['spearman']:.2f}" if (s, x) in per_assay and per_assay[(s, x)]["spearman"] is not None else "-" for s in sel_names]
            lines.append(f"| {x} | " + " | ".join(row) + " |")
    lines.append("")
    if a.paired:
        A, B = a.paired.split(",")
        lines.append(f"## Paired difference {A} - {B} (bootstrap over groups)\n")
        lines.append("| metric | difference [95% CI] | CI excludes 0 |")
        lines.append("|---|---|---|")
        for mt in ["spearman"] + [f"{k}@{n}" for n in ns for k in ("hit", "enrich", "top10")]:
            va = group_means(A, mt, per_assay)
            vb = group_means(B, mt, per_assay)
            gl = list(groups)
            diffs = []
            for g in gl:
                xa = [per_assay[(A, x)][mt] for x in groups[g] if (A, x) in per_assay and per_assay[(A, x)].get(mt) is not None]
                xb = [per_assay[(B, x)][mt] for x in groups[g] if (B, x) in per_assay and per_assay[(B, x)].get(mt) is not None]
                if xa and xb:
                    diffs.append(sum(xa) / len(xa) - sum(xb) / len(xb))
            m, lo, hi = boot_ci(diffs)
            if m is not None:
                lines.append(f"| {mt} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {'yes' if lo > 0 or hi < 0 else 'no'} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    if a.json:
        json.dump({"summary": {s: {mt: v[:3] for mt, v in d.items()} for s, d in summary.items()},
                   "per_assay": {f"{s}|{x}": m for (s, x), m in per_assay.items()}},
                  open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
