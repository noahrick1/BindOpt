#!/usr/bin/env python3
"""Do single-mutation effects add up? (measured data only, no model involved)

For every SKEMPI 2.0 multi-mutant whose single mutations were ALL measured in the
same complex entry, compare the measured ddG of the combination with the sum of the
measured ddGs of its parts. The pipeline's `add_wt` signal and ThermoMPNN's stability
sum both assume additivity, and a design with 5-15 mutations bets on it.

  ddG = RT ln(Kd_mut / Kd_wt)  (kcal/mol, positive = weaker binding)

Reported by number of mutations n (2, 3, 4+) and by interface type:
  pairs        multi-mutants with all parts measured
  spearman     rank correlation of (sum of parts) vs measured combination
  mae          mean |measured - sum|   (kcal/mol)
  slope        least-squares slope of measured on sum (1.0 = perfectly additive)
  sign_agree   fraction where sum and measured agree on improves (<0) / worsens (>0)
  improvers_ok among combinations whose parts are all individually neutral-or-better
               (ddG <= 0.3), the fraction that is itself neutral-or-better
Spearman CIs are bootstrap over complexes (PDB entries).

Usage: python benchmark/additivity.py --csv <cache>/skempi_v2.csv [--md out.md]
"""
from __future__ import annotations
import argparse, collections, csv, math, random, sys

RT = 0.0019872 * 298.15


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
    if len(a) < 5:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def slope(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    den = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den else None


def load(path):
    """{pdb: {frozenset(mutations): (ddg, type)}} with replicate measurements averaged."""
    acc = collections.defaultdict(list)
    kind = {}
    for r in csv.DictReader(open(path), delimiter=";"):
        try:
            mut, wt = float(r["Affinity_mut_parsed"]), float(r["Affinity_wt_parsed"])
        except ValueError:
            continue
        if mut <= 0 or wt <= 0:
            continue
        t = r.get("Temperature") or ""
        T = float(t[:3]) if t[:3].isdigit() else 298.15
        ddg = 0.0019872 * T * math.log(mut / wt)
        key = (r["#Pdb"], frozenset(r["Mutation(s)_PDB"].split(",")))
        acc[key].append(ddg)
        kind[r["#Pdb"]] = r["Hold_out_type"] or "other"
    out = collections.defaultdict(dict)
    for (pdb, ms), v in acc.items():
        out[pdb][ms] = sum(v) / len(v)
    return out, kind


def boot(vals_by_pdb, fn, n=2000, seed=1):
    pdbs = list(vals_by_pdb)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        pick = rng.choices(pdbs, k=len(pdbs))
        x = [a for p in pick for a, _ in vals_by_pdb[p]]
        y = [b for p in pick for _, b in vals_by_pdb[p]]
        s = fn(x, y)
        if s is not None:
            stats.append(s)
    stats.sort()
    return (stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]) if len(stats) > 20 else (None, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    data, kind = load(a.csv)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))  # (type, nbin) -> pdb -> [(sum, meas)]
    for pdb, tab in data.items():
        for ms, meas in tab.items():
            n = len(ms)
            if n < 2:
                continue
            parts = [tab.get(frozenset([m])) for m in ms]
            if any(p is None for p in parts):
                continue
            t = kind[pdb]
            tt = "antibody-antigen" if t.startswith("AB") else ("protease-inhibitor" if t.startswith("Pr") else "other")
            nb = str(n) if n < 4 else "4+"
            for key in ((tt, nb), ("all", nb), (tt, "all"), ("all", "all")):
                groups[key][pdb].append((sum(parts), meas, [p <= 0.3 for p in parts]))
    lines = ["# Additivity of measured single-mutation effects (SKEMPI 2.0)\n",
             "| interface | n mutations | combos | complexes | Spearman sum-vs-measured [CI] | MAE (kcal/mol) | slope | sign agree | neutral parts -> neutral combo |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for (tt, nb) in sorted(groups, key=lambda k: (k[0] != "all", k[0], k[1])):
        g = groups[(tt, nb)]
        xs = [s for p in g.values() for s, _, _ in p]
        ys = [m for p in g.values() for _, m, _ in p]
        if len(xs) < 8:
            continue
        sp = spearman(xs, ys)
        lo, hi = boot({p: [(s, m) for s, m, _ in v] for p, v in g.items()}, spearman)
        mae = sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs)
        sl = slope(xs, ys)
        sg = sum(1 for x, y in zip(xs, ys) if (x < 0) == (y < 0) or abs(x) < 0.1) / len(xs)
        neut = [(m <= 0.3) for p in g.values() for s, m, parts in p if all(parts)]
        nk = f"{sum(neut) / len(neut):.2f} (n={len(neut)})" if neut else "-"
        ci = f"{sp:.2f} [{lo:.2f}, {hi:.2f}]" if lo is not None else f"{sp:.2f}"
        lines.append(f"| {tt} | {nb} | {len(xs)} | {len(g)} | {ci} | {mae:.2f} | {sl:.2f} | {sg:.2f} | {nk} |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
