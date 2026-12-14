#!/usr/bin/env python3
"""Does Boltz-2 notice binding-killing mutations?

Input: manifest/out of boltz_mut_prep.py + boltz_run.py (WT + "bad" mutants with measured
ddG >= 1.5 + "ok" mutants with ddG <= 0.3, per complex; one diffusion sample each).

For every mutant the change relative to its own complex's WT co-fold is taken:
  d_iptm, d_ipsae   (mutant - WT; a detector of damage should be NEGATIVE for bad mutants)
  d_fnat            fraction of native contacts reproduced, mutant - WT
Reported:
  mean change for bad vs ok, per complex and pooled
  AUROC of "-change" for separating bad from ok, pooled and per complex (mean over complexes
  that have both classes), bootstrap CI over complexes
Caveats printed with the table: one seed per fold (seed-to-seed noise of ipTM is not
measured here), the MSA of the WT is reused for mutants, and the mutants were scored
against the WT experimental contacts.

Usage: python benchmark/boltz_mut_eval.py --manifest M --out-dir O --ipsae ipsae.py [--csv out.csv]
"""
from __future__ import annotations
import argparse, collections, csv, glob, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boltz_eval import load, contacts, run_ipsae  # noqa: E402


def auroc(pos, neg):
    """P(score_pos > score_neg), ties 0.5."""
    if not pos or not neg:
        return None
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return w / (len(pos) * len(neg))


def boot(vals, n=4000, seed=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    rng = random.Random(seed)
    m = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return sum(vals) / len(vals), m[int(0.025 * n)], m[int(0.975 * n) - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ipsae", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    rows = []
    native_cache = {}
    for it in json.load(open(a.manifest)):
        n = it["name"]
        base = os.path.join(a.out_dir, f"boltz_results_{n}", "predictions", n)
        pdb = os.path.join(base, f"{n}_model_0.pdb")
        if not os.path.exists(pdb):
            continue
        g1, g2 = it["groups"]
        if it["native"] not in native_cache:
            nat = load(it["native"], g1 + g2)
            native_cache[it["native"]] = (nat, contacts(nat, g1, g2))
        nat, cn = native_cache[it["native"]]
        cp = contacts(load(pdb, g1 + g2), g1, g2)
        conf = json.load(open(glob.glob(os.path.join(base, f"confidence_{n}_model_0.json"))[0]))
        pae = os.path.join(base, f"pae_{n}_model_0.npz")
        rows.append(dict(name=n, cid=it["cid"], mut=it["mut"], kind=it["kind"], ddg=it["ddg"],
                         iptm=conf.get("iptm"), ipsae=run_ipsae(a.ipsae, pae, pdb, g1, g2) if os.path.exists(pae) else None,
                         fnat=(len(cn & cp) / len(cn)) if cn else None))
    wt = {r["cid"]: r for r in rows if r["kind"] == "wt"}
    mut = []
    for r in rows:
        w = wt.get(r["cid"])
        if r["kind"] == "wt" or not w:
            continue
        d = {k: (r[k] - w[k]) if r[k] is not None and w[k] is not None else None for k in ("iptm", "ipsae", "fnat")}
        mut.append({**r, **{"d_" + k: v for k, v in d.items()}})
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mut[0].keys()))
            w.writeheader()
            w.writerows(mut)

    by_c = collections.defaultdict(list)
    for r in mut:
        by_c[r["cid"]].append(r)
    lines = [f"# Boltz-2 mutant sensitivity ({len(wt)} complexes, {len(mut)} mutants, "
             f"{sum(r['kind'] == 'bad' for r in mut)} bad / {sum(r['kind'] == 'ok' for r in mut)} ok)\n",
             "Change vs the complex's own WT fold. A damage detector has NEGATIVE change for bad and ~0 for ok.\n",
             "| complex | WT ipTM | WT ipSAE | n bad / ok | mean d_ipTM bad | mean d_ipTM ok | mean d_ipSAE bad | mean d_ipSAE ok |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    fmt = lambda v: "-" if v is None else f"{v:+.3f}"
    for cid, rs in by_c.items():
        b = [r for r in rs if r["kind"] == "bad"]
        o = [r for r in rs if r["kind"] == "ok"]
        lines.append(f"| {cid} | {wt[cid]['iptm']:.3f} | {fmt(wt[cid]['ipsae']).lstrip('+')} | {len(b)} / {len(o)} | "
                     f"{fmt(mean([r['d_iptm'] for r in b]))} | {fmt(mean([r['d_iptm'] for r in o]))} | "
                     f"{fmt(mean([r['d_ipsae'] for r in b]))} | {fmt(mean([r['d_ipsae'] for r in o]))} |")
    lines += ["", "## Can the change separate bad from ok mutants? (AUROC of the drop; 0.5 = no information)\n",
              "| signal | pooled AUROC | per-complex AUROC, mean [95% CI over complexes] | complexes |",
              "|---|---:|---|---:|"]
    for key in ("d_iptm", "d_ipsae", "d_fnat"):
        pos = [-r[key] for r in mut if r["kind"] == "bad" and r[key] is not None]
        neg = [-r[key] for r in mut if r["kind"] == "ok" and r[key] is not None]
        pooled = auroc(pos, neg)
        per = []
        for cid, rs in by_c.items():
            p = [-r[key] for r in rs if r["kind"] == "bad" and r[key] is not None]
            q = [-r[key] for r in rs if r["kind"] == "ok" and r[key] is not None]
            per.append(auroc(p, q))
        m, lo, hi = boot(per)
        lines.append(f"| {key} | {'-' if pooled is None else f'{pooled:.3f}'} | "
                     f"{'-' if m is None else f'{m:.3f} [{lo:.3f}, {hi:.3f}]'} | {sum(v is not None for v in per)} |")
    # measured-ddG correlation among all mutants of a complex
    lines += ["", "Caveats: one diffusion sample per fold (seed noise unmeasured); WT MSA reused for mutants; "
              "contacts compared with the WT experimental structure; Boltz-2 may have seen these complexes in training."]
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
