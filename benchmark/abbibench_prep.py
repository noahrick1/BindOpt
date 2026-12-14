#!/usr/bin/env python3
"""Turn AbBiBench assays into replay inputs.

For each assay (metadata.json entry) this writes <out>/<assay>/:
  variants.jsonl   {"id", "muts": ["A5V", ...], "score", "n_mut"}  (one mutated chain)
  parent.json      {"assay", "pdb", "chain", "chain_len", "partner_chains", "parent_seq",
                    "parent_score" (score of the 0-mutation row, if present), counts...}

Conventions (same as the pipeline): the parent is the chain sequence found in the
structure; position = 1-based index into that chain's sequence; one chain is mutated
per assay (the chain with more mutated variants); variants that also change the other
antibody chain are dropped and counted. `binding_score` is assumed to be "higher =
stronger binding" (AbBiBench does not document it; replay.py's sanity report checks
the sign against the inverse-folding scorers).

A subsample is kept per assay (--cap, seeded) so scoring stays cheap; the full-size
table is not needed for slate-selection statistics.

Usage:
  python benchmark/abbibench_prep.py --data <abbibench dir> --out <dir> [--cap 3000]
"""
from __future__ import annotations
import argparse, csv, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skempi_prep import chain_seqs  # noqa: E402


def find_ci(folder: str, name: str):
    for f in os.listdir(folder):
        if f.lower() == name.lower():
            return os.path.join(folder, f)
    return None


def diff(var: str, ref: str):
    """List of 'XnY' labels; None when lengths differ."""
    if len(var) != len(ref):
        return None
    return [f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(ref, var)) if a != b]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data, "metadata.json")))
    rng = random.Random(a.seed)
    summary = []
    for assay, m in meta.items():
        csvp = find_ci(os.path.join(a.data, "binding_affinity"), os.path.basename(m["affinity_data"][0]))
        pdbp = find_ci(os.path.join(a.data, "complex_structure"), os.path.basename(m["pdb_path"]))
        if not csvp or not pdbp:
            print(f"{assay}: skipped (csv={bool(csvp)} pdb={bool(pdbp)})")
            continue
        seqs = chain_seqs(pdbp)
        hc, lc = m["heavy_chain"], m["light_chain"]
        hs, ls = seqs.get(hc, ""), seqs.get(lc, "")
        rows = list(csv.DictReader(open(csvp)))
        parsed = []
        for r in rows:
            h = r.get("heavy_chain_seq") or ""
            l = r.get("light_chain_seq") or ""
            try:
                s = float(r["binding_score"])
            except (KeyError, ValueError):
                continue
            dh, dl = diff(h, hs), (diff(l, ls) if l and ls else [])
            if dh is None or dl is None:
                continue
            parsed.append((dh, dl, s))
        n_h = sum(1 for dh, dl, _ in parsed if dh)
        n_l = sum(1 for dh, dl, _ in parsed if dl)
        chain, parent, key = (hc, hs, 0) if n_h >= n_l else (lc, ls, 1)
        keep, dropped_other = [], 0
        for dh, dl, s in parsed:
            own, other = (dh, dl) if key == 0 else (dl, dh)
            if other:
                dropped_other += 1
                continue
            keep.append((own, s))
        wt_scores = [s for own, s in keep if not own]
        keep = [(own, s) for own, s in keep if own]
        # collapse identical mutation sets (average their scores)
        agg = {}
        for own, s in keep:
            agg.setdefault(tuple(own), []).append(s)
        items = [(list(k), sum(v) / len(v)) for k, v in agg.items()]
        if len(items) > a.cap:
            items = rng.sample(items, a.cap)
        d = os.path.join(a.out, assay)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "variants.jsonl"), "w") as f:
            for i, (muts, s) in enumerate(items):
                f.write(json.dumps({"id": f"{assay}_{i}", "muts": muts, "score": s, "n_mut": len(muts)}) + "\n")
        info = {
            "assay": assay, "pdb": pdbp, "chain": chain, "chain_len": len(parent),
            "partner_chains": [c for c in seqs if c != chain],
            "antibody_chains": [hc, lc], "parent_seq": parent,
            "parent_score": (sum(wt_scores) / len(wt_scores)) if wt_scores else None,
            "n_rows": len(rows), "n_kept": len(items), "n_dropped_other_chain": dropped_other,
            "mut_chain_is": "heavy" if key == 0 else "light",
        }
        json.dump(info, open(os.path.join(d, "parent.json"), "w"), indent=1)
        nm = sorted(len(x[0]) for x in items)
        summary.append((assay, len(rows), len(items), info["mut_chain_is"], nm[0], nm[len(nm) // 2], nm[-1],
                        info["parent_score"], dropped_other))
    print(f"{'assay':12s} {'rows':>6s} {'kept':>6s} chain  mut(min/med/max)  parent_score  dropped_other")
    for s in summary:
        ps = "-" if s[7] is None else f"{s[7]:.2f}"
        print(f"{s[0]:12s} {s[1]:6d} {s[2]:6d} {s[3]:5s}  {s[4]}/{s[5]}/{s[6]:<8d}  {ps:>10s}  {s[8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
