#!/usr/bin/env python3
"""Score Boltz-2 co-folds against the experimental complexes.

For every predicted complex (top-ranked sample, model_0) it reports
  fnat       fraction of the experimental interface contacts the prediction reproduces
             (contact = any heavy-atom pair < 5 A between the two sides)
  fnonnat    fraction of predicted contacts that are NOT in the experiment
  iptm, ptm  Boltz confidence scores
  ipsae      ipSAE (Dunbrack lab script; PAE cutoff 10, distance cutoff 10), best chain pair
Residues are matched by position within each chain (the input sequence was taken from the
experimental file in file order, so the order is identical).

  python benchmark/boltz_eval.py --manifest <dir>/manifest.json --out-dir <dir>/out \
      --ipsae <path to ipsae.py> [--csv results.csv]
"""
from __future__ import annotations
import argparse, collections, glob, json, math, os, statistics, subprocess, sys
import numpy as np

CUT = 5.0


def load(pdb_path: str, chains) -> dict:
    """{chain: [ (N_atoms x 3 array of heavy atoms) per residue in file order ]}"""
    res = collections.OrderedDict((c, collections.OrderedDict()) for c in chains)
    for line in open(pdb_path):
        if not line.startswith(("ATOM", "HETATM")) or line[21] not in res:
            continue
        if line[12:16].strip().startswith("H") or line[76:78].strip() == "H":
            continue
        if line[16] not in (" ", "A"):
            continue
        key = (line[22:26], line[26])
        res[line[21]].setdefault(key, []).append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return {c: [np.array(v) for v in d.values()] for c, d in res.items()}


def contacts(struct: dict, g1: str, g2: str) -> set:
    out = set()
    for c1 in g1:
        for c2 in g2:
            for i, a in enumerate(struct.get(c1, [])):
                for j, b in enumerate(struct.get(c2, [])):
                    if np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)) < CUT:
                        out.add((c1, i, c2, j))
    return out


def run_ipsae(script: str, pae: str, pdb: str, g1: str, g2: str) -> float | None:
    """Best ipSAE over chain pairs ACROSS the binder/partner boundary only (a heavy-light
    pair inside an antibody is always confident and must not count)."""
    try:
        subprocess.run([sys.executable, script, pae, pdb, "10", "10"], capture_output=True, text=True,
                       timeout=300, check=True)
    except Exception:
        return None
    # the script writes <pdb stem>_10_10.txt next to the structure
    txt = os.path.splitext(pdb)[0] + "_10_10.txt"
    best = None
    if os.path.exists(txt):
        rows = [l.split() for l in open(txt) if l.strip() and not l.startswith(("#", "Chn1"))]
        for r in rows:
            if len(r) > 5 and r[4] == "max" and ((r[0] in g1 and r[1] in g2) or (r[0] in g2 and r[1] in g1)):
                try:
                    v = float(r[5])
                    best = v if best is None else max(best, v)
                except ValueError:
                    pass
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ipsae", default=None, help="path to ipsae.py (optional)")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    rows = []
    for it in json.load(open(a.manifest)):
        n = it["name"]
        base = os.path.join(a.out_dir, f"boltz_results_{n}", "predictions", n)
        pdb = os.path.join(base, f"{n}_model_0.pdb")
        if not os.path.exists(pdb):
            continue
        g1, g2 = it["groups"]
        nat = load(it["native"], g1 + g2)
        prd = load(pdb, g1 + g2)
        cn, cp = contacts(nat, g1, g2), contacts(prd, g1, g2)
        conf = {}
        cj = glob.glob(os.path.join(base, f"confidence_{n}_model_0.json"))
        if cj:
            conf = json.load(open(cj[0]))
        ip = None
        pae = os.path.join(base, f"pae_{n}_model_0.npz")
        if a.ipsae and os.path.exists(pae):
            ip = run_ipsae(a.ipsae, pae, pdb, g1, g2)
        rows.append(dict(name=n, stratum=it["stratum"], n_res=it["n_res"], n_native=len(cn),
                         fnat=(len(cn & cp) / len(cn)) if cn else float("nan"),
                         fnonnat=(len(cp - cn) / len(cp)) if cp else float("nan"),
                         iptm=conf.get("iptm"), ptm=conf.get("ptm"), ipsae=ip))
    hdr = ["name", "stratum", "n_res", "n_native", "fnat", "fnonnat", "iptm", "ptm", "ipsae"]
    print(" ".join(f"{h:>9s}" for h in hdr))
    for r in rows:
        print(" ".join(f"{(round(r[h], 3) if isinstance(r[h], float) else r[h])!s:>9s}" for h in hdr))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr)
            w.writeheader()
            w.writerows(rows)
    print()
    for st in sorted({r["stratum"] for r in rows}):
        v = [r["fnat"] for r in rows if r["stratum"] == st and not math.isnan(r["fnat"])]
        if v:
            print(f"{st:10s} n={len(v):2d}  median fnat={statistics.median(v):.2f}  "
                  f"fnat>=0.5: {sum(x >= 0.5 for x in v)}/{len(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
