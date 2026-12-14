#!/usr/bin/env python3
"""Trivial baselines every real scorer must beat (written as score files for evaluate.py).

  blosum62  BLOSUM62 substitution score (higher = more conservative = better)
  dvolume   side-chain volume change (a loss of volume is penalised)
SKEMPI is >50 % alanine-scan mutations; without these baselines a scorer that merely
knows "large -> small is bad" looks like it understands the interface.

  python benchmark/baselines.py --mutations M.jsonl --out-prefix <dir>/scores
"""
import argparse, json
VOL = {'G': 60.1, 'A': 88.6, 'S': 89.0, 'C': 108.5, 'D': 111.1, 'P': 112.7, 'N': 114.1, 'T': 116.1,
       'E': 138.4, 'V': 140.0, 'Q': 143.8, 'H': 153.2, 'M': 162.9, 'I': 166.7, 'L': 166.7, 'K': 168.6,
       'R': 173.4, 'F': 189.9, 'Y': 193.6, 'W': 227.8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    from Bio.Align import substitution_matrices
    M = substitution_matrices.load("BLOSUM62")
    fb, fv = open(a.out_prefix + "_blosum62.jsonl", "w"), open(a.out_prefix + "_dvolume.jsonl", "w")
    for l in open(a.mutations):
        if not l.strip():
            continue
        r = json.loads(l)
        k = dict(pdb=r["pdb"], chain=r["chain"], mut=r["mut"])
        fb.write(json.dumps(dict(k, score=float(M[r["wt"]][r["aa"]]))) + "\n")
        fv.write(json.dumps(dict(k, score=VOL[r["aa"]] - VOL[r["wt"]])) + "\n")


if __name__ == "__main__":
    main()
