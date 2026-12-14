#!/usr/bin/env python3
"""Structure helpers — Fv extraction + spatial coupling graph (pure stdlib).

Two jobs, both pure structure analysis (no model, air-gapped-trivial):
  1. extract_fv()    -- write a trimmed PDB (variable domains + epitope) so the
                        inverse-folding ranker scores the Fv, NOT the constant
                        domains. Residue ranges are CONFIG-driven
                        (use ANARCI/Kabat on the cluster to set them) -- this module
                        does the cutting, you supply the boundaries.
  2. coupling_graph() -- Cbeta-Cbeta contacts within a cutoff (CA for Gly). This is
                        the second purpose of this module: it collapses
                        ~1e7 naive position pairs to ~1e2-1e3 spatially-coupled ones,
                        making the epistasis scan tractable and principled.

Runs on the real 1YY9 on the cluster (a Linux box -- no filename case collision).
Unit-tested here against a synthetic mini-PDB (see pipeline/selftest.py).
"""
from __future__ import annotations
import math
from collections import defaultdict

Atom = tuple  # (chain, resseq:int, icode:str, resname:str, atom:str, x, y, z)


def parse_atoms(pdb_path: str) -> list:
    """Parse ATOM records. Returns (chain, resseq, icode, resname, atom, x, y, z)."""
    out = []
    for line in open(pdb_path):
        if not line.startswith("ATOM"):
            continue
        out.append((
            line[21], int(line[22:26]), line[26].strip(), line[17:20].strip(),
            line[12:16].strip(), float(line[30:38]), float(line[38:46]), float(line[46:54]),
        ))
    return out


def chain_residues(pdb_path: str) -> dict:
    """{chain: sorted [(resseq, icode, resname)]} -- to help pick Fv residue ranges."""
    seen, res = set(), defaultdict(list)
    for ch, rs, ic, rn, *_ in parse_atoms(pdb_path):
        key = (ch, rs, ic)
        if key not in seen:
            seen.add(key)
            res[ch].append((rs, ic, rn))
    return {c: sorted(v) for c, v in res.items()}


def _cbeta(atoms_by_res: dict) -> dict:
    """One representative coord per residue: CB, or CA for glycine / when CB absent."""
    rep = {}
    for key, atoms in atoms_by_res.items():
        coords = {a[4]: (a[5], a[6], a[7]) for a in atoms}
        rep[key] = coords.get("CB") or coords.get("CA")
    return {k: v for k, v in rep.items() if v}


def coupling_graph(pdb_path: str, chains=None, cutoff: float = 9.0) -> list:
    """Residue pairs whose Cbeta (CA for Gly) are within `cutoff` Angstrom.
    Returns sorted [((chain,resseq,icode), (chain,resseq,icode), dist)]. Includes
    intra- and inter-chain contacts (the latter are the Ab-Ag interface co-contacts)."""
    by_res = defaultdict(list)
    for a in parse_atoms(pdb_path):
        ch, rs, ic = a[0], a[1], a[2]
        if chains and ch not in chains:
            continue
        by_res[(ch, rs, ic)].append(a)
    rep = _cbeta(by_res)
    keys = list(rep)
    pairs = []
    c2 = cutoff * cutoff
    for i in range(len(keys)):
        xi, yi, zi = rep[keys[i]]
        for j in range(i + 1, len(keys)):
            if keys[i][0] == keys[j][0] and abs(keys[i][1] - keys[j][1]) <= 1:
                continue  # skip sequence neighbours (trivially coupled)
            xj, yj, zj = rep[keys[j]]
            d2 = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2
            if d2 <= c2:
                pairs.append((keys[i], keys[j], round(math.sqrt(d2), 2)))
    return sorted(pairs, key=lambda p: p[2])


def extract_fv(pdb_path: str, keep: dict, out_path: str) -> int:
    """Write a trimmed PDB keeping only the given residue ranges.
    `keep` = {chain: (lo, hi)} inclusive resseq ranges, e.g.
        {"D": (1, 120), "C": (1, 107), "A": (310, 480)}  # VH, VL, EGFR domain III
    Returns the number of ATOM lines written. (Set ranges from ANARCI/Kabat.)"""
    n = 0
    with open(out_path, "w") as out:
        for line in open(pdb_path):
            if line.startswith("ATOM"):
                ch, rs = line[21], int(line[22:26])
                rng = keep.get(ch)
                if not rng or not (rng[0] <= rs <= rng[1]):
                    continue
                n += 1
            elif not (line.startswith("HETATM") or line.startswith("ANISOU")):
                pass  # keep headers/TER/END as-is
            out.write(line)
    return n
