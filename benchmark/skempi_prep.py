#!/usr/bin/env python3
"""Prepare the SKEMPI 2.0 benchmark: download, filter, map mutations to the
pipeline's position convention, write one JSONL.

Why this works without renumbering: the structures shipped with SKEMPI are
"cleaned" files in which every chain is numbered 1..N. SKEMPI's
`Mutation(s)_cleaned` column uses that numbering, which is exactly the
convention the BindOpt scorers use (position = 1-based index into the chain
sequence, e.g. "A241V"). The wild-type residue is checked against the PDB
sequence for every mutation; mismatches are dropped and counted.

Output: <out> with one JSON object per (pdb, chain, mutation):
  {pdb, cid (e.g. 1CSE_E_I: the two chain groups), chain, mut ("A241V"), pos, wt, aa, ddg, n_meas, stratum, location, temp}
ddg = RT ln(Kd_mut / Kd_wt) in kcal/mol; positive = weaker binding.
Replicate measurements of the same mutation are averaged.

Strata (from SKEMPI's Hold_out_type):
  antibody   AB/AG (and AB/AG,Pr/PI)
  protease   Pr/PI  protease-inhibitor
  tcr        TCR/pMHC (reported separately; not a project target)
  other      everything else: natural protein-protein complexes

Usage:
  python benchmark/skempi_prep.py --cache /path/to/skempi_cache --download
  python benchmark/skempi_prep.py --cache /path/to/skempi_cache      # already downloaded
Pure stdlib.
"""
from __future__ import annotations
import argparse, collections, csv, json, math, os, re, sys, tarfile, urllib.request

BASE = "https://life.bsc.es/pid/skempi2/database/download/"
R_KCAL = 0.0019872041  # kcal / (mol K)
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
STRATUM = {"AB/AG": "antibody", "AB/AG,Pr/PI": "antibody", "Pr/PI": "protease",
           "TCR/pMHC": "tcr", "": "other"}


def download(cache: str) -> None:
    os.makedirs(cache, exist_ok=True)
    for name in ("skempi_v2.csv", "SKEMPI2_PDBs.tgz"):
        dst = os.path.join(cache, name)
        if not os.path.exists(dst):
            print(f"downloading {name} ...", flush=True)
            urllib.request.urlretrieve(BASE + name, dst)
    pdbs = os.path.join(cache, "pdbs")
    if not os.path.isdir(os.path.join(pdbs, "PDBs")):
        os.makedirs(pdbs, exist_ok=True)
        with tarfile.open(os.path.join(cache, "SKEMPI2_PDBs.tgz")) as t:
            t.extractall(pdbs, filter="data")


def chain_seqs(pdb_path: str) -> dict:
    """{chain: sequence} in file order (CA atoms), same as the scorers' native_seqs."""
    seqs, seen = collections.OrderedDict(), set()
    for line in open(pdb_path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            seqs.setdefault(line[21], []).append(AA3.get(line[17:20], "X"))
    return {c: "".join(v) for c, v in seqs.items()}


def parse_temp(s: str) -> float:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", s or "")
    t = float(m.group(1)) if m else 298.0
    return t if 250 < t < 350 else 298.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="directory holding (or receiving) the SKEMPI download")
    ap.add_argument("--download", action="store_true", help="fetch the CSV and structures if missing")
    ap.add_argument("--out", default=None, help="output JSONL (default: <cache>/mutations.jsonl)")
    a = ap.parse_args()
    if a.download:
        download(a.cache)
    pdb_dir = os.path.join(a.cache, "pdbs", "PDBs")
    csv_path = os.path.join(a.cache, "skempi_v2.csv")
    if not (os.path.isdir(pdb_dir) and os.path.exists(csv_path)):
        sys.exit(f"missing SKEMPI files under {a.cache} (use --download)")
    out_path = a.out or os.path.join(a.cache, "mutations.jsonl")

    seq_cache: dict = {}
    drop = collections.Counter()
    groups: dict = collections.defaultdict(list)
    first_cid: dict = {}
    for r in csv.DictReader(open(csv_path), delimiter=";"):
        muts = r["Mutation(s)_cleaned"].split(",")
        if len(muts) != 1:
            drop["multi_mutant"] += 1
            continue
        try:
            kd_m, kd_w = float(r["Affinity_mut_parsed"]), float(r["Affinity_wt_parsed"])
        except ValueError:
            drop["no_affinity"] += 1
            continue
        if kd_m <= 0 or kd_w <= 0:
            drop["bad_affinity"] += 1
            continue
        m = re.fullmatch(r"([A-Z])([A-Za-z0-9])(-?\d+)([A-Z])", muts[0])
        if not m:
            drop["unparsed_mutation"] += 1
            continue
        wt, chain, pos, aa = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        cid = r["#Pdb"]
        pdb = cid.split("_")[0]
        if first_cid.setdefault(pdb, cid) != cid:
            drop["other_partition_of_same_pdb"] += 1  # 3 PDBs have two chain groupings; keep the first
            continue
        path = os.path.join(pdb_dir, pdb + ".pdb")
        if not os.path.exists(path):
            drop["no_structure"] += 1
            continue
        if pdb not in seq_cache:
            seq_cache[pdb] = chain_seqs(path)
        seq = seq_cache[pdb].get(chain)
        if seq is None or not (1 <= pos <= len(seq)):
            drop["chain_or_pos_missing"] += 1
            continue
        if seq[pos - 1] != wt:
            drop["wt_mismatch"] += 1
            continue
        temp = parse_temp(r["Temperature"])
        ddg = R_KCAL * temp * math.log(kd_m / kd_w)
        loc = r["iMutation_Location(s)"].split(",")[0]
        groups[(pdb, chain, f"{wt}{pos}{aa}")].append(
            dict(pdb=pdb, cid=cid, chain=chain, mut=f"{wt}{pos}{aa}", pos=pos, wt=wt, aa=aa, ddg=ddg,
                 stratum=STRATUM.get(r["Hold_out_type"], "other"), location=loc, temp=temp))

    rows = []
    for g in groups.values():
        row = dict(g[0])
        row["ddg"] = round(sum(x["ddg"] for x in g) / len(g), 4)
        row["n_meas"] = len(g)
        rows.append(row)
    rows.sort(key=lambda x: (x["pdb"], x["chain"], x["pos"], x["aa"]))
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    per = collections.Counter(r["stratum"] for r in rows)
    cx = collections.defaultdict(set)
    for r in rows:
        cx[r["stratum"]].add(r["pdb"])
    print(f"wrote {len(rows)} single mutations -> {out_path}")
    for s in sorted(per):
        print(f"  {s:10s} {per[s]:5d} mutations in {len(cx[s]):3d} complexes")
    print("dropped:", dict(drop))
    return 0


if __name__ == "__main__":
    sys.exit(main())
