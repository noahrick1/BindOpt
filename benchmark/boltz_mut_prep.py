#!/usr/bin/env python3
"""Prepare Boltz-2 inputs for MUTANTS of complexes whose wild-type pose Boltz got right.

Question this answers: do Boltz confidence scores (ipTM, ipSAE) drop for mutations that
really weaken binding, compared with neutral or improving ones? If yes, they can gate a
shortlist; if no, they cannot.

Per selected complex: the wild type (same settings as the mutants) plus up to --n-bad
mutants with the largest measured ddG (>= --bad-ddg, binding clearly weaker) and --n-ok
mutants with the smallest ddG (<= --ok-ddg, neutral or better). Mutants reuse the
wild-type MSA with the query line replaced by the mutant sequence (stated simplification).

  python benchmark/boltz_mut_prep.py --pose-csv boltz_pose.csv --manifest manifest.json \
      --mutations M.jsonl --boltz-dir <dir> --out-dir <dir>/mut
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
import yaml


def read_a3m(path: str):
    lines = open(path).read().split("\n")
    return lines[0], lines[1], lines[2:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-csv", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--boltz-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-fnat", type=float, default=0.4)
    ap.add_argument("--min-ipsae", type=float, default=0.6)
    ap.add_argument("--n-bad", type=int, default=6)
    ap.add_argument("--n-ok", type=int, default=6)
    ap.add_argument("--bad-ddg", type=float, default=1.5)
    ap.add_argument("--ok-ddg", type=float, default=0.3)
    ap.add_argument("--max-res", type=int, default=450)
    a = ap.parse_args()

    import csv
    good = {r["name"] for r in csv.DictReader(open(a.pose_csv))
            if r["fnat"] not in ("", "nan") and float(r["fnat"]) >= a.min_fnat
            and r["ipsae"] not in ("", "None") and float(r["ipsae"]) >= a.min_ipsae}
    base = {it["name"]: it for it in json.load(open(a.manifest))}
    muts = [json.loads(l) for l in open(a.mutations) if l.strip()]
    os.makedirs(os.path.join(a.out_dir, "yaml"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "msa"), exist_ok=True)
    out = []
    for name in sorted(good):
        it = base[name]
        if name == "cradle" or it["n_res"] > a.max_res:
            continue
        ym = yaml.safe_load(open(it["yaml"]))
        chains = {e["protein"]["id"]: e["protein"] for e in ym["sequences"]}
        rows = [m for m in muts if m["cid"] == name and m["chain"] in chains
                and chains[m["chain"]]["sequence"][m["pos"] - 1] == m["wt"]]
        bad = sorted([m for m in rows if m["ddg"] >= a.bad_ddg], key=lambda m: -m["ddg"])[: a.n_bad]
        ok = sorted([m for m in rows if m["ddg"] <= a.ok_ddg], key=lambda m: m["ddg"])[: a.n_ok]
        variants = [("WT", None)] + [(m["mut"], m) for m in bad + ok]
        for label, m in variants:
            seqs = {c: dict(p) for c, p in chains.items()}
            if m:
                s = list(seqs[m["chain"]]["sequence"])
                s[m["pos"] - 1] = m["aa"]
                seqs[m["chain"]]["sequence"] = "".join(s)
                hdr, _, rest = read_a3m(seqs[m["chain"]]["msa"])
                mpath = os.path.join(a.out_dir, "msa", hashlib.md5((name + label).encode()).hexdigest()[:12] + ".a3m")
                open(mpath, "w").write("\n".join([hdr, seqs[m["chain"]]["sequence"]] + rest))
                seqs[m["chain"]]["msa"] = mpath
            vname = f"{name}__{label}"
            ypath = os.path.join(a.out_dir, "yaml", vname + ".yaml")
            yaml.safe_dump({"version": 1, "sequences": [{"protein": p} for p in seqs.values()]},
                           open(ypath, "w"), sort_keys=False)
            out.append(dict(name=vname, cid=name, mut=label, ddg=(m["ddg"] if m else 0.0),
                            kind=("wt" if m is None else ("bad" if m["ddg"] >= a.bad_ddg else "ok")),
                            stratum=it["stratum"], n_res=it["n_res"], yaml=ypath,
                            groups=it["groups"], native=it["native"]))
    json.dump(out, open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1)
    kinds = {k: sum(1 for o in out if o["kind"] == k) for k in ("wt", "bad", "ok")}
    print(f"{len({o['cid'] for o in out})} complexes, {len(out)} co-folds: {kinds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
