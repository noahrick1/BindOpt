#!/usr/bin/env python3
"""Prepare Boltz-2 co-folding inputs for the benchmark (run on a node WITH internet).

For each selected complex: take the sequence of every chain from the experimental
structure, build one MSA per unique sequence with the MSA server (called from inside
the Boltz container, so the same code Boltz itself uses), and write a Boltz YAML that
points at the saved MSA files. The GPU job then runs offline (no MSA server needed).

Simplification, stated plainly: MSAs are UNPAIRED per chain (no cross-chain pairing).

Selection: per stratum, the complexes with the most measured SKEMPI mutations whose
total length is <= --max-res. Extra complexes (for example the example EGFR
scFv) are added with --extra NAME=pdb:BINDER_CHAINS:PARTNER_CHAINS.

Usage:
  python benchmark/boltz_prep.py --mutations M.jsonl --pdbs <dir> --out-dir <dir> \
      --config boltz_tool.yaml --n antibody=8,protease=6,other=8 \
      [--extra cradle=examples/egfr_scfv/complex_relaxed.pdb:F:A]
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from skempi_prep import chain_seqs  # noqa: E402
import containers  # noqa: E402
import yaml  # noqa: E402


def pick(rows, spec: dict, max_res: int, pdb_dir: str):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cid"]].append(r)
    cand = collections.defaultdict(list)
    for cid, rs in by.items():
        st = rs[0]["stratum"]
        if st not in spec:
            continue
        parts = cid.split("_")
        seqs = chain_seqs(os.path.join(pdb_dir, parts[0] + ".pdb"))
        g1, g2 = parts[1], parts[2]
        if not all(c in seqs for c in g1 + g2):
            continue
        n_res = sum(len(seqs[c]) for c in g1 + g2)
        if n_res <= max_res:
            cand[st].append((len(rs), cid, n_res))
    out = []
    for st, k in spec.items():
        for n, cid, n_res in sorted(cand[st], reverse=True)[:k]:
            out.append(dict(name=cid, stratum=st, n_mut=n, n_res=n_res, pdb=cid.split("_")[0],
                            groups=cid.split("_")[1:3],
                            native=os.path.join(pdb_dir, cid.split("_")[0] + ".pdb")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--pdbs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", default="antibody=8,protease=6,other=8")
    ap.add_argument("--max-res", type=int, default=450)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--config", required=True, help="YAML with a `tools.boltz2` block (image, gpu)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    cfg.setdefault("paths", {})["work_dir"] = a.out_dir
    rows = [json.loads(l) for l in open(a.mutations) if l.strip()]
    spec = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.n.split(",") if kv}
    items = pick(rows, spec, a.max_res, a.pdbs)
    for e in a.extra:
        name, rest = e.split("=", 1)
        path, g1, g2 = rest.rsplit(":", 2)
        items.append(dict(name=name, stratum="project", n_mut=0, n_res=0, pdb=name,
                          groups=[g1, g2], native=os.path.abspath(path)))

    os.makedirs(a.out_dir, exist_ok=True)
    msa_dir = os.path.join(a.out_dir, "msa")
    yaml_dir = os.path.join(a.out_dir, "yaml")
    os.makedirs(msa_dir, exist_ok=True)
    os.makedirs(yaml_dir, exist_ok=True)

    # unique sequences -> MSA files
    seqs_by_item, uniq = {}, {}
    for it in items:
        seqs = chain_seqs(it["native"])
        chains = list(it["groups"][0]) + list(it["groups"][1])
        seqs_by_item[it["name"]] = {c: seqs[c] for c in chains}
        it["n_res"] = sum(len(seqs[c]) for c in chains)
        for c in chains:
            uniq[hashlib.md5(seqs[c].encode()).hexdigest()[:12]] = seqs[c]
    todo = {k: v for k, v in uniq.items() if not os.path.exists(os.path.join(msa_dir, k + ".a3m"))}
    print(f"{len(items)} complexes, {len(uniq)} unique sequences, {len(todo)} MSAs to build", flush=True)
    if todo:
        job = os.path.join(a.out_dir, "msa_job.json")
        json.dump(todo, open(job, "w"))
        r = containers.run_tool(
            cfg, "boltz2",
            ["python3", os.path.join(HERE, "boltz_msa.py"), "--seqs", job, "--out-dir", msa_dir],
            extra_binds=[a.out_dir, a.pdbs])
        print(r.stdout[-1500:])
        if r.returncode != 0:
            print(r.stderr[-1500:])
            return 1

    manifest = []
    for it in items:
        msa_ok = True
        entries = []
        for c, s in seqs_by_item[it["name"]].items():
            k = hashlib.md5(s.encode()).hexdigest()[:12]
            mp = os.path.join(msa_dir, k + ".a3m")
            msa_ok &= os.path.exists(mp) and os.path.getsize(mp) > 0
            entries.append({"protein": {"id": c, "sequence": s, "msa": os.path.abspath(mp)}})
        if not msa_ok:
            print(f"  {it['name']}: MSA missing, skipped", flush=True)
            continue
        ypath = os.path.join(yaml_dir, it["name"] + ".yaml")
        yaml.safe_dump({"version": 1, "sequences": entries}, open(ypath, "w"), sort_keys=False)
        it["yaml"] = ypath
        manifest.append(it)
    json.dump(manifest, open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1)
    print(f"wrote {len(manifest)} inputs -> {yaml_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
