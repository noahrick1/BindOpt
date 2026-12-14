#!/usr/bin/env python3
"""Score the SKEMPI benchmark mutations with ESM-IF, loading the model once.

Uses the same call as the pipeline (tools/scripts/batch_complex_ll.py):
multichain_util.score_sequence_in_complex on the mutated chain, with every other
chain of the file as fixed structural context (so several partner chains are
handled natively). Position = 1-based index into the chain sequence.

Writes two score files (higher = predicted stronger binding):
  esmif       LL(mutant in complex) - LL(wild type in complex)        [pipeline signal]
  esmif_bind  [LL(mut | complex) - LL(mut | binder alone)]
              - [LL(wt | complex) - LL(wt | binder alone)]
              i.e. only the part of the change that depends on the partner; a
              candidate that separates "binds better" from "folds better".

Usage (GPU strongly recommended):
  python benchmark/score_esmif.py --mutations M.jsonl --pdbs <cache>/pdbs/PDBs \
      --out-prefix <dir>/scores [--limit-complexes N]
"""
from __future__ import annotations
import argparse, collections, json, math, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "scripts"))
import pdbclean  # noqa: E402  (same structure cleaning the pipeline uses)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--pdbs", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--strata", default="antibody,protease,other,tcr")
    ap.add_argument("--limit-complexes", type=int, default=0)
    a = ap.parse_args()

    import torch
    import esm
    from esm.inverse_folding import multichain_util, util as ifutil

    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    print(f"ESM-IF on {dev}", flush=True)

    strata = set(a.strata.split(","))
    rows = [json.loads(l) for l in open(a.mutations) if l.strip()]
    rows = [r for r in rows if r["stratum"] in strata]
    by_pdb = collections.OrderedDict()
    for r in rows:
        by_pdb.setdefault(r["pdb"], []).append(r)
    pdbs = list(by_pdb)
    if a.limit_complexes:
        pdbs = pdbs[: a.limit_complexes]

    def ll(coords, chain, seq):
        with torch.no_grad():
            v, _ = multichain_util.score_sequence_in_complex(model, alphabet, coords, chain, seq)
        return float(v)

    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)) or ".", exist_ok=True)
    f_if = open(a.out_prefix + "_esmif.jsonl", "w")
    f_bd = open(a.out_prefix + "_esmif_bind.jsonl", "w")
    fails = collections.Counter()
    t0 = time.time()
    for i, pdb in enumerate(pdbs):
        try:
            structure = ifutil.load_structure(pdbclean.sanitized(os.path.join(a.pdbs, pdb + ".pdb")))
            coords, seqs = multichain_util.extract_coords_from_complex(structure)
        except Exception as e:
            fails["load"] += len(by_pdb[pdb])
            print(f"  {pdb}: load failed: {e}", flush=True)
            continue
        wt_cache = {}
        for r in by_pdb[pdb]:
            ch = r["chain"]
            if ch not in seqs:
                fails["no_chain"] += 1
                continue
            try:
                if ch not in wt_cache:
                    alone = {ch: coords[ch]}
                    wt_cache[ch] = (ll(coords, ch, seqs[ch]), ll(alone, ch, seqs[ch]), alone)
                wt_c, wt_a, alone = wt_cache[ch]
                s = list(seqs[ch])
                if s[r["pos"] - 1] != r["wt"]:
                    fails["wt_mismatch"] += 1
                    continue
                s[r["pos"] - 1] = r["aa"]
                mseq = "".join(s)
                mc, ma = ll(coords, ch, mseq), ll(alone, ch, mseq)
            except Exception as e:  # e.g. CUDA OOM on a huge complex
                fails["score"] += 1
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                continue
            k = dict(pdb=pdb, chain=ch, mut=r["mut"])
            f_if.write(json.dumps(dict(k, score=mc - wt_c)) + "\n")
            f_bd.write(json.dumps(dict(k, score=(mc - ma) - (wt_c - wt_a))) + "\n")
        f_if.flush(); f_bd.flush()
        print(f"[{i+1}/{len(pdbs)}] {pdb} done ({time.time()-t0:.0f}s) fails={dict(fails)}", flush=True)
    print("finished; failures:", dict(fails))
    return 0


if __name__ == "__main__":
    sys.exit(main())
