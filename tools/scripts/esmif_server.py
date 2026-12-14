#!/usr/bin/env python3
"""Persistent ESM-IF scoring server.

Loads the ESM-IF model once, then reads JSON scoring requests from stdin and
writes scores to stdout. Eliminates the per-call model-loading overhead (~20-30s)
that dominates phase2 per-variant scoring.

Protocol:
  stdin  (one JSON per line):  {"complex": "/path/to.pdb", "chain": "F", "mutations": "A1V,G2L"}
  stdout (one value per line): float log-likelihood, or "ERROR: <message>" on failure

Start via models.py _ensure_esmif_server(); do not invoke directly in production.
"""
import sys, json
import pdbclean

import esm, torch
from esm.inverse_folding import multichain_util, util as ifutil

model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

print("READY", flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        complex_pdb = req["complex"]
        chain = req.get("chain", "H")
        muts = [m.strip() for m in (req.get("mutations") or "").split(",") if m.strip()]

        structure = ifutil.load_structure(pdbclean.sanitized(complex_pdb))
        coords, native_seqs = multichain_util.extract_coords_from_complex(structure)

        seqs = dict(native_seqs)
        if muts and chain in seqs:
            seq = list(seqs[chain])
            for m in muts:
                wt, pos, new_aa = m[0], int(m[1:-1]), m[-1]
                if not (1 <= pos <= len(seq)) or seq[pos - 1] != wt:
                    raise ValueError(f"mutation {m}: residue {pos} of chain {chain} is not {wt}")
                seq[pos - 1] = new_aa
            seqs[chain] = "".join(seq)

        with torch.no_grad():
            ll, _ = multichain_util.score_sequence_in_complex(
                model, alphabet, coords, chain, seqs[chain]
            )
        print(float(ll), flush=True)
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
