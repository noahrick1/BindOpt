#!/usr/bin/env python3
"""ESM-IF1 complex log-likelihood scorer using multichain API.

Usage:
  python complex_ll_esmif.py --complex complex.pdb --mutations A123V,B456W --chain H
  python complex_ll_esmif.py --complex complex.pdb --mutations ""

Outputs a single float (log-likelihood of target chain in complex context) to stdout.
"""
import argparse, sys
import pdbclean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complex", required=True)
    parser.add_argument("--mutations", default="", nargs="?")
    parser.add_argument("--chain", default="H")
    args = parser.parse_args()

    import esm, torch
    from esm.inverse_folding import multichain_util, util as ifutil

    muts = [m.strip() for m in (args.mutations or "").split(",") if m.strip()]

    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    structure = ifutil.load_structure(pdbclean.sanitized(args.complex))
    coords, native_seqs = multichain_util.extract_coords_from_complex(structure)

    # Apply mutations to the target chain sequence
    seqs = dict(native_seqs)
    if muts and args.chain in seqs:
        seq = list(seqs[args.chain])
        for m in muts:
            wt, pos, new_aa = m[0], int(m[1:-1]), m[-1]
            if not (1 <= pos <= len(seq)) or seq[pos - 1] != wt:
                raise SystemExit(f"mutation {m}: residue {pos} of chain {args.chain} is not {wt}")
            seq[pos - 1] = new_aa
        seqs[args.chain] = "".join(seq)

    ll, _ = multichain_util.score_sequence_in_complex(
        model, alphabet, coords, args.chain, seqs[args.chain]
    )
    print(float(ll))


if __name__ == "__main__":
    main()
