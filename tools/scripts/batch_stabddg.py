#!/usr/bin/env python3
"""Batch StaB-ddG binding-affinity scorer (Deng et al. 2025, https://github.com/LDeng0205/StaB-ddG).

Predicts the change in binding free energy between two binders (antibody side vs antigen side) for
every variant, from the wild-type complex only: no mutant structure is built. The model estimates the
folding energy of the complex and of each binder with a fine-tuned ProteinMPNN and takes
ddG_bind = ddG_fold(complex) - ddG_fold(binder 1) - ddG_fold(binder 2), averaged over Monte-Carlo
samples of the backbone noise and decoding order. Multi-mutant variants are scored natively.

Sign: positive = WEAKER binding (the SKEMPI convention, kcal/mol), like ddg_bind from FoldX.
Mutations are 1-indexed on the gapless sequence of --chain (the numbering of the ESM-IF scan); a
variant whose original residue does not match the structure is written with a null score.

Usage:
  python batch_stabddg.py --pdb complex.pdb --chain H --antibody-chains HL --antigen-chains A \
      --input variants.jsonl --output scores.jsonl [--mc-samples 20]
Input JSONL:  {"id": "abc", "muts": ["A41V", "K57R"]}      Output JSONL: {"id": "abc", "stabddg": 0.42}
"""
import argparse
import json
import math
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_STABDDG_DIR = os.environ.get("STABDDG_DIR") or os.path.join(_HERE, "..", "StaB-ddG")
sys.path.insert(0, os.path.abspath(_STABDDG_DIR))
sys.path.insert(0, _HERE)

from seqmut import mutate_concat  # noqa: E402  (pure stdlib)

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


def _parse(path):
    """Parse one structure file the way StaB-ddG's dataset class does."""
    from stabddg.mpnn_utils import parse_PDB
    d = parse_PDB(path)[0]
    chains = [k.split("_")[-1] for k in d if k.startswith("seq_chain_")]
    d["masked_list"] = list(chains)
    d["visible_list"] = []
    return d, chains


def _indices(seq):
    import numpy as np
    return np.asarray([ALPHABET.index(a if a in ALPHABET else "X") for a in seq], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--chain", required=True, help="the chain the mutations refer to (the antibody chain being optimised)")
    ap.add_argument("--antibody-chains", required=True, help="all chains of the antibody side, e.g. H or HL")
    ap.add_argument("--antigen-chains", required=True, help="all chains of the antigen side, e.g. A")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint", default=os.path.join(_STABDDG_DIR, "model_ckpts", "stabddg.pt"))
    ap.add_argument("--mc-samples", type=int, default=20, help="Monte-Carlo samples averaged per variant")
    ap.add_argument("--batch-size", type=int, default=10000, help="tokens per forward pass")
    ap.add_argument("--noise-level", type=float, default=0.1, help="backbone noise (A), as in the paper")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.chain not in a.antibody_chains:
        sys.exit(f"--chain {a.chain} must be one of --antibody-chains {a.antibody_chains}")
    if set(a.antibody_chains) & set(a.antigen_chains):
        sys.exit("a chain cannot be on both sides")

    import torch
    from stabddg.mpnn_utils import ProteinMPNN
    from stabddg.model import StaBddG
    from stabddg.utils import extract_chains

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = [json.loads(l) for l in open(a.input) if l.strip()]

    with tempfile.TemporaryDirectory(prefix="stabddg_") as tmp:
        both = a.antibody_chains + a.antigen_chains
        cx_path, b1_path, b2_path = (os.path.join(tmp, f"{n}.pdb") for n in ("complex", "binder1", "binder2"))
        scratch = os.path.join(tmp, "scratch.pdb")
        extract_chains(a.pdb, cx_path, both, b1_path, a.antibody_chains)
        extract_chains(a.pdb, scratch, both, b2_path, a.antigen_chains)
        cx, cx_order = _parse(cx_path)
        b1, b1_order = _parse(b1_path)
        b2, b2_order = _parse(b2_path)

    if a.chain not in cx_order:
        sys.exit(f"chain {a.chain} was not parsed from {a.pdb} (chains found: {cx_order})")
    parsed_seq = cx["seq_chain_" + a.chain]
    if any(c not in ALPHABET[:-1] for c in parsed_seq):
        print(f"[stabddg] warning: chain {a.chain} has non-standard/gap characters after parsing; "
              f"mutations are mapped on its gapless sequence", file=sys.stderr)

    # Mutated sequences for the three structures; a variant that does not match the structure is skipped.
    ok, rows = [], {"cx": [], "b1": [], "b2": []}
    for i, v in enumerate(variants):
        seqs = []
        for struct, order in ((cx, cx_order), (b1, b1_order), (b2, b2_order)):
            chain_seqs = {c: struct["seq_chain_" + c] for c in order}
            seqs.append(mutate_concat(chain_seqs, order, a.chain, v["muts"]))
        if any(s is None for s in seqs):
            continue
        ok.append(i)
        for key, s in zip(("cx", "b1", "b2"), seqs):
            rows[key].append(_indices(s))

    preds = {}
    if ok:
        import numpy as np
        mats = {k: torch.from_numpy(np.vstack(r)).to(device) for k, r in rows.items()}
        pmpnn = ProteinMPNN(node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3,
                            num_decoder_layers=3, k_neighbors=48, dropout=0.0, augment_eps=0.0)
        try:
            ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        except Exception:                      # older checkpoint layout; the file comes from the pinned submodule
            ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        pmpnn.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        model = StaBddG(pmpnn=pmpnn, use_antithetic_variates=True, noise_level=a.noise_level, device=device)
        model.to(device)
        model.eval()

        n, L = mats["cx"].shape
        per = max(1, a.batch_size // L)
        samples = []
        with torch.no_grad():
            for _ in range(a.mc_samples):
                out = []
                for s in range(0, n, per):
                    e = min(n, s + per)
                    r = model(cx, b1, b2, mats["cx"][s:e], mats["b1"][s:e], mats["b2"][s:e])
                    out.append(r.reshape(-1).cpu())
                samples.append(torch.cat(out))
        mean = torch.stack(samples).mean(dim=0) * -1      # the repo's convention: positive = weaker binding
        for j, i in enumerate(ok):
            preds[i] = float(mean[j])

    with open(a.output, "w") as f:
        for i, v in enumerate(variants):
            val = preds.get(i)
            f.write(json.dumps({"id": v["id"], "stabddg": None if val is None or math.isnan(val) else round(val, 4)}) + "\n")
    print(f"[stabddg] scored {len(preds)}/{len(variants)} variants", file=sys.stderr)


if __name__ == "__main__":
    main()
