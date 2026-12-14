#!/usr/bin/env python3
"""ThermoMPNN stability ΔΔG scorer.

Scores the stability effect of a set of point mutations on a protein structure
using ThermoMPNN. For multi-mutation variants, sums per-single-mutation ΔΔGs
(additive assumption — standard for ThermoMPNN).

Usage:
  python thermompnn_stability.py --pdb input.pdb --chain D --mutations A5V,K7R,N9D

Output: single float (summed ΔΔG in kcal/mol) to stdout. Negative = stabilizing.
"""
import argparse
import os
import sys
import torch

# ThermoMPNN repo must be on the path — resolved from $THERMOMPNN_DIR (default: tools/ThermoMPNN submodule)
_THERMOMPNN_DIR = os.environ.get(
    "THERMOMPNN_DIR",
    os.path.join(os.path.dirname(__file__), "..", "ThermoMPNN"),
)
sys.path.insert(0, _THERMOMPNN_DIR)
sys.path.insert(0, os.path.join(_THERMOMPNN_DIR, "analysis"))

from omegaconf import OmegaConf
from datasets import Mutation
from transfer_model import TransferModel
from protein_mpnn_utils import alt_parse_PDB


def load_model(thermompnn_dir: str):
    cfg = OmegaConf.load(os.path.join(thermompnn_dir, "local.yaml"))
    # The shipped local.yaml carries the upstream authors' cluster paths; point it at THIS checkout
    # (ThermoMPNN loads its ProteinMPNN backbone weights from <thermompnn_dir>/vanilla_model_weights).
    cfg.platform.thermompnn_dir = str(thermompnn_dir)
    cfg.platform.accel = "gpu" if torch.cuda.is_available() else "cpu"
    model_config = OmegaConf.create({
        "training": {"num_workers": 1, "learn_rate": 0.001, "epochs": 1, "lr_schedule": False},
        "model": {
            "hidden_dims": [64, 32],
            "subtract_mut": True,
            "num_final_layers": 2,
            "freeze_weights": True,
            "load_pretrained": True,
            "lightattn": True,
            "lr_schedule": False,
        },
    })
    merged = OmegaConf.merge(cfg, model_config)
    model = TransferModel(merged)
    model_path = os.path.join(thermompnn_dir, "models", "thermoMPNN_default.pt")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = {k[len("model."):]: v for k, v in ckpt["state_dict"].items()
                  if k.startswith("model.")}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def score_mutations(pdb: str, chain: str, mutations: list[str]) -> float:
    """Return summed ΔΔG_stability for all mutations (additive, negative = stabilizing)."""
    model = load_model(_THERMOMPNN_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    mut_pdb = alt_parse_PDB(pdb, chain)
    resn_list = mut_pdb[0].get("resn_list", [])  # residue number strings, in order

    ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
    mutation_objs = []
    for m in mutations:
        if len(m) < 3:
            continue
        wt_aa, pos, mut_aa = m[0], int(m[1:-1]), m[-1]
        if wt_aa not in ALPHABET or mut_aa not in ALPHABET:
            continue
        # ThermoMPNN forward() uses pdb_idx as a 0-indexed array position
        try:
            pdb_idx = resn_list.index(str(pos))
        except ValueError:
            continue  # residue number not in PDB
        mutation_objs.append(
            Mutation(position=pdb_idx, wildtype=wt_aa, mutation=mut_aa,
                     ddG=None, pdb=mut_pdb[0]["name"])
        )

    if not mutation_objs:
        return float("nan")

    with torch.no_grad():
        preds, _ = model(mut_pdb, mutation_objs)

    total = sum(p["ddG"].cpu().item() for p in preds if "ddG" in p)
    return round(total, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--mutations", required=True, help="comma-separated, e.g. A5V,K7R")
    args = parser.parse_args()

    muts = [m.strip() for m in args.mutations.split(",") if m.strip()]
    print(score_mutations(args.pdb, args.chain, muts))


if __name__ == "__main__":
    main()
