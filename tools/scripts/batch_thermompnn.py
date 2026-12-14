#!/usr/bin/env python3
"""Batch ThermoMPNN stability scorer.

Loads the model once, deduplicates single mutations across all variants,
scores every unique single in one forward pass, then sums per variant.
For N variants sharing k unique singles, cost is O(k) not O(N × avg_muts).

Usage:
  python batch_thermompnn.py --pdb input.pdb --chain F --input variants.jsonl --output scores.jsonl

Input JSONL: one line per variant  {"id": "abc", "muts": ["A1V", "K2R", ...]}
Output JSONL: one line per variant {"id": "abc", "ddg_stab": -1.23}
"""
import argparse
import json
import os
import sys
import math

_THERMOMPNN_DIR = os.environ.get(
    "THERMOMPNN_DIR",
    os.path.join(os.path.dirname(__file__), "..", "ThermoMPNN"),
)
sys.path.insert(0, _THERMOMPNN_DIR)
sys.path.insert(0, os.path.join(_THERMOMPNN_DIR, "analysis"))

import torch
from omegaconf import OmegaConf
from datasets import Mutation
from transfer_model import TransferModel
from protein_mpnn_utils import alt_parse_PDB

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--input", required=True, help="JSONL: {id, muts: [...]}")
    parser.add_argument("--output", required=True, help="JSONL: {id, ddg_stab}")
    args = parser.parse_args()

    # Load variants
    variants = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                variants.append(json.loads(line))

    if not variants:
        open(args.output, "w").close()
        return

    # Deduplicate single mutations across all variants
    all_singles = sorted({m for v in variants for m in v.get("muts", []) if len(m) >= 3})
    if not all_singles:
        with open(args.output, "w") as out:
            for v in variants:
                out.write(json.dumps({"id": v["id"], "ddg_stab": float("nan")}) + "\n")
        return

    # Load model and PDB once
    model = load_model(_THERMOMPNN_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    mut_pdb = alt_parse_PDB(args.pdb, args.chain)
    pdb_name = mut_pdb[0]["name"]
    resn_list = mut_pdb[0].get("resn_list", [])  # residue number strings, in order

    # Score every unique single mutation in one forward pass
    mutation_objs = []
    valid_singles = []
    for m in all_singles:
        wt_aa, pos, mut_aa = m[0], int(m[1:-1]), m[-1]
        if wt_aa not in ALPHABET or mut_aa not in ALPHABET:
            continue
        # ThermoMPNN forward() uses pdb_idx as a 0-indexed array position
        try:
            pdb_idx = resn_list.index(str(pos))
        except ValueError:
            continue  # residue number not in PDB
        chain_seq = mut_pdb[0].get("seq", "")
        if pdb_idx >= len(chain_seq) or chain_seq[pdb_idx] != wt_aa:
            continue  # original residue does not match this position: refuse, never mutate the wrong site
        mutation_objs.append(
            Mutation(position=pdb_idx, wildtype=wt_aa, mutation=mut_aa, ddG=None, pdb=pdb_name)
        )
        valid_singles.append(m)

    single_scores: dict[str, float] = {}
    if mutation_objs:
        with torch.no_grad():
            preds, _ = model(mut_pdb, mutation_objs)
        for mut_str, pred in zip(valid_singles, preds):
            if "ddG" in pred:
                single_scores[mut_str] = pred["ddG"].cpu().item()

    # Sum per variant
    with open(args.output, "w") as out:
        for v in variants:
            muts = v.get("muts", [])
            scored = [single_scores[m] for m in muts if m in single_scores]
            # all-or-nothing: a variant with an unscored mutation would otherwise get a partial sum
            if not scored or len(scored) != len(muts):
                ddg = float("nan")
            else:
                ddg = round(sum(scored), 4)
            out.write(json.dumps({"id": v["id"], "ddg_stab": ddg}) + "\n")


if __name__ == "__main__":
    main()
