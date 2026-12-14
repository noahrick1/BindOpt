#!/usr/bin/env python3
"""Batch ESM-2 pseudo-log-likelihood scorer.

Loads the ESM-2 model once and scores all input sequences (per-position masked
PLL), amortising the model-loading cost across the whole propose batch.

Uses esm2_t30_150M_UR50D (150 M params) — the 650 M model is not cached on
cluster nodes.

Input:  JSONL  {id, seq}
Output: JSONL  {id, esm2_pll}   (mean per-position log-likelihood; higher = better)
"""
import argparse
import json
import numpy as np
import torch


MAX_LEN = 1022  # ESM-2 position-embedding limit (without BOS/EOS)


def score_batch(id_seq_pairs: list) -> list:
    """Score all sequences with one ESM-2 model load."""
    import esm

    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    batch_converter = alphabet.get_batch_converter()

    results = []
    for sid, seq in id_seq_pairs:
        if len(seq) > MAX_LEN:
            results.append(float("nan"))   # beyond ESM-2's window: absent, never a fake value
            continue
        _, _, tokens = batch_converter([(sid, seq)])  # noqa: E501 — one seq at a time keeps GPU memory bounded
        tokens = tokens.to(device)
        log_probs = []
        with torch.no_grad():
            for i in range(1, tokens.shape[1] - 1):  # skip BOS / EOS
                masked = tokens.clone()
                masked[0, i] = alphabet.mask_idx
                out = model(masked, repr_layers=[], return_contacts=False)
                lp = torch.log_softmax(out["logits"][0, i], dim=-1)
                log_probs.append(lp[tokens[0, i]].item())
        results.append(float(np.mean(log_probs)) if log_probs else float("nan"))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="JSONL file with {id, seq} records")
    parser.add_argument("--output", required=True, help="JSONL file for {id, esm2_pll}")
    args = parser.parse_args()

    rows = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        open(args.output, "w").close()
        return

    scores = score_batch([(r["id"], r["seq"]) for r in rows])
    with open(args.output, "w") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "esm2_pll": s}) + "\n")


if __name__ == "__main__":
    main()