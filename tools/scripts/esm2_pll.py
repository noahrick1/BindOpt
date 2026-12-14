#!/usr/bin/env python3
"""ESM-2 pseudo-log-likelihood scorer.

Computes the masked-token pseudo-log-likelihood (PLL) for a protein sequence
using ESM-2. Used as a second expression/plausibility signal alongside
AntiBERTa2, and as an external-screening proxy (esm2_pll).

Usage:
  python esm2_pll.py --seq EVQLVESGGGLVQPGG...

Output: single float (mean per-position log-likelihood) to stdout.
Higher = more likely under the ESM-2 language model.
"""
import argparse
import torch
import numpy as np


def score_esm2(seq: str) -> float:
    import esm

    # 650M not cached on cluster nodes; 150M is available and sufficient for PLL ranking
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    data = [("protein", seq)]
    _, _, batch_tokens = batch_converter(data)
    batch_tokens = batch_tokens.to(device)

    log_probs = []
    with torch.no_grad():
        for i in range(1, batch_tokens.shape[1] - 1):  # skip BOS/EOS
            masked = batch_tokens.clone()
            masked[0, i] = alphabet.mask_idx
            results = model(masked, repr_layers=[], return_contacts=False)
            lp = torch.log_softmax(results["logits"][0, i], dim=-1)
            log_probs.append(lp[batch_tokens[0, i]].item())

    return float(np.mean(log_probs)) if log_probs else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", required=True)
    args = parser.parse_args()
    print(score_esm2(args.seq))


if __name__ == "__main__":
    main()
