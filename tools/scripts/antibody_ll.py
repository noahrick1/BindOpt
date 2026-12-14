#!/usr/bin/env python3
"""AntiBERTa2 antibody pseudo-log-likelihood scorer.

Usage:
  python antibody_ll.py --seq EVQLVESGGGLVQPGG...
  python antibody_ll.py --seq EVQLVESGG... --model antiberta2

Outputs a single float (pseudo-log-likelihood) to stdout.
Higher = more native-like antibody sequence.
"""
import argparse
import torch
import numpy as np


def score_antiberta2(seq: str) -> float:
    """Compute masked-token pseudo-log-likelihood with AntiBERTa2."""
    from transformers import AutoTokenizer, AutoModelForMaskedLM

    model_name = "alchemab/antiberta2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    # Tokenize (AntiBERTa2 uses space-separated AA tokens)
    spaced = " ".join(list(seq))
    inputs = tokenizer(spaced, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    log_likelihoods = []
    with torch.no_grad():
        for i in range(1, input_ids.shape[1] - 1):  # skip [CLS] and [SEP]
            masked = input_ids.clone()
            masked[0, i] = tokenizer.mask_token_id
            outputs = model(**{k: v for k, v in inputs.items() if k != "input_ids"},
                            input_ids=masked)
            log_probs = torch.log_softmax(outputs.logits[0, i], dim=-1)
            ll = log_probs[input_ids[0, i]].item()
            log_likelihoods.append(ll)

    return float(np.mean(log_likelihoods)) if log_likelihoods else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", required=True)
    parser.add_argument("--model", default="antiberta2")
    args = parser.parse_args()

    ll = score_antiberta2(args.seq)
    print(ll)


if __name__ == "__main__":
    main()
