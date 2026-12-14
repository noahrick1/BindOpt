#!/usr/bin/env python3
"""AntiBERTa2 mean-pooled embedding for a sequence.

Usage:
  python embed_seq.py --seq EVQLVESGGGLVQPGG...

Outputs space-separated floats (embedding vector) to stdout.
"""
import argparse
import torch
import numpy as np


def embed_antiberta2(seq: str) -> list:
    from transformers import AutoTokenizer, AutoModel

    model_name = "alchemab/antiberta2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    spaced = " ".join(list(seq))
    inputs = tokenizer(spaced, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # mean-pool over sequence positions (excluding [CLS] and [SEP])
        hidden = outputs.last_hidden_state[0, 1:-1]  # (L, D)
        embedding = hidden.mean(dim=0).cpu().numpy()

    return embedding.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", required=True)
    args = parser.parse_args()

    vec = embed_antiberta2(args.seq)
    print(" ".join(str(x) for x in vec))


if __name__ == "__main__":
    main()
