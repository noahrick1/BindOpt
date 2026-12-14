#!/usr/bin/env python3
"""Batch AntiBERTa2 pseudo-log-likelihood scorer.

Reads a JSONL file where each line has {"id": "...", "seq": "..."},
scores all sequences in one model load, writes results to output JSONL:
{"id": "...", "antiberta2_ll": -2.13}

Usage:
  python batch_antibody_ll.py --input seqs.jsonl --output scores.jsonl
"""
import argparse, json, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM


def score_sequence(model, tokenizer, device, seq: str) -> float:
    spaced = " ".join(list(seq))
    inputs = tokenizer(spaced, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    lls = []
    with torch.no_grad():
        for i in range(1, input_ids.shape[1] - 1):
            masked = input_ids.clone()
            masked[0, i] = tokenizer.mask_token_id
            out = model(**{k: v for k, v in inputs.items() if k != "input_ids"},
                        input_ids=masked)
            lp = torch.log_softmax(out.logits[0, i], dim=-1)
            lls.append(lp[input_ids[0, i]].item())
    return float(np.mean(lls)) if lls else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    records = [json.loads(l) for l in open(args.input)]
    print(f"Loading AntiBERTa2 (scoring {len(records)} sequences)...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("alchemab/antiberta2")
    model = AutoModelForMaskedLM.from_pretrained("alchemab/antiberta2")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model on {device}", flush=True)

    with open(args.output, "w") as out_f:
        for i, rec in enumerate(records):
            ll = score_sequence(model, tokenizer, device, rec["seq"])
            out_f.write(json.dumps({"id": rec["id"], "antiberta2_ll": round(ll, 4)}) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  scored {i+1}/{len(records)}", flush=True)

    print(f"Done. Scores written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
