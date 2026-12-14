#!/usr/bin/env python3
"""Boltz scFv folding confidence scorer.

Folds the mutant scFv sequence alone (no antigen) and returns pTM as a
folding confidence estimate. Single-chain prediction avoids co-folding
artifacts that arise when the full receptor is included (Boltz folds
unrelated receptor domains onto the antibody-domain III interface).

pTM measures how well the predicted structure agrees with itself globally.
Low pTM (< 0.7) flags variants where mutations likely disrupted the
antibody fold — these are gated out in selection.is_disrupted().

Usage:
  python boltz_iptm.py --scfv_seq QVQL... --out_dir /tmp/boltz_out

Output (one float):
  <ptm>
"""
import argparse
import json
import os
import subprocess


def run_boltz(scfv_seq: str, out_dir: str,
              cache: str | None = None, accelerator: str = "gpu",
              boltz_bin: str = "boltz") -> float:
    """Run single-chain Boltz prediction; return pTM."""
    os.makedirs(out_dir, exist_ok=True)

    input_yaml = os.path.join(out_dir, "input.yaml")
    with open(input_yaml, "w") as f:
        f.write("version: 1\nsequences:\n")
        f.write(f"- protein:\n    id: A\n    sequence: {scfv_seq}\n")

    cache_flag = f"--cache {cache}" if cache else ""
    cmd = (
        f"{boltz_bin} predict {input_yaml} "
        f"--out_dir {out_dir} "
        f"--accelerator {accelerator} "
        f"--model boltz2 "
        f"--recycling_steps 3 "
        f"--diffusion_samples 1 "
        f"--sampling_steps 200 "
        f"{cache_flag}"
    )
    subprocess.run(cmd, shell=True, check=True)

    conf_files = []
    for root, _, files in os.walk(out_dir):
        for fn in files:
            if fn.startswith("confidence_") and fn.endswith(".json"):
                conf_files.append(os.path.join(root, fn))

    if not conf_files:
        raise FileNotFoundError(f"No confidence JSON found in {out_dir}")

    with open(conf_files[0]) as f:
        conf = json.load(f)

    return float(conf.get("ptm", float("nan")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scfv_seq",   required=True)
    parser.add_argument("--out_dir",    required=True)
    parser.add_argument("--cache",      default=None)
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--boltz_bin",  default="boltz")
    args = parser.parse_args()

    ptm = run_boltz(args.scfv_seq, args.out_dir,
                    cache=args.cache, accelerator=args.accelerator,
                    boltz_bin=args.boltz_bin)
    print(ptm)


if __name__ == "__main__":
    main()
