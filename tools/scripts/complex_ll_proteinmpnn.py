#!/usr/bin/env python3
"""ProteinMPNN complex log-likelihood scorer.

Usage:
  python complex_ll_proteinmpnn.py --complex complex.pdb --mutations A123V,B456W
  python complex_ll_proteinmpnn.py --complex complex.pdb --mutations ""

Outputs a single float (mean log-likelihood per residue) to stdout.
"""
import argparse, sys, os, json, tempfile, subprocess, shutil
import numpy as np


def apply_mutations_to_sequence(fasta_seq: str, mutations: list[str]) -> str:
    """Apply mutations (1-indexed) to the sequence string."""
    seq = list(fasta_seq)
    for m in mutations:
        if len(m) < 3:
            continue
        wt, pos, new_aa = m[0], int(m[1:-1]), m[-1]
        i = pos - 1
        if 0 <= i < len(seq):
            seq[i] = new_aa
    return "".join(seq)


def score_with_proteinmpnn(pdb_path: str, mutations: list[str]) -> float:
    """Score a complex using ProteinMPNN helper scripts."""
    mpnn_dir = os.environ.get("BL_PROTEINMPNN_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "ProteinMPNN")
    python_bin = sys.executable
    tmpdir = tempfile.mkdtemp()

    try:
        # Step 1: Parse chains
        parsed_path = os.path.join(tmpdir, "parsed.jsonl")
        subprocess.run(
            [python_bin, f"{mpnn_dir}/helper_scripts/parse_multiple_chains.py",
             f"--input_path={os.path.dirname(pdb_path)}",
             f"--output_path={parsed_path}"],
            check=True, capture_output=True
        )

        # Step 2: Run ProteinMPNN in scoring mode (score_only)
        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir)
        subprocess.run(
            [python_bin, f"{mpnn_dir}/protein_mpnn_run.py",
             "--jsonl_path", parsed_path,
             "--out_folder", out_dir,
             "--score_only", "1",
             "--batch_size", "1"],
            check=True, capture_output=True
        )

        # Step 3: Parse score output (score_only mode writes to score_only/)
        score_files = [f for f in os.listdir(f"{out_dir}/score_only") if f.endswith(".npz")]
        if not score_files:
            return float("nan")

        data = np.load(f"{out_dir}/score_only/{score_files[0]}")
        # ProteinMPNN score = NLL per residue (lower = better).
        # Negate to match ESM-IF convention (log-likelihood, higher = better).
        score = -float(np.mean(data["score"]))
        return score

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complex", required=True)
    parser.add_argument("--mutations", default="", nargs="?")
    parser.add_argument("--chain", default="H")
    args = parser.parse_args()

    muts = [m.strip() for m in (args.mutations or "").split(",") if m.strip()]

    # Copy PDB to temp dir (ProteinMPNN reads whole directory)
    tmpdir = tempfile.mkdtemp()
    pdb_copy = os.path.join(tmpdir, os.path.basename(args.complex))
    shutil.copy(args.complex, pdb_copy)

    ll = score_with_proteinmpnn(pdb_copy, muts)
    print(ll)
    shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
