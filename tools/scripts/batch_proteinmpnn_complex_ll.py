#!/usr/bin/env python3
"""Batch ProteinMPNN complex log-likelihood scorer -- CORRECT per-variant version.

Unlike the old complex_ll_proteinmpnn.py / batch_complex_ll.py proteinmpnn path
(which scored the NATIVE PDB sequence and ignored the mutations -> a constant for
every variant), this feeds each variant's MUTATED sequence to ProteinMPNN via
`--path_to_fasta` and scores it against the fixed backbone.

Two verified essentials (empirically checked on 1YY9_fv):
  1. Chain ORDER in the fasta must be DESIGNED-CHAIN-FIRST, then visible chains
     alphabetically (e.g. D / A / C for VH-designed on 1YY9_fv) -- ProteinMPNN
     overwrites S positionally in that order. Wrong order silently scores a
     scrambled sequence (alphabetical A/C/D gave -3.42 vs correct -1.50 ~ native).
  2. ProteinMPNN's score is STOCHASTIC (random decode order, ~0.02-0.045 spread
     over seeds -- comparable to the deltaLL signal). Average over N passes
     (--num_seq_per_target N) to get a stable score; 8 passes -> residual ~0.005.

Score returned = -score.mean() over the designed chain (higher = better, matching
ESM-IF). Reproduces the WT baseline and gives variant-distinct deltaLLs.

Usage (bindopt env; the ProteinMPNN checkout comes from $BL_PROTEINMPNN_DIR):
  python batch_proteinmpnn_complex_ll.py \
    --complex /.../1YY9_fv.pdb --design_chain D \
    --input shard.jsonl --output mpnn_scores.jsonl --n_passes 8
  # shard.jsonl: one {"id": "...", "muts": ["S30A", ...]} per line (1-indexed on VH)
"""
import argparse, json, os, shutil, subprocess, sys
import numpy as np
from seqmut import apply_muts

MPNN_DIR = os.environ.get("BL_PROTEINMPNN_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "ProteinMPNN")
PY = sys.executable


def parse_chain_seqs(pdb_path, workdir):
    pdb_dir = os.path.join(workdir, "pdbs")
    os.makedirs(pdb_dir, exist_ok=True)
    shutil.copy(pdb_path, os.path.join(pdb_dir, os.path.basename(pdb_path)))
    parsed = os.path.join(workdir, "parsed.jsonl")
    subprocess.run([PY, f"{MPNN_DIR}/helper_scripts/parse_multiple_chains.py",
                    f"--input_path={pdb_dir}", f"--output_path={parsed}"],
                   check=True, capture_output=True, text=True)
    rec = json.loads(open(parsed).readline())
    return {k.split("seq_chain_")[1]: v for k, v in rec.items() if k.startswith("seq_chain_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complex", required=True)
    ap.add_argument("--design_chain", default="D", help="chain the muts index into (VH)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n_passes", type=int, default=8, help="forward passes to average (noise control)")
    args = ap.parse_args()

    variants = [json.loads(l) for l in open(args.input) if l.strip()]
    # Workdir under the output's directory (shared filesystem) -- avoids relying on
    # node-local /tmp.
    work = os.path.join(os.path.dirname(os.path.abspath(args.output)),
                        "_mpnn_" + os.path.basename(args.output).replace(".jsonl", ""))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    try:
        chains = parse_chain_seqs(args.complex, work)
        dc = args.design_chain
        if dc not in chains:
            raise SystemExit(f"design chain {dc} not in {list(chains)}")
        # VERIFIED order: designed chain first, then visible chains alphabetically.
        order = [dc] + sorted(c for c in chains if c != dc)

        # Replace '-' (gap/unknown from parse_PDB) with 'X' before building FASTA.
        # parse_PDB returns '-' for residues with unrecognised/missing AA type;
        # ProteinMPNN's alphabet_dict has no '-' key → KeyError on line 253.
        def sanitise(seq):
            return seq.replace("-", "X")

        fasta = os.path.join(work, "variants.fa")
        misnumbered = set()   # ids whose mutation does not match the residue at that position
        with open(fasta, "w") as f:
            for v in variants:
                seqs = dict(chains)
                mutated = apply_muts(chains[dc], v["muts"])
                if mutated is None:
                    misnumbered.add(v["id"])
                    mutated = chains[dc]          # placeholder so the fasta stays aligned; score dropped below
                seqs[dc] = sanitise(mutated)
                f.write(f">{v['id']}\n" +
                        "/".join(sanitise(seqs[c]) for c in order) + "\n")

        out_dir = os.path.join(work, "out")
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run([PY, f"{MPNN_DIR}/protein_mpnn_run.py",
                        "--pdb_path", args.complex,
                        "--pdb_path_chains", dc,              # score restricted to designed chain
                        "--path_to_fasta", fasta,
                        "--score_only", "1", "--batch_size", "1",
                        "--num_seq_per_target", str(args.n_passes),  # average N passes (noise control)
                        "--seed", "13",
                        "--out_folder", out_dir],
                       check=True, capture_output=True, text=True)

        sdir = os.path.join(out_dir, "score_only")
        with open(args.output, "w") as fo:
            for i, v in enumerate(variants, start=1):
                hits = [f for f in os.listdir(sdir) if f.endswith(f"_fasta_{i}.npz")]
                ll = float("nan")
                if hits and v["id"] not in misnumbered:
                    ll = -float(np.load(os.path.join(sdir, hits[0]))["score"].mean())
                fo.write(json.dumps({"id": v["id"], "ll": round(ll, 4)}) + "\n")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
