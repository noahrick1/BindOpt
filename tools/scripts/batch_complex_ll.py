#!/usr/bin/env python3
"""Batch inverse-folding complex log-likelihood scorer (ESM-IF1 or ProteinMPNN).

Reads a JSONL where each line is {"id": "...", "muts": ["A5V", ...]}
Loads the complex ONCE, scores all variants, writes {"id": "...", "ll": -1.42}

Usage:
  python batch_complex_ll.py --tool esmif \
    --complex complex.pdb --chain H \
    --input variants.jsonl --output scores.jsonl
"""
import argparse, json, sys
import numpy as np
import pdbclean


def score_all_esmif(pdb_path: str, chain_id: str, variants: list) -> dict:
    import torch
    from esm.inverse_folding import multichain_util, util as ifutil

    model, alphabet = __import__("esm").pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"ESM-IF loaded on {device}", flush=True)

    structure = ifutil.load_structure(pdbclean.sanitized(pdb_path))
    coords, native_seqs = multichain_util.extract_coords_from_complex(structure)
    wt_seq = native_seqs[chain_id]

    scores = {}
    for i, v in enumerate(variants):
        seq = list(wt_seq)
        bad = False
        for m in v["muts"]:
            pos = int(m[1:-1]) - 1
            if not (0 <= pos < len(seq)) or seq[pos] != m[0]:
                bad = True  # wrong residue at this position: the mutation would land on the wrong site
                break
            seq[pos] = m[-1]
        if bad:
            scores[v["id"]] = float("nan")
            continue
        mut_seqs = dict(native_seqs)
        mut_seqs[chain_id] = "".join(seq)
        try:
            ll, _ = multichain_util.score_sequence_in_complex(
                model, alphabet, coords, chain_id, mut_seqs[chain_id])
            scores[v["id"]] = float(ll)
        except Exception as e:
            scores[v["id"]] = float("nan")
        if (i + 1) % 50 == 0:
            print(f"  scored {i+1}/{len(variants)}", flush=True)
    return scores


def score_all_proteinmpnn(pdb_path: str, variants: list) -> dict:
    """ProteinMPNN backbone score (same for all variants — backbone is fixed).
    Uses a dedicated tmp dir containing only the target PDB to avoid parse conflicts."""
    import torch, os, subprocess, tempfile, shutil
    import numpy as np

    mpnn_dir = os.environ.get("BL_PROTEINMPNN_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "ProteinMPNN")
    python_bin = sys.executable
    tmpdir = tempfile.mkdtemp()

    scores = {v["id"]: float("nan") for v in variants}
    try:
        # Copy only the target PDB into a clean dir so parse_multiple_chains
        # doesn't pick up other PDB files.
        pdb_dir = os.path.join(tmpdir, "pdbs")
        os.makedirs(pdb_dir)
        shutil.copy(pdb_path, os.path.join(pdb_dir, os.path.basename(pdb_path)))

        parsed_path = os.path.join(tmpdir, "parsed.jsonl")
        subprocess.run([python_bin, f"{mpnn_dir}/helper_scripts/parse_multiple_chains.py",
                        f"--input_path={pdb_dir}",
                        f"--output_path={parsed_path}"],
                       check=True, capture_output=True, text=True)

        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir)
        subprocess.run([python_bin, f"{mpnn_dir}/protein_mpnn_run.py",
                        "--jsonl_path", parsed_path,
                        "--out_folder", out_dir,
                        "--score_only", "1", "--batch_size", "1"],
                       check=True, capture_output=True, text=True)

        score_files = [f for f in os.listdir(f"{out_dir}/scores") if f.endswith(".npz")]
        if score_files:
            data = np.load(f"{out_dir}/scores/{score_files[0]}")
            base_score = float(np.mean(data["score"]))
            for v in variants:
                scores[v["id"]] = base_score
    except Exception as e:
        print(f"ProteinMPNN batch scoring failed ({e}); returning NaN — phase2 will fallback per-variant", flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", choices=["esmif", "proteinmpnn"], required=True)
    parser.add_argument("--complex", required=True)
    parser.add_argument("--chain", default="D")
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    variants = [json.loads(l) for l in open(args.input) if l.strip()]
    print(f"Scoring {len(variants)} variants with {args.tool}...", flush=True)

    if args.tool == "esmif":
        scores = score_all_esmif(args.complex, args.chain, variants)
    else:
        scores = score_all_proteinmpnn(args.complex, variants)

    with open(args.output, "w") as f:
        for vid, ll in scores.items():
            f.write(json.dumps({"id": vid, "ll": round(ll, 4)}) + "\n")

    print(f"Done. Written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
