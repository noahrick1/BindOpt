#!/usr/bin/env python3
"""ESM-IF1 deep mutational scan — landscape mapping mode.

Scores ALL single amino acid substitutions at every position of the specified
chain against the WT complex. Keeps ALL singles regardless of sign
(data-collection run). Combos are NOT scored here — scoring happens downstream
in phase2. The singles landscape is saved separately for calibration analysis.

Usage:
  python dms_scan.py \
    --complex wt_complex.pdb \
    --chain D \
    --max_position 119 \
    --combo_sizes 5,6,7,8,9,10,11,12 \
    --repeats 8 \
    --n_output 5000 \
    --singles_output singles_landscape.jsonl \
    --output combos.jsonl
"""
import argparse, json, os, random, sys
import numpy as np
import pdbclean

AA = list("ACDEFGHIKLMNPQRSTVWY")


def load_model():
    import esm, torch
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device), alphabet, device


def load_complex(pdb_path: str):
    from esm.inverse_folding import multichain_util, util as ifutil
    structure = ifutil.load_structure(pdbclean.sanitized(pdb_path))
    return multichain_util.extract_coords_from_complex(structure)


def score_chain(model, alphabet, coords, seqs, chain_id, device) -> float:
    from esm.inverse_folding import multichain_util
    seq = seqs.get(chain_id, "")
    if not seq:
        return float("nan")
    ll, _ = multichain_util.score_sequence_in_complex(
        model, alphabet, coords, chain_id, seq
    )
    return float(ll)


def apply_single(seqs, chain_id, pos_1indexed, new_aa):
    new_seqs = dict(seqs)
    seq = list(seqs[chain_id])
    seq[pos_1indexed - 1] = new_aa
    new_seqs[chain_id] = "".join(seq)
    return new_seqs


def apply_muts(seqs, chain_id, muts):
    new_seqs = dict(seqs)
    seq = list(seqs[chain_id])
    for m in muts:
        seq[int(m[1:-1]) - 1] = m[-1]
    new_seqs[chain_id] = "".join(seq)
    return new_seqs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complex",        required=True)
    parser.add_argument("--chain",          default="D")
    parser.add_argument("--max_position",   type=int, default=None)
    parser.add_argument("--combo_sizes",    default="5,6,7,8,9,10,11,12")
    parser.add_argument("--repeats",        type=int, default=8)
    parser.add_argument("--n_output",       type=int, default=5000)
    parser.add_argument("--singles_output", default="")
    parser.add_argument("--output",         required=True)
    # Legacy flags — accepted but ignored in landscape-mapping mode
    parser.add_argument("--keep_better_than_wt", default="false")
    parser.add_argument("--exclude_positions", default="",
                        help="comma-separated 1-based positions to SKIP (e.g. CDR+linker for a framework-only run)")
    args = parser.parse_args()

    combo_sizes = [int(x) for x in args.combo_sizes.split(",")]
    scan_through = args.max_position  # None = full chain
    exclude_set = {int(x) for x in args.exclude_positions.split(",") if x.strip()}
    if exclude_set:
        print(f"FRAMEWORK-ONLY: excluding {len(exclude_set)} positions (CDR/linker) from the scan", flush=True)

    print("Loading ESM-IF1 model...", flush=True)
    model, alphabet, device = load_model()

    print(f"Loading WT complex: {args.complex}", flush=True)
    wt_coords, wt_seqs = load_complex(args.complex)
    chain_seq = wt_seqs.get(args.chain, "")
    if not chain_seq:
        print(f"ERROR: chain {args.chain} not found. Available: {list(wt_seqs)}", flush=True)
        sys.exit(1)

    max_pos = scan_through if scan_through else len(chain_seq)
    scan_seq = chain_seq[:max_pos]
    print(f"Chain {args.chain}: {len(chain_seq)} aa total, scanning positions 1-{max_pos}", flush=True)

    # WT baseline score
    wt_ll = score_chain(model, alphabet, wt_coords, wt_seqs, args.chain, device)
    print(f"WT: wt_ll={wt_ll:.4f}", flush=True)

    # === Single-mutation DMS ===
    singles = []   # {mut, wt_ll, delta_wt}
    total = len(scan_seq) * len(AA)
    checked = 0
    for pos, wt_aa in enumerate(scan_seq):
        if (pos + 1) in exclude_set:
            continue   # framework-only run: skip CDR/linker positions entirely
        for new_aa in AA:
            if new_aa == wt_aa:
                continue
            mut_str = f"{wt_aa}{pos+1}{new_aa}"
            try:
                mut_seqs = apply_single(wt_seqs, args.chain, pos + 1, new_aa)
                ll_wt = score_chain(model, alphabet, wt_coords, mut_seqs, args.chain, device)
                singles.append({
                    "mut":      mut_str,
                    "wt_ll":    round(ll_wt, 4),
                    "delta_wt": round(ll_wt - wt_ll, 4),
                })
            except Exception:
                pass
            checked += 1
            if checked % 200 == 0:
                n_pos = sum(1 for s in singles if s["delta_wt"] > 0)
                print(f"  DMS {checked}/{total} | wt+={n_pos}", flush=True)

    print(f"Singles done: {len(singles)} total | wt+={sum(1 for s in singles if s['delta_wt']>0)}", flush=True)

    # Save singles landscape
    if args.singles_output:
        with open(args.singles_output, "w") as f:
            for s in singles:
                f.write(json.dumps(s) + "\n")
        print(f"Singles landscape saved to {args.singles_output}", flush=True)

    # === Combinatorial sampling — ALL singles, no filtering ===
    # Combos are NOT scored here; phase2 handles full 4-vote scoring.
    rng = random.Random(42)
    combos = []
    # EXPLOIT mode (keep_better_than_wt=true): combine only BENEFICIAL singles
    # (delta_wt>0) -> climbs above parent. LANDSCAPE (false): combine ALL singles
    # (random) -> stays ~parent. This is the validated fix (0 -> 96.8% beat parent).
    if str(args.keep_better_than_wt).lower() in ("true","1","yes"):
        mut_strs = [s["mut"] for s in singles if s.get("delta_wt", 0) > 0]
        print(f"EXPLOIT: combining {len(mut_strs)} beneficial singles (delta_wt>0)", flush=True)
    else:
        mut_strs = [s["mut"] for s in singles]
        print(f"LANDSCAPE: combining all {len(mut_strs)} singles", flush=True)

    for size in combo_sizes:
        if len(mut_strs) < size:
            continue
        n_samples = args.repeats * max(10, len(mut_strs) // size)
        for _ in range(n_samples):
            combo = rng.sample(mut_strs, size)
            positions = [int(m[1:-1]) for m in combo]
            if len(set(positions)) < len(positions):
                continue   # overlapping positions
            combos.append({"muts": sorted(combo, key=lambda m: int(m[1:-1])),
                           "n_mut": size})

    # Deduplicate and shuffle for diversity
    seen = set()
    unique_combos = []
    for c in combos:
        key = ",".join(c["muts"])
        if key not in seen:
            seen.add(key)
            unique_combos.append(c)
    rng.shuffle(unique_combos)

    print(f"Combos sampled: {len(unique_combos)} unique | writing top {args.n_output}", flush=True)

    with open(args.output, "w") as f:
        for c in unique_combos[:args.n_output]:
            f.write(json.dumps(c) + "\n")

    print(f"Done. {min(len(unique_combos), args.n_output)} combos written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
