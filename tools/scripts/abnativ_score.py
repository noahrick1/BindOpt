#!/usr/bin/env python3
"""AbNatiV antibody nativeness scorer.

Computes the AbNatiV nativeness score for a VH sequence (0..1, higher = more
native-like antibody). Used as the ab_nativeness signal in the developability axis.

Usage:
  python abnativ_score.py --seq EVQLVESGGGLVQPGG...

Output: single float (nativeness score 0..1) to stdout.
"""
import argparse


def score_nativeness(seq: str) -> float:
    from abnativ.model.scoring_functions import abnativ_scoring
    from Bio.SeqRecord import SeqRecord
    from Bio.Seq import Seq

    records = [SeqRecord(Seq(seq), id="variant", description="")]
    df_mean, _ = abnativ_scoring(
        model_type="VH",
        seq_records=records,
        batch_size=1,
        mean_score_only=True,
        do_align=True,
        verbose=False,
    )
    col = "AbNatiV VH Score" if "AbNatiV VH Score" in df_mean.columns else "AbNatiV_score"
    return float(df_mean[col].iloc[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", required=True, help="VH sequence")
    args = parser.parse_args()
    print(score_nativeness(args.seq))


if __name__ == "__main__":
    main()
