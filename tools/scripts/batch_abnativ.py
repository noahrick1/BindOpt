#!/usr/bin/env python3
"""Batch AbNatiV VH nativeness scorer.

Loads the AbNatiV model once and scores all input sequences, amortising the
model-loading cost across the whole propose batch (~seconds vs one load per
variant in per-variant mode).

Input:  JSONL  {id, seq}
Output: JSONL  {id, ab_nativeness}
"""
import argparse
import json


def score_batch(id_seq_pairs: list) -> list:
    """Score a list of (id, seq) tuples with one AbNatiV model load."""
    from abnativ.model.scoring_functions import abnativ_scoring
    from Bio.SeqRecord import SeqRecord
    from Bio.Seq import Seq

    records = [SeqRecord(Seq(seq), id=sid, description="") for sid, seq in id_seq_pairs]
    try:
        df, _ = abnativ_scoring(
            model_type="VH",
            seq_records=records,
            batch_size=len(records),
            mean_score_only=True,
            do_align=True,
            verbose=False,
        )
        col = "AbNatiV VH Score" if "AbNatiV VH Score" in df.columns else "AbNatiV_score"
        return [float(x) for x in df[col]]
    except Exception as e:
        print(f"[batch_abnativ] batch failed ({e}), scoring per-sequence", flush=True)
        scores = []
        for sid, seq in id_seq_pairs:
            try:
                rec = [SeqRecord(Seq(seq), id=sid, description="")]
                df2, _ = abnativ_scoring(
                    model_type="VH", seq_records=rec, batch_size=1,
                    mean_score_only=True, do_align=True, verbose=False,
                )
                col = "AbNatiV VH Score" if "AbNatiV VH Score" in df2.columns else "AbNatiV_score"
                scores.append(float(df2[col].iloc[0]))
            except Exception:
                scores.append(None)
        return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="JSONL file with {id, seq} records")
    parser.add_argument("--output", required=True, help="JSONL file for {id, ab_nativeness}")
    args = parser.parse_args()

    rows = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        open(args.output, "w").close()
        return

    scores = score_batch([(r["id"], r["seq"]) for r in rows])
    with open(args.output, "w") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "ab_nativeness": s}) + "\n")


if __name__ == "__main__":
    main()