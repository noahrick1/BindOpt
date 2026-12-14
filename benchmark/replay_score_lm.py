#!/usr/bin/env python3
"""Antibody-LM scorers on replay variants: AntiBERTa2 (plausibility) and AbNatiV (VH nativeness).

Both are expensive or VH-only, so they run on the first --max-variants variants of each
assay (a random subsample, since variants.jsonl is already shuffled) and are judged by
whole-pool rank correlation only (replay.py takes them as `name=path` extra selectors;
slate metrics on a few hundred variants would be misleading).

Writes <replay>/lm_antiberta2.jsonl and <replay>/lm_abnativ.jsonl with rows
{"assay", "id", "score"}.  AbNatiV is skipped for assays where the mutated chain is the
light chain (its model is VH only).

Usage: python benchmark/replay_score_lm.py --replay <dir> [--max-variants 400] [--scorers antiberta2,abnativ]
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "tools", "scripts")
sys.path.insert(0, SCRIPTS)
from seqmut import apply_muts  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--max-variants", type=int, default=400)
    ap.add_argument("--scorers", default="antiberta2,abnativ")
    a = ap.parse_args()
    want = set(a.scorers.split(","))
    tmp = tempfile.mkdtemp(prefix="replay_lm_")
    outs = {k: open(os.path.join(a.replay, f"lm_{k}.jsonl"), "w") for k in want}
    for assay in sorted(os.listdir(a.replay)):
        d = os.path.join(a.replay, assay)
        if not os.path.exists(os.path.join(d, "parent.json")):
            continue
        info = json.load(open(os.path.join(d, "parent.json")))
        variants = [json.loads(l) for l in open(os.path.join(d, "variants.jsonl")) if l.strip()][: a.max_variants]
        inp = os.path.join(tmp, "in.jsonl")
        n = 0
        with open(inp, "w") as f:
            for v in variants:
                s = apply_muts(info["parent_seq"], v["muts"])
                if s:
                    f.write(json.dumps({"id": v["id"], "seq": s}) + "\n")
                    n += 1
        for name, script, key in (("antiberta2", "batch_antibody_ll.py", "antiberta2_ll"),
                                  ("abnativ", "batch_abnativ.py", "ab_nativeness")):
            if name not in want:
                continue
            if name == "abnativ" and info["mut_chain_is"] != "heavy":
                print(f"[{assay}] {name}: skipped (light chain)", flush=True)
                continue
            out = os.path.join(tmp, f"{name}.jsonl")
            if os.path.exists(out):
                os.remove(out)
            r = subprocess.run([sys.executable, f"{SCRIPTS}/{script}", "--input", inp, "--output", out],
                               capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(out):
                print(f"[{assay}] {name}: failed: {(r.stderr or '').strip().splitlines()[-2:]}", flush=True)
                continue
            k = 0
            for j in map(json.loads, open(out)):
                v = j.get(key)
                if v is not None and v == v:
                    outs[name].write(json.dumps({"assay": assay, "id": j["id"], "score": v}) + "\n")
                    k += 1
            outs[name].flush()
            print(f"[{assay}] {name}: {k}/{n}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
