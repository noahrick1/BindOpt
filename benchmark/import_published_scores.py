#!/usr/bin/env python3
"""Turn a published SKEMPI prediction table into score files for evaluate.py.

GearBind's repository ships `data/skempi_v2_with_all_results_0415.csv`: every SKEMPI 2.0 row with a
5-fold assignment (by complex, no complex spans two folds) and the predictions of GearBind,
GearBind+P, FoldX, Flex ddG, Bind-ddG and ESM models. Reading predictions from that table lets us
score tools we cannot or do not want to run (FoldX needs a licence; GearBind needs FoldX-built
mutant structures) with exactly the same evaluator as the tools we run ourselves.

The predictions are the authors' own cross-validation predictions (each complex is predicted by a
model that did not train on its fold), not our run, and near-identical complexes can sit in
different folds. Treat them as an optimistic reference.

Sign: SKEMPI ddG is positive for WEAKER binding and so are these predictions; the pipeline
convention is higher = stronger binding, so the score written is the NEGATIVE of the prediction.

  python benchmark/import_published_scores.py --table skempi_v2_with_all_results_0415.csv \
      --columns GearBind,GearBind+P,FoldX,Flex-ddG --out-prefix <dir>/scores_pub
  -> <dir>/scores_pub_GearBind.jsonl ...  ({pdb, chain, mut, score}; single mutations only)
"""
import argparse, csv, json, re

MUT = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+[A-Za-z]?)([A-Z])$")  # wt, chain, position(+icode), aa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--columns", default="GearBind,GearBind+P,FoldX,Flex-ddG,Bind-ddG")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    cols = [c for c in a.columns.split(",") if c]
    rows = list(csv.DictReader(open(a.table)))
    out = {c: open(f"{a.out_prefix}_{c.replace('+', '_').replace('-', '_')}.jsonl", "w") for c in cols}
    n = skipped = 0
    for r in rows:
        ms = r["Mutation(s)_cleaned"].split(",")
        if len(ms) != 1:
            continue
        m = MUT.match(ms[0])
        if not m:
            skipped += 1
            continue
        wt, chain, pos, aa = m.groups()
        pdb = r["#Pdb"].split("_")[0]
        for c in cols:
            try:
                v = float(r[c])
            except (ValueError, KeyError):
                continue
            out[c].write(json.dumps({"pdb": pdb, "chain": chain, "mut": f"{wt}{pos}{aa}", "score": -v}) + "\n")
        n += 1
    for f in out.values():
        f.close()
    print(f"{n} single-mutation rows written for {cols}; {skipped} unparsable")


if __name__ == "__main__":
    main()
