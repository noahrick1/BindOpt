#!/usr/bin/env python3
"""Score replay variants with the pipeline's own batch scripts.

Input: <replay_dir>/<assay>/{variants.jsonl, parent.json} from abbibench_prep.py.
Output per assay: scores.jsonl with one row per variant:
  {"id", "esmif_ll", "proteinmpnn_ll", "ddg_stab", "esm2_pll", "stabddg", "add_wt"}
plus wt.json with the parent's own esmif_ll / proteinmpnn_ll / esm2_pll.

Same calls the pipeline makes in phase2_batch (so this measures the *current
pipeline*, not a re-implementation):
  esmif_ll         tools/scripts/batch_complex_ll.py --tool esmif      (complex LL of the variant)
  proteinmpnn_ll   tools/scripts/batch_proteinmpnn_complex_ll.py      (designed chain first, 8 passes)
  ddg_stab         tools/scripts/batch_thermompnn.py                  (negative = stabilizing)
  esm2_pll         tools/scripts/batch_esm2_pll.py                    (sequence only)
  stabddg          tools/scripts/batch_stabddg.py                     (positive = weaker binding; antibody side =
                                                                       heavy + light chain, antigen side from the
                                                                       AbBiBench metadata.json)
  add_wt           sum of single-mutation ESM-IF dLL (the propose-stage landscape signal)

Resumable: a scorer whose output file already exists for an assay is skipped.

Usage:
  python benchmark/replay_score.py --replay <dir> [--assays a,b] [--max-variants 1500]
         [--scorers esmif,proteinmpnn,thermompnn,esm2,stabddg] [--metadata <AbBiBench metadata.json>] [--n-passes 8]
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "tools", "scripts")
sys.path.insert(0, SCRIPTS)
from seqmut import apply_muts  # noqa: E402


def run(cmd, tag):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or "").strip().splitlines()[-3:]
        print(f"  {tag}: exit {r.returncode}: {tail}", flush=True)
        return False
    return True


def read(path):
    return {j["id"]: j for j in map(json.loads, open(path))} if os.path.exists(path) else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--assays", default="")
    ap.add_argument("--max-variants", type=int, default=1500)
    ap.add_argument("--scorers", default="esmif,proteinmpnn,thermompnn,esm2,stabddg")
    ap.add_argument("--metadata", default="", help="AbBiBench metadata.json (default: <replay>/../metadata.json); "
                                                  "the stabddg step takes the antibody/antigen chains from it")
    ap.add_argument("--n-passes", type=int, default=8)
    a = ap.parse_args()
    scorers = set(a.scorers.split(","))
    py = sys.executable
    names = [n for n in sorted(os.listdir(a.replay)) if os.path.exists(os.path.join(a.replay, n, "parent.json"))]
    if a.assays:
        names = [n for n in names if n in set(a.assays.split(","))]
    meta_path = a.metadata or os.path.join(os.path.dirname(os.path.abspath(a.replay)), "metadata.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    t0 = time.time()
    for assay in names:
        d = os.path.join(a.replay, assay)
        info = json.load(open(os.path.join(d, "parent.json")))
        variants = [json.loads(l) for l in open(os.path.join(d, "variants.jsonl")) if l.strip()][: a.max_variants]
        pdb, chain, parent = info["pdb"], info["chain"], info["parent_seq"]
        singles = sorted({m for v in variants for m in v["muts"]})
        print(f"[{assay}] chain {chain} len {len(parent)}  variants {len(variants)}  unique singles {len(singles)}  ({time.time()-t0:.0f}s)", flush=True)

        # ESM-IF + ProteinMPNN input: WT, singles (for add_wt), then the variants
        inp = os.path.join(d, "in_ll.jsonl")
        with open(inp, "w") as f:
            f.write(json.dumps({"id": "__wt__", "muts": []}) + "\n")
            for m in singles:
                f.write(json.dumps({"id": "S:" + m, "muts": [m]}) + "\n")
            for v in variants:
                f.write(json.dumps({"id": v["id"], "muts": v["muts"]}) + "\n")
        out_if = os.path.join(d, "raw_esmif.jsonl")
        if "esmif" in scorers and not os.path.exists(out_if):
            run([py, f"{SCRIPTS}/batch_complex_ll.py", "--tool", "esmif", "--complex", pdb, "--chain", chain,
                 "--input", inp, "--output", out_if], f"{assay}:esmif")
        out_mp = os.path.join(d, "raw_proteinmpnn.jsonl")
        if "proteinmpnn" in scorers and not os.path.exists(out_mp):
            only_v = os.path.join(d, "in_mpnn.jsonl")
            with open(only_v, "w") as f:
                f.write(json.dumps({"id": "__wt__", "muts": []}) + "\n")
                for v in variants:
                    f.write(json.dumps({"id": v["id"], "muts": v["muts"]}) + "\n")
            run([py, f"{SCRIPTS}/batch_proteinmpnn_complex_ll.py", "--complex", pdb, "--design_chain", chain,
                 "--input", only_v, "--output", out_mp, "--n_passes", str(a.n_passes)], f"{assay}:proteinmpnn")
        out_tm = os.path.join(d, "raw_thermompnn.jsonl")
        if "thermompnn" in scorers and not os.path.exists(out_tm):
            tin = os.path.join(d, "in_tm.jsonl")
            with open(tin, "w") as f:
                for v in variants:
                    f.write(json.dumps({"id": v["id"], "muts": v["muts"]}) + "\n")
            run([py, f"{SCRIPTS}/batch_thermompnn.py", "--pdb", pdb, "--chain", chain,
                 "--input", tin, "--output", out_tm], f"{assay}:thermompnn")
        out_e2 = os.path.join(d, "raw_esm2.jsonl")
        if "esm2" in scorers and not os.path.exists(out_e2):
            ein = os.path.join(d, "in_esm2.jsonl")
            with open(ein, "w") as f:
                f.write(json.dumps({"id": "__wt__", "seq": parent}) + "\n")
                for v in variants:
                    s = apply_muts(parent, v["muts"])
                    if s:
                        f.write(json.dumps({"id": v["id"], "seq": s}) + "\n")
            run([py, f"{SCRIPTS}/batch_esm2_pll.py", "--input", ein, "--output", out_e2], f"{assay}:esm2")

        out_sb = os.path.join(d, "raw_stabddg.jsonl")
        if "stabddg" in scorers and not os.path.exists(out_sb):
            m = meta.get(assay) or meta.get(info.get("pdb_id", ""), {})
            ab = "".join(c for c in (m.get("heavy_chain"), m.get("light_chain")) if c)
            ag = "".join(m.get("antigen_chains") or [])
            if not ab or not ag:
                print(f"  {assay}:stabddg skipped (no chains in {meta_path})", flush=True)
            else:
                sin = os.path.join(d, "in_stabddg.jsonl")
                with open(sin, "w") as f:
                    for v in variants:
                        f.write(json.dumps({"id": v["id"], "muts": v["muts"]}) + "\n")
                run([py, f"{SCRIPTS}/batch_stabddg.py", "--pdb", pdb, "--chain", chain, "--antibody-chains", ab,
                     "--antigen-chains", ag, "--input", sin, "--output", out_sb], f"{assay}:stabddg")

        r_if, r_mp, r_tm, r_e2 = read(out_if), read(out_mp), read(out_tm), read(out_e2)
        r_sb = read(out_sb)
        wt_if = r_if.get("__wt__", {}).get("ll")
        wt = {"esmif_ll": wt_if, "proteinmpnn_ll": r_mp.get("__wt__", {}).get("ll"),
              "esm2_pll": r_e2.get("__wt__", {}).get("esm2_pll")}
        json.dump(wt, open(os.path.join(d, "wt.json"), "w"))
        with open(os.path.join(d, "scores.jsonl"), "w") as f:
            for v in variants:
                row = {"id": v["id"], "esmif_ll": r_if.get(v["id"], {}).get("ll"),
                       "proteinmpnn_ll": r_mp.get(v["id"], {}).get("ll"),
                       "ddg_stab": r_tm.get(v["id"], {}).get("ddg_stab"),
                       "esm2_pll": r_e2.get(v["id"], {}).get("esm2_pll"),
                       "stabddg": r_sb.get(v["id"], {}).get("stabddg")}
                aw, ok = 0.0, wt_if is not None
                for m in v["muts"]:
                    s = r_if.get("S:" + m, {}).get("ll")
                    if s is None or s != s or not ok:
                        ok = False
                        break
                    aw += s - wt_if
                row["add_wt"] = aw if ok else None
                f.write(json.dumps(row) + "\n")
        n = {k: sum(1 for l in open(os.path.join(d, "scores.jsonl")) if json.loads(l).get(k) is not None)
             for k in ("esmif_ll", "proteinmpnn_ll", "ddg_stab", "esm2_pll", "stabddg", "add_wt")}
        print(f"[{assay}] scored: {n}  ({time.time()-t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
