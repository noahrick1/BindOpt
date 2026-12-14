#!/usr/bin/env python3
"""Score the SKEMPI benchmark with the pipeline's own batch scripts (tools/scripts/).

Calls the exact scripts the pipeline calls, one (pdb, chain) at a time, so the
benchmark measures the real implementation:
  proteinmpnn  batch_proteinmpnn_complex_ll.py   score = LL(mut) - LL(wt)   (higher = better)
  proteinmpnn_bind  StaB-ddG-style binding signal: [LL(mut | complex) - LL(wt | complex)]
               - [LL(mut | binder alone) - LL(wt | binder alone)]; the same ProteinMPNN script run on
               the complex and on a PDB holding only the mutated chain
  thermompnn   batch_thermompnn.py               score = -ddg_stab  (the pipeline treats
               NEGATIVE ddg_stab as stabilizing, scoring.py; the benchmark therefore also
               tests that sign assumption)
  stabddg      batch_stabddg.py                  score = -stabddg (positive = weaker binding, so negate);
               the complex's two sides come from the SKEMPI complex id (1AO7_ABC_DE)
  esm2         batch_esm2_pll.py                 score = PLL(mut chain) - PLL(wt chain)
               (chains > --esm2-max-len residues are skipped: per-position masking is O(L) passes)

Usage: python benchmark/score_pipeline_scripts.py --scorer proteinmpnn --mutations M.jsonl \
          --pdbs <dir> --out scores_proteinmpnn.jsonl [--strata ...] [--limit-complexes N]
Run inside the bindopt env (the interpreter running this is used for every script).
"""
from __future__ import annotations
import argparse, collections, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "tools", "scripts")
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
       "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
       "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def chain_seq(pdb_path: str, chain: str) -> str:
    seen, out = set(), []
    for line in open(pdb_path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain:
            k = line[22:27]
            if k not in seen:
                seen.add(k)
                out.append(AA3.get(line[17:20], "X"))
    return "".join(out)


def write_chain_only(pdb_path: str, chain: str, dst: str) -> None:
    with open(dst, "w") as f:
        for line in open(pdb_path):
            if line.startswith("ATOM") and line[21] == chain:
                f.write(line)
        f.write("END\n")


def run(cmd: list, tag: str) -> bool:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  {tag}: exit {r.returncode}: {r.stderr.strip().splitlines()[-1:] }", flush=True)
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", required=True, choices=["proteinmpnn", "proteinmpnn_bind", "thermompnn", "stabddg", "esm2"])
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--pdbs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strata", default="antibody,protease,other,tcr")
    ap.add_argument("--limit-complexes", type=int, default=0)
    ap.add_argument("--esm2-max-len", type=int, default=300)
    ap.add_argument("--n-passes", type=int, default=8)
    a = ap.parse_args()

    strata = set(a.strata.split(","))
    groups = collections.OrderedDict()
    for l in open(a.mutations):
        if l.strip():
            r = json.loads(l)
            if r["stratum"] in strata:
                groups.setdefault((r["pdb"], r["chain"]), []).append(r)
    keys = list(groups)
    if a.limit_complexes:
        keys = keys[: a.limit_complexes]
    py = sys.executable
    fo = open(a.out, "w")
    t0 = time.time()
    fails = 0
    tmp = tempfile.mkdtemp(prefix="bench_")
    for i, (pdb, ch) in enumerate(keys, 1):
        rows = groups[(pdb, ch)]
        pdb_path = os.path.join(a.pdbs, pdb + ".pdb")
        inp, outp = os.path.join(tmp, "in.jsonl"), os.path.join(tmp, "out.jsonl")
        if os.path.exists(outp):
            os.remove(outp)
        ok, scores = False, {}
        if a.scorer in ("proteinmpnn", "proteinmpnn_bind", "thermompnn"):
            with open(inp, "w") as f:
                if a.scorer != "thermompnn":
                    f.write(json.dumps({"id": "__wt__", "muts": []}) + "\n")
                for r in rows:
                    f.write(json.dumps({"id": r["mut"], "muts": [r["mut"]]}) + "\n")
            if a.scorer in ("proteinmpnn", "proteinmpnn_bind"):
                ok = run([py, f"{SCRIPTS}/batch_proteinmpnn_complex_ll.py", "--complex", pdb_path,
                          "--design_chain", ch, "--input", inp, "--output", outp,
                          "--n_passes", str(a.n_passes)], f"{pdb}:{ch}")
                alone_res = {}
                if ok and a.scorer == "proteinmpnn_bind":
                    apdb = os.path.join(tmp, f"{pdb}_{ch}_alone.pdb")
                    aout = os.path.join(tmp, "out_alone.jsonl")
                    write_chain_only(pdb_path, ch, apdb)
                    if os.path.exists(aout):
                        os.remove(aout)
                    ok = run([py, f"{SCRIPTS}/batch_proteinmpnn_complex_ll.py", "--complex", apdb,
                              "--design_chain", ch, "--input", inp, "--output", aout,
                              "--n_passes", str(a.n_passes)], f"{pdb}:{ch}:alone")
                    if ok and os.path.exists(aout):
                        alone_res = {j["id"]: j for j in map(json.loads, open(aout))}
            else:
                ok = run([py, f"{SCRIPTS}/batch_thermompnn.py", "--pdb", pdb_path, "--chain", ch,
                          "--input", inp, "--output", outp], f"{pdb}:{ch}")
            if ok and os.path.exists(outp):
                res = {j["id"]: j for j in map(json.loads, open(outp))}
                if a.scorer in ("proteinmpnn", "proteinmpnn_bind"):
                    wt = res.get("__wt__", {}).get("ll")
                    wt_a = alone_res.get("__wt__", {}).get("ll")
                    for r in rows:
                        v = res.get(r["mut"], {}).get("ll")
                        if wt is None or v is None or v != v or wt != wt:
                            continue
                        if a.scorer == "proteinmpnn":
                            scores[r["mut"]] = v - wt
                        else:
                            va = alone_res.get(r["mut"], {}).get("ll")
                            if va is not None and wt_a is not None and va == va and wt_a == wt_a:
                                scores[r["mut"]] = (v - wt) - (va - wt_a)
                else:
                    for r in rows:
                        v = res.get(r["mut"], {}).get("ddg_stab")
                        if v is not None and v == v:
                            scores[r["mut"]] = -float(v)
        elif a.scorer == "stabddg":
            ok = True
            for cid in sorted({r["cid"] for r in rows}):
                side1, side2 = cid.split("_")[-2:]
                ab, ag = (side1, side2) if ch in side1 else (side2, side1)
                sub_rows = [r for r in rows if r["cid"] == cid]
                with open(inp, "w") as f:
                    for r in sub_rows:
                        f.write(json.dumps({"id": r["mut"], "muts": [r["mut"]]}) + "\n")
                if os.path.exists(outp):
                    os.remove(outp)
                ok_c = run([py, f"{SCRIPTS}/batch_stabddg.py", "--pdb", pdb_path, "--chain", ch,
                            "--antibody-chains", ab, "--antigen-chains", ag,
                            "--input", inp, "--output", outp], f"{cid}:{ch}")
                ok = ok and ok_c
                if ok_c and os.path.exists(outp):
                    for j in map(json.loads, open(outp)):
                        if j.get("stabddg") is not None:
                            scores[j["id"]] = -float(j["stabddg"])
        else:  # esm2
            wt = chain_seq(pdb_path, ch)
            if not wt or len(wt) > a.esm2_max_len:
                print(f"  {pdb}:{ch}: skipped (len {len(wt)})", flush=True)
                continue
            with open(inp, "w") as f:
                f.write(json.dumps({"id": "__wt__", "seq": wt}) + "\n")
                for r in rows:
                    s = list(wt)
                    if s[r["pos"] - 1] != r["wt"]:
                        continue
                    s[r["pos"] - 1] = r["aa"]
                    f.write(json.dumps({"id": r["mut"], "seq": "".join(s)}) + "\n")
            ok = run([py, f"{SCRIPTS}/batch_esm2_pll.py", "--input", inp, "--output", outp], f"{pdb}:{ch}")
            if ok and os.path.exists(outp):
                res = {j["id"]: j.get("esm2_pll") for j in map(json.loads, open(outp))}
                w = res.get("__wt__")
                for r in rows:
                    v = res.get(r["mut"])
                    if w is not None and v is not None:
                        scores[r["mut"]] = v - w
        if not ok:
            fails += 1
        for r in rows:
            if r["mut"] in scores:
                fo.write(json.dumps(dict(pdb=pdb, chain=ch, mut=r["mut"], score=scores[r["mut"]])) + "\n")
        fo.flush()
        print(f"[{i}/{len(keys)}] {pdb}:{ch} scored {len(scores)}/{len(rows)} ({time.time()-t0:.0f}s) failed_groups={fails}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
