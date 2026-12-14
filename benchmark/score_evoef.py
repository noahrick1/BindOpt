#!/usr/bin/env python3
"""Score the SKEMPI benchmark mutations with EvoEF1 (open-source, MIT licence).

Protocol = EvoEF's README: RepairStructure once per complex, BuildMutant for all
mutants of the complex in one call, then ComputeBinding / ComputeStability on
the repaired wild type and on every mutant model.

Writes score files (higher = predicted better, i.e. the NEGATIVE of the energy change):
  evoef_bind        -ddG_bind   vs the repaired wild type   (README protocol)
  evoef_bind_wtref  -ddG_bind   vs a wild-type model that went through the same
                    rotamer optimisation as the mutant (EvoEF writes *_WT.pdb); removes
                    the optimisation offset, so it is the fairer comparison
  evoef_stab        -ddG_stability (vs the repaired wild type)

The two chain groups come from the SKEMPI complex id (e.g. 1CSE_E_I -> --split=E,I),
so several partner chains on one side work natively.

Usage: python benchmark/score_evoef.py --mutations M.jsonl --pdbs <dir> --evoef <binary> \
          --out-prefix <dir>/scores [--workers 16] [--runs 5] [--strata antibody,...]
"""
from __future__ import annotations
import argparse, collections, json, multiprocessing as mp, os, re, shutil, subprocess, sys, tempfile

TOTAL = re.compile(r"^Total\s*=\s*(-?\d+(?:\.\d+)?)", re.M)


def _run(evoef: str, cwd: str, *args: str, timeout: int = 3600) -> str:
    r = subprocess.run([evoef, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return r.stdout


def _total(text: str):
    m = TOTAL.search(text)
    return float(m.group(1)) if m else None


def do_complex(job):
    evoef, pdb_dir, cid, rows, runs = job
    pdb = cid.split("_")[0]
    split = ",".join(cid.split("_")[1:])
    out, fails = [], 0
    work = tempfile.mkdtemp(prefix=f"evoef_{pdb}_")
    try:
        shutil.copy(os.path.join(pdb_dir, pdb + ".pdb"), os.path.join(work, pdb + ".pdb"))
        _run(evoef, work, "--command=RepairStructure", f"--pdb={pdb}.pdb")
        rep = f"{pdb}_Repair.pdb"
        if not os.path.exists(os.path.join(work, rep)):
            return out, len(rows)
        bind0 = _total(_run(evoef, work, "--command=ComputeBinding", f"--split={split}", f"--pdb={rep}"))
        stab0 = _total(_run(evoef, work, "--command=ComputeStability", f"--pdb={rep}"))
        if bind0 is None or stab0 is None:
            return out, len(rows)
        # chunk so one failure or a huge complex does not lose everything
        for i0 in range(0, len(rows), 40):
            chunk = rows[i0:i0 + 40]
            with open(os.path.join(work, "m.txt"), "w") as f:
                for r in chunk:
                    f.write(f"{r['wt']}{r['chain']}{r['pos']}{r['aa']};\n")
            for old in os.listdir(work):
                if "_Model_" in old:
                    os.remove(os.path.join(work, old))
            _run(evoef, work, "--command=BuildMutant", f"--pdb={rep}", "--mutant_file=m.txt",
                 f"--num_of_runs={runs}", timeout=7200)
            for k, r in enumerate(chunk, 1):
                base = f"{pdb}_Repair_Model_{k:04d}"
                if not os.path.exists(os.path.join(work, base + ".pdb")):
                    fails += 1
                    continue
                b = _total(_run(evoef, work, "--command=ComputeBinding", f"--split={split}", f"--pdb={base}.pdb"))
                s = _total(_run(evoef, work, "--command=ComputeStability", f"--pdb={base}.pdb"))
                bw = _total(_run(evoef, work, "--command=ComputeBinding", f"--split={split}", f"--pdb={base}_WT.pdb")) \
                    if os.path.exists(os.path.join(work, base + "_WT.pdb")) else None
                if b is None or s is None:
                    fails += 1
                    continue
                key = dict(pdb=pdb, chain=r["chain"], mut=r["mut"])
                out.append(("evoef_bind", key, -(b - bind0)))
                out.append(("evoef_stab", key, -(s - stab0)))
                if bw is not None:
                    out.append(("evoef_bind_wtref", key, -(b - bw)))
    except Exception as e:  # keep going; coverage is reported by the evaluator
        print(f"  {cid}: {type(e).__name__}: {e}", flush=True)
        fails += len(rows)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out, fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--pdbs", required=True)
    ap.add_argument("--evoef", required=True, help="path to the EvoEF binary built from source")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--strata", default="antibody,protease,other,tcr")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--runs", type=int, default=5, help="rotamer optimisation runs (EvoEF default 10)")
    ap.add_argument("--limit-complexes", type=int, default=0)
    a = ap.parse_args()

    strata = set(a.strata.split(","))
    by = collections.OrderedDict()
    for l in open(a.mutations):
        if l.strip():
            r = json.loads(l)
            if r["stratum"] in strata:
                by.setdefault(r["cid"], []).append(r)
    cids = list(by)
    if a.limit_complexes:
        cids = cids[: a.limit_complexes]
    # biggest jobs first for load balance
    cids.sort(key=lambda c: -len(by[c]))
    files = {n: open(f"{a.out_prefix}_{n}.jsonl", "w") for n in ("evoef_bind", "evoef_bind_wtref", "evoef_stab")}
    jobs = [(os.path.abspath(a.evoef), a.pdbs, c, by[c], a.runs) for c in cids]
    tot_fail = 0
    with mp.Pool(a.workers) as pool:
        for i, (res, fails) in enumerate(pool.imap_unordered(do_complex, jobs), 1):
            tot_fail += fails
            for name, key, score in res:
                files[name].write(json.dumps(dict(key, score=score)) + "\n")
            for f in files.values():
                f.flush()
            print(f"[{i}/{len(jobs)}] done, failed so far: {tot_fail}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
