#!/usr/bin/env python3
"""Real-mode install check: run every model once on a tiny input, through the same
pipeline functions a campaign uses. Complements `fetch_weights.py --check` (which only checks
that packages/weights exist) and `selftest.py` (mock mode): this one actually executes the tools.

  conda activate bindopt
  python pipeline/verify_real.py [--config examples/egfr_scfv/campaign.yaml]      # CPU is fine, ~5-8 min

Two synthetic double mutants of the parent (positions 5 and 15 -> Ala/Gly) are scored, so no
existing campaign data is needed. Exit status 0 only if every check passes. Weights must already
be cached (`python pipeline/fetch_weights.py`); FoldX is not exercised here.
"""
import argparse
import atexit
import json
import math
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import models  # noqa: E402
import stages  # noqa: E402


def _synthetic_variants(seq: str) -> list[dict]:
    """Two double mutants at fixed positions (WT residue -> A, or G if already A)."""
    out = []
    for vid, positions in (("verify_a", (5, 15)), ("verify_b", (8, 20))):
        muts = []
        for pos in positions:
            wt = seq[pos - 1]
            muts.append(f"{wt}{pos}{'G' if wt == 'A' else 'A'}")
        out.append({"id": vid, "muts": muts})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    a = ap.parse_args()

    cfg = common.load_config(a.config)
    cx = common.relaxed_complex_pdb(cfg)
    chain = cfg["parent"]["heavy_chain"]
    seq = models.read_chain_seq_from_pdb(cx, chain)
    vh = seq[: int(cfg["parent"].get("vh_length", len(seq)))]
    variants = _synthetic_variants(seq)
    print(f"python: {common.tool_python()}\ncomplex: {cx} (chain {chain}, {len(seq)} aa)")

    tmp = tempfile.mkdtemp(prefix="bindopt_verify_")
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    shard = os.path.join(tmp, "shard.jsonl")
    with open(shard, "w") as fh:
        for v in variants:
            fh.write(json.dumps({"id": v["id"], "muts": v["muts"],
                                 "seq": models.apply_mutations(seq, v["muts"])}) + "\n")

    results: dict[str, bool] = {}

    def run(name, fn):
        t0 = time.time()
        try:
            out = fn()
            ok = out is not None and out != {} and not (isinstance(out, float) and not math.isfinite(out))
            detail = str(out)[:110]
        except Exception as e:  # noqa: BLE001 -- report every failure, keep going
            ok, detail = False, f"{type(e).__name__}: {str(e)[-300:]}"
        results[name] = ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<34} {time.time() - t0:5.0f}s  {detail}", flush=True)

    run("preflight (tool checkouts, scripts)", lambda: models.preflight_check(cfg) or "ok")
    run("AbNatiV nativeness (+ hmmscan)", lambda: models.ab_nativeness(vh, cfg, mock=False))
    run("ESM-2 150M pseudo-LL", lambda: models.esm2_pll(vh[:40], cfg, mock=False))
    run("AntiBERTa2 plausibility", lambda: models.antibody_plausibility(vh[:30], cfg, mock=False))
    run("ThermoMPNN stability (batch)", lambda: {k: v for k, v in models.thermompnn_stability_batch(
        cx, variants, cfg, mock=False, chain=chain).items() if v is not None})
    if common.use_stabddg(cfg):
        run("StaB-ddG binding ddG (batch)", lambda: {k: v for k, v in models.stabddg_batch(
            cx, variants, cfg, mock=False, chain=chain).items() if v is not None})
    run("ProteinMPNN complex LL (batch)", lambda: stages._batch_proteinmpnn_scores(
        cfg, cx, chain, shard, os.path.join(tmp, "mpnn.jsonl"), n_passes=1))
    run("ESM-IF complex LL (batch)", lambda: stages._batch_esmif_scores(
        cfg, cx, chain, shard, os.path.join(tmp, "esmif.jsonl")))
    run("AbNatiV (batch)", lambda: models.batch_abnativ_scores(
        shard, os.path.join(tmp, "nat.jsonl"), cfg, mock=False))

    n_ok = sum(results.values())
    print(f"\n{n_ok}/{len(results)} checks passed" + ("" if n_ok == len(results) else
          "  -- see docs/INSTALL.md (Troubleshooting)"))
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
