#!/usr/bin/env python3
"""Run Boltz-2 co-folding for every input from boltz_prep.py (GPU node, offline).

Each prediction goes through pipeline/containers.py, so the same code path the
pipeline will use. MSAs are already saved by boltz_prep.py, so no MSA server is needed.

  python benchmark/boltz_run.py --manifest <dir>/manifest.json --out-dir <dir>/out \
      --config <dir>/boltz_tool.yaml [--samples 3] [--cache ~/.boltz]
"""
from __future__ import annotations
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import containers  # noqa: E402
import yaml  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache", default=os.path.expanduser("~/.boltz"))
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--recycling", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    cfg.setdefault("paths", {})["work_dir"] = a.out_dir
    items = json.load(open(a.manifest))
    if a.limit:
        items = items[: a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    bad = 0
    for i, it in enumerate(items, 1):
        pred = os.path.join(a.out_dir, f"boltz_results_{it['name']}", "predictions", it["name"],
                            f"{it['name']}_model_0.pdb")
        if os.path.exists(pred):
            print(f"[{i}/{len(items)}] {it['name']} exists, skipped", flush=True)
            continue
        cmd = ["boltz", "predict", it["yaml"], "--cache", a.cache, "--out_dir", a.out_dir,
               "--devices", "1", "--accelerator", "gpu", "--num_workers", "0",
               "--diffusion_samples", str(a.samples), "--recycling_steps", str(a.recycling),
               "--write_full_pae", "--output_format", "pdb", "--override"]
        r = containers.run_tool(cfg, "boltz2", cmd, extra_binds=[a.cache, os.path.dirname(it["yaml"]),
                                                                 os.path.dirname(os.path.dirname(it["yaml"]))],
                                timeout=3600)
        ok = r.returncode == 0 and os.path.exists(pred)
        bad += not ok
        print(f"[{i}/{len(items)}] {it['name']} ({it['n_res']} res) {'ok' if ok else 'FAILED'} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if not ok:
            print((r.stderr or r.stdout)[-1200:], flush=True)
    print(f"done; failed={bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
