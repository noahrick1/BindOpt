#!/usr/bin/env python3
"""Build MSAs with Boltz's own MSA-server client. Runs INSIDE the Boltz container.

  python3 boltz_msa.py --seqs seqs.json --out-dir msa/
seqs.json: {name: sequence}. Writes <out-dir>/<name>.a3m (unpaired, one per sequence).
Needs network access to the MSA server (default: the public ColabFold server).
"""
import argparse, json, os, sys, tempfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--host-url", default="https://api.colabfold.com")
    a = ap.parse_args()
    from boltz.data.msa.mmseqs2 import run_mmseqs2

    seqs = json.load(open(a.seqs))
    names = list(seqs)
    os.makedirs(a.out_dir, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="msa_", dir=a.out_dir)) / "q"
    msas = run_mmseqs2(list(seqs.values()), tmp, use_env=True, use_pairing=False, host_url=a.host_url)
    for n, m in zip(names, msas):
        text = m if isinstance(m, str) else "\n".join(m)
        Path(a.out_dir, n + ".a3m").write_text(text)
        print(f"{n}: {text.count('>')} sequences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
