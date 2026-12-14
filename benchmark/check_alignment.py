#!/usr/bin/env python3
"""List mutations whose position the ProteinMPNN parser numbers differently from SKEMPI.

The pipeline's ProteinMPNN script maps "position k" to the k-th non-gap residue of
ProteinMPNN's own parse. If that parse drops or gaps residues differently from the
structure file, the mutation lands on the wrong residue and the score is silently wrong
(0.6 % of SKEMPI mutations). Writes them to --out so evaluate.py can --exclude them.

  python benchmark/check_alignment.py --mutations M.jsonl --pdbs <dir> --out exclude_mpnn.jsonl
"""
import argparse, json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skempi_prep import chain_seqs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--pdbs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.mutations) if l.strip()]
    tmp = tempfile.mkdtemp(prefix="mpnnparse_")
    os.makedirs(tmp + "/in")
    for p in sorted({r["pdb"] for r in rows}):
        os.symlink(os.path.abspath(f"{a.pdbs}/{p}.pdb"), f"{tmp}/in/{p}.pdb")
    mpnn = os.environ.get("BL_PROTEINMPNN_DIR") or os.path.join(HERE, "..", "tools", "ProteinMPNN")
    subprocess.run([sys.executable, f"{mpnn}/helper_scripts/parse_multiple_chains.py",
                    f"--input_path={tmp}/in", f"--output_path={tmp}/parsed.jsonl"], check=True, capture_output=True)
    parsed = {}
    for l in open(tmp + "/parsed.jsonl"):
        r = json.loads(l)
        parsed[r["name"]] = {k.split("seq_chain_")[1]: v for k, v in r.items() if k.startswith("seq_chain_")}
    n = 0
    with open(a.out, "w") as f:
        for r in rows:
            s = parsed.get(r["pdb"], {}).get(r["chain"])
            ng = [c for c in s if c != "-"] if s else []
            if not s or r["pos"] > len(ng) or ng[r["pos"] - 1] != r["wt"]:
                f.write(json.dumps(dict(pdb=r["pdb"], chain=r["chain"], mut=r["mut"])) + "\n")
                n += 1
    print(f"{n} of {len(rows)} mutations are misnumbered by the ProteinMPNN parser -> {a.out}")


if __name__ == "__main__":
    main()
