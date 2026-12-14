#!/usr/bin/env python3
"""Input structure preparation — gap detection and filling.

Compares the ATOM-record sequence of a PDB chain against a reference FASTA
and reports or fills missing residues before a campaign starts.

Usage (standalone):
    python pipeline/prep_structure.py \\
        --pdb campaigns/my_ab/complex.pdb \\
        --fasta campaigns/my_ab/antibody.fasta \\
        --chain H \\
        --out campaigns/my_ab/complex_complete.pdb

Usage (from pipeline):
    from pipeline.prep_structure import check_gaps, prep_input_structure

Gap filling requires PDBFixer (OpenMM ecosystem).
Available in BindCraft conda env:  conda activate BindCraft
Install: ships in environment.yml (bindopt env)

If PDBFixer is not available, the script reports gaps and exits non-zero —
it never silently passes an incomplete structure to downstream scoring.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# Three-letter → one-letter amino acid map (stdlib, no Biopython needed)
# ---------------------------------------------------------------------------
_AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M",  # common non-standard
    # Histidine protonation variants (CHARMM/GROMACS/Amber naming)
    "HSD": "H", "HSE": "H", "HSP": "H",   # CHARMM
    "HID": "H", "HIE": "H", "HIP": "H",   # Amber/GROMACS
    # Other common modified residues
    "CSO": "C", "CSS": "C", "CSD": "C",   # oxidised Cys
    "TPO": "T", "SEP": "S", "PTR": "Y",   # phosphorylated
    "MLY": "K", "M3L": "K",               # methylated Lys
}


def _read_fasta(path: str) -> str:
    """Return concatenated sequence from the first record in a FASTA file."""
    seq = []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if seq:
                    break  # stop after first record
                continue
            seq.append(line.strip().upper())
    return "".join(seq)


def _atom_residues(pdb_path: str, chain: str) -> list[tuple[int, str, str]]:
    """Return [(resseq, icode, one_letter)] for each unique residue in chain.

    Uses only CA atoms to avoid duplicates from multi-atom residues.
    """
    seen: set = set()
    residues: list[tuple[int, str, str]] = []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain:
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            resseq = int(line[22:26])
            icode = line[26].strip()
            resname = line[17:20].strip()
            key = (resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            aa = _AA3.get(resname, "X")
            residues.append((resseq, icode, aa))
    return sorted(residues, key=lambda r: (r[0], r[1]))


def check_gaps(pdb_path: str, chain: str, ref_fasta: str) -> dict:
    """Compare PDB ATOM sequence to reference FASTA.

    Returns a dict with:
      pdb_seq      — sequence extracted from ATOM records
      ref_seq      — reference FASTA sequence
      pdb_resnums  — list of (resseq, icode) tuples present in PDB
      missing      — list of (index_in_ref, expected_aa) for absent residues
      length_match — True when len(pdb_seq) + len(missing) == len(ref_seq)

    The alignment strategy is simple and assumes the PDB sequence is a
    contiguous subsequence of the reference (i.e. only terminal or internal
    deletions, no insertions relative to reference).  For structures with
    insertion codes or non-standard numbering, verify the output manually.
    """
    residues = _atom_residues(pdb_path, chain)
    if not residues:
        raise ValueError(f"No CA atoms found for chain {chain!r} in {pdb_path}")

    pdb_seq = "".join(r[2] for r in residues)
    ref_seq = _read_fasta(ref_fasta)

    # Find missing positions by aligning pdb_seq into ref_seq via LCS-style scan.
    # 'X' in the PDB sequence (unknown/non-standard residue) is treated as a
    # wildcard match against any reference amino acid — it means the residue IS
    # present in the structure, just with a non-standard name (e.g. HSD vs HIS).
    missing: list[tuple[int, str]] = []
    pi = 0  # pointer into pdb_seq
    for ri, aa in enumerate(ref_seq):
        if pi < len(pdb_seq) and (pdb_seq[pi] == aa or pdb_seq[pi] == "X"):
            pi += 1
        else:
            missing.append((ri, aa))

    return {
        "pdb_seq": pdb_seq,
        "ref_seq": ref_seq,
        "pdb_resnums": [(r[0], r[1]) for r in residues],
        "missing": missing,
        "length_match": len(pdb_seq) + len(missing) == len(ref_seq),
    }


# ---------------------------------------------------------------------------
# PDBFixer-based gap filling (requires external env)
# ---------------------------------------------------------------------------

_FIXER_SCRIPT = """\
import sys
from pdbfixer import PDBFixer
from openmm.app import PDBFile

pdb_in, chain_id, ref_seq, pdb_out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

fixer = PDBFixer(filename=pdb_in)

# Tell PDBFixer the expected sequence for this chain so it knows what's missing
from pdbfixer.pdbfixer import Sequence
chains = list(fixer.topology.chains())
target_chain = next((c for c in chains if c.id == chain_id), None)
if target_chain is None:
    sys.exit(f"Chain {chain_id!r} not found in {pdb_in}")

# Override SEQRES with our reference sequence
fixer.sequences = []
three = {v: k for k, v in {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
}.items()}
residue_names = [three[aa] for aa in ref_seq if aa in three]
for chain in chains:
    if chain.id == chain_id:
        fixer.sequences.append(Sequence(chain_id, residue_names))
    else:
        fixer.sequences.append(Sequence(
            chain.id,
            [r.name for r in chain.residues()],
        ))

fixer.findMissingResidues()
fixer.findMissingAtoms()
fixer.addMissingAtoms()

with open(pdb_out, 'w') as f:
    PDBFile.writeFile(fixer.topology, fixer.positions, f)
print(f"Written: {pdb_out}")
"""


def fill_gaps(
    pdb_path: str,
    chain: str,
    ref_fasta: str,
    out_path: str,
    pdbfixer_python: str | None = None,
) -> str:
    """Fill missing residues using PDBFixer.

    pdbfixer_python: path to a Python interpreter with pdbfixer+openmm installed.
    If None, tries the current interpreter, then looks in the BindCraft conda env.

    Returns out_path on success; raises RuntimeError on failure.
    """
    ref_seq = _read_fasta(ref_fasta)

    # Locate a working PDBFixer interpreter
    candidates = []
    if pdbfixer_python:
        candidates.append(pdbfixer_python)
    candidates.append(sys.executable)
    # Fallbacks: any other conda env that ships PDBFixer
    for envname in ("pdbfixer", "openmm", "BindCraft"):
        for base in [os.path.expanduser("~/.conda/envs"), "/opt/conda/envs"]:
            p = os.path.join(base, envname, "bin", "python")
            if os.path.exists(p):
                candidates.append(p)

    python_exe: str | None = None
    for cand in candidates:
        try:
            r = subprocess.run([cand, "-c", "import pdbfixer"], capture_output=True)
            if r.returncode == 0:
                python_exe = cand
                break
        except FileNotFoundError:
            continue

    if python_exe is None:
        raise RuntimeError(
            "PDBFixer not found. It ships in the bindopt env: conda env update -f environment.yml\n"
            "Or activate the BindCraft environment before running."
        )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        tf.write(_FIXER_SCRIPT)
        script_path = tf.name

    try:
        result = subprocess.run(
            [python_exe, script_path, pdb_path, chain, ref_seq, out_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"PDBFixer failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
            )
        print(result.stdout.strip())
    finally:
        os.unlink(script_path)

    return out_path


# ---------------------------------------------------------------------------
# High-level entry point — called from orchestrator before first propose round
# ---------------------------------------------------------------------------

def prep_input_structure(cfg: dict, force: bool = False) -> str:
    """Check the campaign's complex PDB for gaps and fill them if needed.

    Returns the path to the (possibly gap-filled) structure that should be
    used as complex_pdb for the rest of the campaign.

    Writes a sidecar JSON at <out_path>.gaps.json with the gap report so the
    result is cached and not recomputed on every orchestrator start.
    """
    from pipeline import common  # avoid circular import at module level

    pdb_path = cfg["target"]["complex_pdb"]
    chain = cfg["parent"]["heavy_chain"]
    ref_fasta = cfg["parent"].get("scfv_fasta")

    if not ref_fasta or not os.path.exists(ref_fasta):
        print(f"[prep_structure] No reference FASTA configured — skipping gap check.")
        return pdb_path

    stem, ext = os.path.splitext(pdb_path)
    out_path = stem + "_complete" + ext
    gap_report_path = out_path + ".gaps.json"

    # Return cached result if already done
    if not force and os.path.exists(out_path) and os.path.exists(gap_report_path):
        with open(gap_report_path) as f:
            report = json.load(f)
        n = len(report.get("missing", []))
        print(f"[prep_structure] Using cached complete structure ({n} gaps filled): {out_path}")
        return out_path

    print(f"[prep_structure] Checking {pdb_path} chain {chain} vs {ref_fasta} …")
    report = check_gaps(pdb_path, chain, ref_fasta)
    missing = report["missing"]

    with open(gap_report_path, "w") as f:
        json.dump(report, f, indent=2)

    if not missing:
        print(f"[prep_structure] No gaps found — structure is complete.")
        return pdb_path

    print(f"[prep_structure] {len(missing)} missing residue(s): "
          + ", ".join(f"{aa}@ref[{i}]" for i, aa in missing))

    print(f"[prep_structure] Filling gaps with PDBFixer → {out_path}")
    fill_gaps(pdb_path, chain, ref_fasta, out_path)
    print(f"[prep_structure] Done. Use {out_path} as complex_pdb.")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main():
    parser = argparse.ArgumentParser(
        description="Detect and fill missing residues in an input PDB before a BindOpt campaign."
    )
    parser.add_argument("--pdb", required=True, help="Input PDB (may have gaps)")
    parser.add_argument("--fasta", required=True, help="Reference FASTA (complete sequence)")
    parser.add_argument("--chain", required=True, help="PDB chain to check (e.g. H or F)")
    parser.add_argument("--out", default=None, help="Output PDB path (default: <pdb>_complete.pdb)")
    parser.add_argument("--check-only", action="store_true",
                        help="Report gaps but do not attempt to fill them")
    parser.add_argument("--pdbfixer-python", default=None,
                        help="Path to Python interpreter with pdbfixer installed")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if cached output exists")
    args = parser.parse_args()

    report = check_gaps(args.pdb, args.chain, args.fasta)
    missing = report["missing"]

    print(f"PDB sequence  ({len(report['pdb_seq'])} aa): {report['pdb_seq'][:80]}{'…' if len(report['pdb_seq']) > 80 else ''}")
    print(f"Ref sequence  ({len(report['ref_seq'])} aa): {report['ref_seq'][:80]}{'…' if len(report['ref_seq']) > 80 else ''}")
    print(f"Length match: {report['length_match']}")

    if not missing:
        print("No gaps detected — structure is complete.")
        sys.exit(0)

    print(f"\n{len(missing)} missing residue(s):")
    for i, aa in missing:
        print(f"  ref index {i}: {aa}")

    if args.check_only:
        sys.exit(1)

    out_path = args.out or (os.path.splitext(args.pdb)[0] + "_complete.pdb")
    fill_gaps(args.pdb, args.chain, args.fasta, out_path, args.pdbfixer_python)
    sys.exit(0)


if __name__ == "__main__":
    _main()
