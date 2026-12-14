"""Make a PDB safe for backbone-based models (ESM-IF).

ESM-IF's structure loader fails with a KeyError on non-standard residues such as
SEP (phosphoserine), CGU (gamma-carboxyglutamate), M3L (trimethyl-lysine) or HIC. These
residues are written as HETATM. Found by the SKEMPI benchmark: 8 complexes (133 mutations)
could not be loaded at all.

`sanitized(path)` returns `path` unchanged when nothing needs fixing, otherwise the path
of a cleaned copy in which
  * each known modified residue is renamed to its standard parent amino acid and written as ATOM
    (the models only read the backbone, so the extra side-chain atoms are harmless), and
  * every other HETATM record (water, ligands, ions) is dropped.
Residue numbering and chain ids are never changed, so mutation positions stay valid.
Pure stdlib.
"""
from __future__ import annotations
import hashlib
import os
import tempfile

# modified residue -> standard parent
MODIFIED = {
    "MSE": "MET", "FME": "MET",
    "SEP": "SER", "TPO": "THR", "PTR": "TYR", "TYS": "TYR",
    "CGU": "GLU", "PCA": "GLN",
    "M3L": "LYS", "MLY": "LYS", "MLZ": "LYS", "ALY": "LYS", "KCX": "LYS", "LLP": "LYS",
    "HIC": "HIS", "NEP": "HIS",
    "CSO": "CYS", "CSD": "CYS", "OCS": "CYS", "SMC": "CYS", "CME": "CYS", "CSS": "CYS",
    "HYP": "PRO",
}


def needs_cleaning(path: str) -> bool:
    for line in open(path):
        if line.startswith("HETATM"):
            return True
    return False


def clean_lines(lines):
    """Yield cleaned PDB lines (see module docstring)."""
    for line in lines:
        if line.startswith("HETATM"):
            res = line[17:20].strip()
            parent = MODIFIED.get(res)
            if parent is None:
                continue  # water, ligand, ion, unknown modified residue: drop
            line = "ATOM  " + line[6:17] + f"{parent:>3s}" + line[20:]
        yield line


def sanitized(path: str, out_dir: str | None = None) -> str:
    """Path of a PDB that ESM-IF can load (the input itself when it has no HETATM records)."""
    if not needs_cleaning(path):
        return path
    out_dir = out_dir or tempfile.gettempdir()
    tag = hashlib.md5(os.path.abspath(path).encode()).hexdigest()[:10]
    dst = os.path.join(out_dir, f"clean_{tag}_{os.path.basename(path)}")
    with open(path) as src, open(dst, "w") as f:
        f.writelines(clean_lines(src))
    return dst
