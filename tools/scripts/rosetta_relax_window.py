#!/usr/bin/env python3
"""Mobile-window Rosetta FastRelax around mutation sites.

Takes a FoldX BuildModel mutant PDB (antibody side chains repacked on parent
backbone) and relaxes only residues within `radius` Angstroms of any mutated
position. This captures local backbone shifts induced by mutations (~1–2 min)
without full-complex relax (~5 min).

The output is used as the structure for ESM-IF and ProteinMPNN rescoring in
phase2. Pass the output PDB with --mutations "" to the scorers — the mutant
sequence is already embedded in the PDB by FoldX.

Usage:
  python rosetta_relax_window.py \
    --input  mutant_complex.pdb \
    --output mutant_complex_relaxed.pdb \
    --muts   A1B,C2D,E3F \
    --chain  F \
    --radius 8.0 \
    --nrepeats 3
"""
import argparse
import os
import tempfile


def _canonicalize_pdb(src: str, dst: str) -> None:
    """Strip hydrogens and fix non-standard residue names for PyRosetta."""
    _res_fix = {
        "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",   # CHARMM
        "HID": "HIS", "HIE": "HIS", "HIP": "HIS",   # Amber/GROMACS
    }
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                atom_name = line[12:16].strip()
                if (atom_name.startswith("H") or atom_name.startswith("1H")
                        or atom_name.startswith("2H") or atom_name.startswith("3H")):
                    continue
                res = line[17:20].strip()
                if res in _res_fix:
                    line = line[:17] + _res_fix[res].ljust(3) + line[20:]
            fout.write(line)


def relax_window(input_pdb: str, output_pdb: str, muts: list,
                 chain: str, radius: float = 8.0, nrepeats: int = 3) -> None:
    import pyrosetta
    from pyrosetta.rosetta.core.select.residue_selector import (
        ResidueIndexSelector, NeighborhoodResidueSelector,
    )
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.scoring import get_score_function
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.constraint_generator import (
        AddConstraints, CoordinateConstraintGenerator,
    )

    pyrosetta.init(
        "-mute all "
        "-ex1 -ex2aro "
        "-use_input_sc "
        "-ignore_unrecognized_res true "
        "-ignore_zero_occupancy false"
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    tmp.close()
    try:
        _canonicalize_pdb(input_pdb, tmp.name)
        pose = pyrosetta.pose_from_pdb(tmp.name)
    finally:
        os.unlink(tmp.name)

    pdb_info = pose.pdb_info()

    # Convert mutation positions (1-indexed in chain) to Rosetta residue numbers
    mobile_residues = set()
    for mut in muts:
        if len(mut) < 3:
            continue
        try:
            pos_1indexed = int(mut[1:-1])
            rosetta_resnum = pdb_info.pdb2pose(chain, pos_1indexed)
            if rosetta_resnum > 0:
                mobile_residues.add(rosetta_resnum)
        except Exception:
            continue

    if not mobile_residues:
        print("Warning: no valid mutation positions found — running full relax", flush=True)
        mm = MoveMap()
        mm.set_bb(True)
        mm.set_chi(True)
        mm.set_jump(True)
    else:
        idx_str = ",".join(str(r) for r in sorted(mobile_residues))
        center_sel = ResidueIndexSelector(idx_str)
        mobile_sel = NeighborhoodResidueSelector(center_sel, radius, True)
        mobile_vec = mobile_sel.apply(pose)

        mm = MoveMap()
        mm.set_bb(False)
        mm.set_chi(False)
        mm.set_jump(False)
        for i in range(1, pose.size() + 1):
            if mobile_vec[i]:
                mm.set_bb(i, True)
                mm.set_chi(i, True)

    # Cα constraints on ALL residues to anchor the non-mobile context
    cg = CoordinateConstraintGenerator()
    cg.set_sd(0.5)
    cg.set_ca_only(True)
    ac = AddConstraints()
    ac.add_generator(cg)
    ac.apply(pose)

    sfxn = get_score_function()
    sfxn.set_weight(
        pyrosetta.rosetta.core.scoring.ScoreType.coordinate_constraint, 1.0
    )

    fr = FastRelax(sfxn, nrepeats)
    fr.set_movemap(mm)
    fr.apply(pose)

    pose.dump_pdb(output_pdb)
    print(f"Relaxed structure written to {output_pdb}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",     required=True, help="FoldX mutant complex PDB")
    parser.add_argument("--output",    required=True, help="Output relaxed PDB")
    parser.add_argument("--muts",      required=True, help="Comma-separated mutations (e.g. A1B,C2D)")
    parser.add_argument("--chain",     default="F",   help="Chain ID of mutated antibody chain")
    parser.add_argument("--radius",    type=float, default=8.0,
                        help="Neighbor radius in Angstroms (default 8.0)")
    parser.add_argument("--nrepeats",  type=int,   default=3,
                        help="FastRelax cycles (default 3 for window mode)")
    args = parser.parse_args()

    muts = [m.strip() for m in args.muts.split(",") if m.strip()]
    relax_window(args.input, args.output, muts, args.chain, args.radius, args.nrepeats)


if __name__ == "__main__":
    main()