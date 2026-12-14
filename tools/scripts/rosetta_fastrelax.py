#!/usr/bin/env python3
"""Rosetta FastRelax with Cα constraints for WT complex preparation.

Runs FastRelax on an input complex PDB and writes a minimized output PDB.
Cα coordinate constraints (0.5 Å standard deviation) keep the backbone close
to the input while allowing side-chain and local backbone relaxation.  This
is the field-standard preparation step before FoldX ΔΔG calculations and
inverse-folding scoring.

Usage:
  python rosetta_fastrelax.py --input complex.pdb --output complex_relaxed.pdb

The output is suitable for use as:
  - Input to all inverse-folding scorers (ESM-IF, ProteinMPNN)
  - Input to FoldX BuildModel / AnalyseComplex
  - Input to ThermoMPNN (as WT reference)
"""
import argparse
import os
import sys


def _canonicalize_pdb(src: str, dst: str) -> None:
    """Rewrite a PDB to Rosetta-compatible form.
    - Rename CHARMM histidine variants (HSD/HSE/HSP) → HIS
    - Strip all hydrogen atoms — Rosetta rebuilds them with standard naming,
      avoiding CHARMM-style HD11/HG12/HT1 etc. that cause fill_missing_atoms errors
    - Keep only ATOM, HETATM, TER, END, and header records
    """
    _res_fix = {
        "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",   # CHARMM
        "HID": "HIS", "HIE": "HIS", "HIP": "HIS",   # Amber/GROMACS
    }
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                # Skip hydrogen atoms entirely (Rosetta adds them back)
                atom_name = line[12:16].strip()
                if atom_name.startswith("H") or atom_name.startswith("1H") \
                        or atom_name.startswith("2H") or atom_name.startswith("3H"):
                    continue
                # Fix CHARMM histidine naming
                res = line[17:20].strip()
                if res in _res_fix:
                    line = line[:17] + _res_fix[res].ljust(3) + line[20:]
            fout.write(line)


def relax(input_pdb: str, output_pdb: str, nrepeats: int = 5,
          trajectory_dir: str | None = None) -> None:
    import pyrosetta
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.scoring import get_score_function
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.constraint_generator import (
        AddConstraints,
        CoordinateConstraintGenerator,
    )

    pyrosetta.init(
        "-mute all "
        "-ex1 -ex2aro "                   # expanded rotamer library
        "-use_input_sc "                  # keep input side-chains as starting point
        "-ignore_unrecognized_res true "  # skip HETATM / non-standard residues
        "-ignore_zero_occupancy false"
    )

    import tempfile, os as _os
    tmp_pdb = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    tmp_pdb.close()
    _canonicalize_pdb(input_pdb, tmp_pdb.name)
    pose = pyrosetta.pose_from_pdb(tmp_pdb.name)
    _os.unlink(tmp_pdb.name)

    # Cα coordinate constraints: keep backbone near input geometry while
    # allowing side chains and local loops to relax freely.
    cg = CoordinateConstraintGenerator()
    cg.set_sd(0.5)       # 0.5 Å std dev — moderate restraint, standard for this use case
    cg.set_ca_only(True) # constrain Cα atoms only
    ac = AddConstraints()
    ac.add_generator(cg)
    ac.apply(pose)

    sfxn = get_score_function()
    sfxn.set_weight(
        pyrosetta.rosetta.core.scoring.ScoreType.coordinate_constraint, 1.0
    )

    mm = MoveMap()
    mm.set_bb(True)
    mm.set_chi(True)
    mm.set_jump(True)

    if trajectory_dir:
        import os as _os
        _os.makedirs(trajectory_dir, exist_ok=True)
        # Run one repeat at a time so we can checkpoint after each cycle
        fr = FastRelax(sfxn, 1)
        fr.set_movemap(mm)
        for i in range(1, nrepeats + 1):
            fr.apply(pose)
            score = sfxn(pose)
            frame = _os.path.join(trajectory_dir, f"frame_{i:02d}.pdb")
            pose.dump_pdb(frame)
            print(f"Cycle {i}/{nrepeats}  score={score:.2f}  -> {frame}", flush=True)
    else:
        fr = FastRelax(sfxn, nrepeats)
        fr.set_movemap(mm)
        fr.apply(pose)

    pose.dump_pdb(output_pdb)
    print(f"Relaxed structure written to {output_pdb}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True, help="Input complex PDB")
    parser.add_argument("--output",  required=True, help="Output relaxed PDB")
    parser.add_argument("--nrepeats", type=int, default=5,
                        help="FastRelax cycles (default 5; 1 for quick test)")
    parser.add_argument("--trajectory_dir", default=None,
                        help="Write frame_01.pdb … frame_N.pdb here after each cycle")
    args = parser.parse_args()
    relax(args.input, args.output, args.nrepeats, args.trajectory_dir)


if __name__ == "__main__":
    main()
