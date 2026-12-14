#!/usr/bin/env python3
"""Persistent Rosetta window-relax server.

Loads PyRosetta once, then reads JSON relax requests from stdin and writes
results to stdout. Eliminates the per-call PyRosetta init overhead (~10-30s)
that dominated phase2 per-variant wall time.

Protocol:
  stdin  (one JSON per line):
    {"input": "/path/mutant.pdb", "output": "/path/relaxed.pdb",
     "muts": "A1V,G2L", "chain": "F", "radius": 8.0, "nrepeats": 3}
  stdout (one value per line):
    "OK /path/to/relaxed.pdb"  on success
    "ERROR: <message>"         on failure

Start via models.py _ensure_rosetta_server(); do not invoke directly.
"""
import sys
import json
import os
import tempfile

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

print("READY", flush=True)

_RES_FIX = {
    "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",   # CHARMM
    "HID": "HIS", "HIE": "HIS", "HIP": "HIS",   # Amber/GROMACS
}


def _canonicalize_pdb(src: str, dst: str) -> None:
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                atom_name = line[12:16].strip()
                if (atom_name.startswith("H") or atom_name.startswith("1H")
                        or atom_name.startswith("2H") or atom_name.startswith("3H")):
                    continue
                res = line[17:20].strip()
                if res in _RES_FIX:
                    line = line[:17] + _RES_FIX[res].ljust(3) + line[20:]
            fout.write(line)


def _relax(input_pdb: str, output_pdb: str, muts: list,
           chain: str, radius: float, nrepeats: int) -> None:
    tmp = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    tmp.close()
    try:
        _canonicalize_pdb(input_pdb, tmp.name)
        pose = pyrosetta.pose_from_pdb(tmp.name)
    finally:
        os.unlink(tmp.name)

    pdb_info = pose.pdb_info()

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

    mm = MoveMap()
    if not mobile_residues:
        mm.set_bb(True)
        mm.set_chi(True)
        mm.set_jump(True)
    else:
        idx_str = ",".join(str(r) for r in sorted(mobile_residues))
        center_sel = ResidueIndexSelector(idx_str)
        mobile_sel = NeighborhoodResidueSelector(center_sel, radius, True)
        mobile_vec = mobile_sel.apply(pose)
        mm.set_bb(False)
        mm.set_chi(False)
        mm.set_jump(False)
        for i in range(1, pose.size() + 1):
            if mobile_vec[i]:
                mm.set_bb(i, True)
                mm.set_chi(i, True)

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


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        input_pdb  = req["input"]
        output_pdb = req["output"]
        muts       = [m.strip() for m in (req.get("muts") or "").split(",") if m.strip()]
        chain      = req.get("chain", "F")
        radius     = float(req.get("radius", 8.0))
        nrepeats   = int(req.get("nrepeats", 3))

        os.makedirs(os.path.dirname(output_pdb), exist_ok=True)
        _relax(input_pdb, output_pdb, muts, chain, radius, nrepeats)
        print(f"OK {output_pdb}", flush=True)
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
