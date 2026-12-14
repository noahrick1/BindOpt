#!/bin/bash
# One-time Rosetta FastRelax of the WT input complex.
# Run this BEFORE starting a campaign to produce a force-field-minimized
# starting structure for FoldX, ESM-IF, ProteinMPNN and ThermoMPNN.
#
# Usage:
#   BL_REPO=$PWD BL_INPUT=examples/egfr_scfv/complex.pdb sbatch slurm/relax_input.sbatch
#
# Output: {input_stem}_relaxed.pdb in the same directory as the input.
# The pipeline reads this automatically when present (set complex_pdb to the
# relaxed path, or let common.relaxed_complex_pdb() resolve it).

#SBATCH --job-name=bl-relax
#SBATCH --partition=mpcs.p
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
REPO="${BL_REPO:?set BL_REPO to the repo path}"
INPUT="${BL_INPUT:?set BL_INPUT to the complex PDB (relative to repo root)}"
NREPEATS="${BL_RELAX_REPEATS:-5}"

module load Miniforge3 2>/dev/null || true
# PyRosetta is the one optional extra that lives outside the bindopt env (licence-gated).
ROSETTA_PYTHON="${BL_ROSETTA_PYTHON:-${HOME}/.conda/envs/rosetta/bin/python}"
SCRIPT="$REPO/tools/scripts/rosetta_fastrelax.py"

INPUT_ABS="$REPO/$INPUT"
STEM="${INPUT_ABS%.pdb}"
OUTPUT="${STEM}_relaxed.pdb"

if [[ -f "$OUTPUT" ]]; then
  echo "Already exists: $OUTPUT — delete it to re-run."
  exit 0
fi

echo "FastRelax: $INPUT_ABS → $OUTPUT (${NREPEATS} repeats)"
"$ROSETTA_PYTHON" "$SCRIPT" \
  --input  "$INPUT_ABS" \
  --output "$OUTPUT" \
  --nrepeats "$NREPEATS"

echo "Done: $OUTPUT"
