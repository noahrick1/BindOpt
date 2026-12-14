#!/bin/bash
# Idempotent pilot pool manager. Submits only the SHORTFALL between the desired
# pool size and what is already queued/running, so it is safe to call every
# round. This is the citizenship knob: keep N modest so you don't hog the
# shared cluster or tank your fair-share priority.
#
# Usage:  submit_pilots.sh <gpu|cpu> <desired_count>
#
# Optional: BL_SBATCH_ARGS="--partition=... --gres=..." adds sbatch options that override the
# #SBATCH defaults in slurm/pilot_<kind>.sbatch (the orchestrator sets it from
# sites.<site>.sbatch_args.<kind> in the config).
set -euo pipefail

KIND="${1:?gpu or cpu}"
WANT="${2:?desired pool size}"
REPO="${BL_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
export BL_REPO="$REPO"

JOBNAME="bl-${KIND}"
SBATCH="${REPO}/slurm/pilot_${KIND}.sbatch"

# how many of ours are already pending/running?
HAVE=$(squeue -h -u "$USER" -n "$JOBNAME" -t PENDING,RUNNING 2>/dev/null | wc -l | tr -d ' ')
NEED=$(( WANT - HAVE ))

if (( NEED <= 0 )); then
  echo "[$KIND] pool ok: have ${HAVE}/${WANT}"
  exit 0
fi

echo "[$KIND] topping up: have ${HAVE}, submitting ${NEED}"
for ((i=0; i<NEED; i++)); do
  # shellcheck disable=SC2086  -- word splitting of the extra options is intended
  sbatch ${BL_SBATCH_ARGS:-} "$SBATCH" >/dev/null
done
