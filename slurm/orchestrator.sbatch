#!/bin/bash
# Orchestrator for the BindOpt affinity-maturation campaign.
# Runs on a CPU node (no compute — just task scheduling + sbatch calls).
# Submit once per campaign:
#
#   BL_REPO=$PWD sbatch slurm/orchestrator.sbatch
#
# Monitor:
#   tail -f <work_dir>/orchestrator.log      (work_dir = paths.work_dir in the config)
#   squeue -u $USER
#
# Scheduler settings below (partition, gres, time, mem) are those of the cluster this pipeline was developed on; override them through `sites.<site>` in the config.
# Adapt the partition below for your cluster.

#SBATCH --job-name=bl-orch
#SBATCH --partition=mpcs.p
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
REPO="${BL_REPO:?set BL_REPO to the repo root, e.g.: BL_REPO=\$PWD sbatch slurm/orchestrator.sbatch}"

_DEFAULT_PYTHON="${HOME}/.conda/envs/${BL_CONDA_ENV:-bindopt}/bin/python"
PYTHON="${BL_PYTHON:-${_DEFAULT_PYTHON}}"

echo "=== orchestrator job ${SLURM_JOB_ID} start $(date) ==="
echo "    repo:   $REPO"
echo "    python: $PYTHON"
echo "    config: ${BL_CONFIG:-examples/egfr_scfv/campaign.yaml}"

cd "$REPO"
"$PYTHON" pipeline/orchestrator.py \
    --config "${BL_CONFIG:-examples/egfr_scfv/campaign.yaml}" \
    ${BL_ROUNDS:+--rounds "$BL_ROUNDS"}

echo "=== orchestrator job ${SLURM_JOB_ID} end $(date) ==="
