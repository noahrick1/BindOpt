#!/bin/bash
# GPU pilot. Drains propose + phase1/phase2 work-units before exiting near walltime.
# Submit several of these; the orchestrator tops up the pool each round.
# Scheduler settings below (partition, gres, time, mem) are those of the cluster this pipeline was developed on; override them through `sites.<site>` in the config.
# Adapt them for your cluster, either by editing the #SBATCH lines or without touching this file via
# `sites.<site>.sbatch_args.<gpu|cpu>` in the campaign config (extra `sbatch` options; they override
# these defaults), e.g.  sbatch_args: {gpu: "--partition=gpu --gres=gpu:a100:1"}.

#SBATCH --job-name=bl-gpu
#SBATCH --partition=qblg.p
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=%x-%j.out

set -euo pipefail
REPO="${BL_REPO:?set BL_REPO to the repo path}"

# Conda environment — use absolute path to avoid conda activate resolution issues.
# BL_PYTHON can override; the default resolves the env under $HOME/.conda/envs, which must be
# visible from the compute nodes (shared home); otherwise set BL_PYTHON to the env's python.
_DEFAULT_PYTHON="${HOME}/.conda/envs/${BL_CONDA_ENV:-bindopt}/bin/python"
export LD_LIBRARY_PATH="$(dirname $(dirname $_DEFAULT_PYTHON))/lib:${LD_LIBRARY_PATH:-}"

# Compute nodes may be air-gapped: use cached weights (pre-fetch with pipeline/fetch_weights.py)
export BL_OFFLINE=1

# Pass the SLURM end time so the worker drains gracefully before being killed.
END=$(scontrol show job "$SLURM_JOB_ID" -o | grep -oP 'EndTime=\K[^ ]+' || true)
DEADLINE=$(date -d "$END" +%s 2>/dev/null || echo "")

cd "$REPO"
# Core-image mode (sites.<site>.container): the orchestrator exports BL_WORKER_PREFIX, a shell-quoted
# "<apptainer|singularity> exec ... <image>"; the worker then runs from the image's own python.
# SLURM's GPU assignment is handed over explicitly because the runtime cleans the environment.
if [ -n "${BL_WORKER_PREFIX:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
  fi
  eval "RUN=($BL_WORKER_PREFIX python)"
  echo "Using core image: ${RUN[*]}"
else
  PYTHON="${BL_PYTHON:-${_DEFAULT_PYTHON}}"
  echo "Using python: $PYTHON"
  RUN=("$PYTHON")
fi
"${RUN[@]}" pipeline/worker.py --role gpu ${BL_CONFIG:+--config "$BL_CONFIG"} ${DEADLINE:+--deadline "$DEADLINE"}
