#!/bin/bash
# SMOKE TEST. Run inside the `bindopt` env (conda activate bindopt) on a cluster login node.
# Part 1 probes the environment (non-fatal -- just reports what it finds).
# Part 2 runs the orchestration loop in MOCK mode (no GPU, no weights) and
# checks that the leaderboard fills. If part 2 passes, your plumbing works and
# only the real-tool wiring remains.

set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export BL_REPO="$REPO"
echo "=== repo: $REPO ==="

echo
echo "--- 1. cluster probes (informational) ---"
echo "[partitions / gres / walltime]"
sinfo -o "%P %G %l %D" 2>/dev/null || echo "  (sinfo unavailable -- not on the cluster?)"
echo "[conda env]"; echo "  ${CONDA_DEFAULT_ENV:-<none active>} (expected: bindopt; create with: conda env create -f environment.yml)"
echo "[python + pyyaml]"; python -c "import sys,yaml; print(' python', sys.version.split()[0], 'pyyaml ok')" \
  || echo "  pyyaml missing: pip install pyyaml"
echo "[outbound internet from login node]"
curl -sS -m 8 -o /dev/null -w "  github.com -> HTTP %{http_code}\n" https://github.com \
  || echo "  no outbound internet -- run pipeline/fetch_weights.py on a node with internet"
echo "[home quota]"; (quota -s 2>/dev/null || df -h "$HOME" 2>/dev/null) | sed 's/^/  /'
echo "[nested sbatch allowed? check policy] -- ask support if the orchestrator may run as a job"

echo
echo "--- 2. mock end-to-end loop ---"
SMOKE="$(mktemp -d)/binderloop"
TMPCFG="$(mktemp).yaml"
cp "$REPO/examples/egfr_scfv/campaign.yaml" "$TMPCFG"
# force a small fast run
python - "$TMPCFG" "$SMOKE" <<'PY'
import sys, yaml, pathlib
cfg = yaml.safe_load(open(sys.argv[1]))
cfg["paths"]["work_dir"] = sys.argv[2]
cfg["round_budget"] = 8
yaml.safe_dump(cfg, open(sys.argv[1], "w"))
PY

python "$REPO/pipeline/orchestrator.py" --config "$TMPCFG" --mock --rounds 3 --local-workers 4
echo
if [[ -s "$SMOKE/leaderboard.csv" ]]; then
  echo "PASS: leaderboard produced:"
  if command -v column >/dev/null; then column -t -s, "$SMOKE/leaderboard.csv" | head -n 8
  else head -n 8 "$SMOKE/leaderboard.csv"; fi
  echo
  echo "Next: python pipeline/fetch_weights.py (install check + weights), set the partition/gres"
  echo "in slurm/*.sbatch, then BL_REPO=\$PWD sbatch slurm/orchestrator.sbatch."
else
  echo "FAIL: no leaderboard at $SMOKE/leaderboard.csv -- check the log above."
  exit 1
fi

echo
echo "--- 3. hardened self-test (T-TEST0): the loop must not silently no-op ---"
# Asserts per-round fan-out == budget, growth, score variety, and that the
# filter fires -- the things a "leaderboard non-empty" check would miss.
python "$REPO/pipeline/selftest.py" || { echo "FAIL: hardened self-test failed (see above)."; exit 1; }
