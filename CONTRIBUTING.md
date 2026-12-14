# Contributing to BindOpt

Thanks for helping. The pipeline is small on purpose; this page is everything you need to change it safely.

## Dev loop

```bash
conda env create -f environment.yml && conda activate bindopt   # or: pip install pyyaml  (mock mode only)
python pipeline/selftest.py          # the regression gate (no GPU, ~30 s) -- must print SELFTEST PASS
```

Run every pipeline script from the repo root (modules import each other by bare name). `bindopt` (the
CLI in the repo root) and `pipeline/selftest.py` are the two entry points worth knowing; the rest is in
[`pipeline/README.md`](pipeline/README.md).

CI (`.github/workflows/selftest.yml`) runs the selftest on every push and pull request.

## Rules that keep the pipeline honest

- **A missing signal is absent, never a fake value.** A model call that cannot run returns `None`;
  scoring renormalizes over what is present. A placeholder number silently contaminates the ensemble.
- **No cluster-specific paths** in `pipeline/` or `tools/scripts/` (selftest check U19 enforces it).
  Machine-specific settings go in the config (`sites:`) or `BL_*` environment variables.
- **Inverse folding = affinity; antibody LMs = plausibility only.** Do not rank on a single proxy.
- Every new behaviour gets a selftest check (`U<n>` in `pipeline/selftest.py`); mock the heavy parts.

## Adding a scoring signal

1. Implement the model call in `pipeline/models.py`; return `None` when unavailable.
2. Register it in `pipeline/scoring.py` under the right axis (`_affinity_wt`, `_expression`, `_stability`, `_developability`).
3. Add a unit check in `pipeline/selftest.py`, and a line in `pipeline/verify_real.py` if it needs a real model.
4. Document the model's role and the evidence for it in `docs/PIPELINE.md` §12 (Models and Roles).

## Docs

Changing stage behaviour, model roles, scoring or the refine/explore flow? Update `docs/DEVELOPMENT.md`,
`docs/PIPELINE.md` (stages, model roles, scoring) and `pipeline/README.md` in the same change.

## Pull requests

One topic per PR, selftest green, and say how you verified it (mock run, `verify_real`, a real campaign).
For real-mode changes include the `bindopt doctor` output and which scheduler (SLURM / local) you ran on.
