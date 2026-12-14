# CLAUDE.md

Guide for coding agents working in this repository. The full developer guide is
[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md); read it (and `docs/PIPELINE.md`, `docs/INSTALL.md`) before changing code.

Essentials:
- Run every script from the repo root; modules import each other by bare name.
- `python pipeline/selftest.py` must print `SELFTEST PASS` (no GPU, only Python + PyYAML).
- A missing signal is absent (`None`), never a fake value.
- No cluster-specific paths in `pipeline/` or `tools/scripts/`; no benchmark numbers of our own in the docs
  (point to AbBiBench, see `docs/BENCHMARK.md`).
- Behaviour, model-role or scoring changes: update `docs/DEVELOPMENT.md`, `docs/PIPELINE.md` and `pipeline/README.md`.
