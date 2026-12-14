# Changelog

## 0.1.0 (2026-12-14)

First public release.

- Optimize mode: ESM-IF deep-mutational scan, combinatorial sampling, funnel of cheap (phase 1) and
  heavy (phase 2) scoring, refinement of the best designs, SLURM pilots or local workers, live control files.
- Scorers: ESM-IF and ProteinMPNN complex likelihoods, StaB-ddG binding ddG (default on), FoldX
  (optional, user-supplied binary), ThermoMPNN stability, AbNatiV nativeness, AntiBERTa2 plausibility, ESM-2.
- `bindopt` command line (`init`, `doctor`, `run`, `status`, `report`, `demo`), mock mode and a regression
  selftest that need neither GPU nor weights, core container image.
- Benchmarks on public data (SKEMPI 2.0, AbBiBench replay); see `docs/BENCHMARK.md` for what they show
  and their limits. The output is a shortlist to test, not a validated ranking.
- `bindopt report` writes `report.md` (run summary, warnings about absent signals and mock data, a suggested
  slate of about 12 designs with different mutation sets, the top 20), `top_designs.csv` and `designs.fasta`.
- `bindopt --version`; `docs/FAQ.md`, a docs index and a developer guide (`docs/DEVELOPMENT.md`).
- CI: selftest on Python 3.10 and 3.12, lint for real errors, Markdown link check.
