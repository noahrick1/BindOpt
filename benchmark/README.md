# Benchmarks

Scripts that test the pipeline's scorers on **public measured data**. They answer two questions:

1. **Tool level** — does a scorer rank single mutations of a binder in the right order? (SKEMPI 2.0)
2. **Pipeline level** — if the pipeline had to pick a slate of N designs from variants someone
   already measured, how many of them are really among the best? (AbBiBench replay)

None of this is a lab test. The tools may have seen these structures in training, and a replay
can only choose among variants that were already measured. Treat the numbers as an optimistic
upper bound and compare them with the trivial baselines (BLOSUM62, fewer mutations, random).

Run everything from the repo root with the `bindopt` environment active. The scripts use the
pipeline's own entrypoints in `tools/scripts/`, so a benchmark number describes the code that
a campaign really runs. Data and outputs are **not** in the repo: every script takes its
input and output folders as arguments (`--help` lists them).

## 1. Tool level: SKEMPI 2.0

| Script | What it does |
|---|---|
| `skempi_prep.py` | Downloads SKEMPI 2.0, checks every mutation's wild-type residue against the structure, maps mutations to the pipeline's position convention, writes one JSONL with a stratum per complex (antibody, protease, TCR, other). |
| `score_esmif.py`, `score_pipeline_scripts.py` | Score the mutations with ESM-IF, ProteinMPNN (complex and complex-minus-alone), ThermoMPNN, ESM-2 and StaB-ddG, using the same scripts as the pipeline. |
| `score_evoef.py` | EvoEF1 (MIT licence) binding and stability energies, as an open alternative to FoldX. |
| `baselines.py` | BLOSUM62 and side-chain volume change. Every real scorer has to beat these. |
| `check_alignment.py` | Lists mutations that the ProteinMPNN parser would place on a different residue than SKEMPI does. |
| `evaluate.py` | Per-complex Spearman and bootstrap confidence intervals by stratum (antibody, protease, TCR, other), also with alanine scans excluded. Complexes are the unit of replication, not mutations. |
| `import_published_scores.py` | Converts a published SKEMPI prediction table (for example GearBind's, which also holds FoldX and Flex ddG columns) into score files for `evaluate.py`. |
| `additivity.py` | Do measured single-mutation effects add up in multi-mutants? Measured data only, no model. It tests the assumption behind `add_wt` and behind designs with many mutations. |

## 2. Pipeline level: AbBiBench replay

| Script | What it does |
|---|---|
| `abbibench_prep.py` | Turns AbBiBench assays into `<replay>/<assay>/{variants.jsonl, parent.json}`. Keeps one mutated chain and caps each assay at 3000 variants. |
| `replay_score.py` | Scores each assay's variants with the pipeline's batch scripts (ESM-IF, ProteinMPNN, ThermoMPNN, ESM-2, StaB-ddG, `add_wt`). Resumable: a scorer whose output file exists is skipped. |
| `replay_score_lm.py` | AntiBERTa2 and AbNatiV on a 400-variant subset per assay (whole-pool rank correlation only). |
| `replay.py` | The harness. For each selector (a single scorer, the pipeline composite, baselines, extra score files) it takes the top N and reports hit rate, enrichment over random, percentile of the best pick, top-10 recovery, diversity and Spearman. Assays of the same antibody form a group; groups are averaged and confidence intervals are bootstrapped over groups. `--paired A,B` gives the paired difference. |

Two assays (`1mlc`, `1mlc_LC`) are excluded by default because their score direction looks
inverted; `--include-uncertain` puts them back.

## 3. Boltz-2 co-folding (optional, needs the container runner)

`boltz_prep.py` (inputs and MSAs, needs internet) → `boltz_run.py` (GPU, offline, through
`pipeline/containers.py`) → `boltz_eval.py` (contact recovery, ipTM, ipSAE against the
experimental complex). `boltz_mut_prep.py` and `boltz_mut_eval.py` repeat this for mutants and
ask whether the confidence scores drop for mutations that really weaken binding.
`boltz_msa.py` runs inside the Boltz container. Setup: `docs/INSTALL.md`.

## Reading the results

Every confidence interval is a bootstrap over complexes or groups, not over variants. If the
interval of "scorer minus baseline" includes zero, the benchmark does not show that the scorer
is better. A short summary of the findings and their limits is in `docs/BENCHMARK.md`.
