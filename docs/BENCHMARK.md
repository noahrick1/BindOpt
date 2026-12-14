# Benchmarking BindOpt

BindOpt does not ship benchmark numbers of its own. The public benchmark for this task is
**AbBiBench** ([github.com/MSBMI-SAFE/AbBiBench](https://github.com/MSBMI-SAFE/AbBiBench),
[arXiv 2506.04235](https://arxiv.org/abs/2506.04235)): measured binding data for many variants of
real antibodies. Use it, and its published results, to judge the scorers. This page says how to run
the same test on this pipeline's own scorers, and what to expect from it.

## What the test asks

> If the pipeline had to pick a slate of N variants from a pool someone already measured, how many
> of them are really among the best?

The replay (`benchmark/replay.py`) scores every variant of an AbBiBench assay without looking at the
measured values, takes the top N of each scorer, and counts how many fall in the measured top 10 %
(random picking gives 10 %). It reports hit rate, enrichment over random, the percentile of the best
pick, and slate diversity. Every confidence interval is a bootstrap over groups of related assays, not
over variants, and a difference counts only if its interval excludes zero.

## How to run it

```bash
python benchmark/abbibench_prep.py --data <abbibench dir> --out <replay dir> [--cap 3000]
python benchmark/replay_score.py   --replay <replay dir> --scorers esmif,proteinmpnn,thermompnn,esm2,stabddg
python benchmark/replay.py         --replay <replay dir> --n 20,50,100 --md out.md [--paired composite,esmif]
```

`replay_score.py` runs the same entrypoints in `tools/scripts/` as a real campaign, so a result
describes the code that a campaign runs. A GPU is needed (about 1.5 h for 12 assays with all scorers).
Selectors: each single scorer, `rankavg3` (rank average of ESM-IF, ProteinMPNN and StaB-ddG),
`composite` (the pipeline's weighted score without StaB-ddG), `composite_stab` (with it), and the
baselines `blosum62`, `fewer_muts` and `random`. A tool-level test on SKEMPI 2.0 is described in
`benchmark/README.md`.

## What it showed

- The structure-based scorers (ESM-IF, ProteinMPNN, and the additive ESM-IF estimate `add_wt`) enrich a
  slate clearly above random picking, and clearly above BLOSUM62 and "fewest mutations".
- Antibody language models and ESM-2 pseudo-likelihood did not enrich above random on these pools;
  ThermoMPNN stability only slightly.
- The weighted composite did not beat ESM-IF alone. In the paired comparison it was slightly but
  significantly worse. Adding StaB-ddG to it changed nothing measurable.
- StaB-ddG was the strongest single scorer on SKEMPI complexes outside its training set, but on the
  AbBiBench replay it did not beat ESM-IF alone.
- Whole-pool correlation between score and measured binding is low for every scorer. **Use the output
  as an enriched, diverse shortlist to test in the lab, not as a ranking.** The order inside the
  shortlist is not reliable.

## Limits of this test

- Not a lab test. The replay chooses among variants that were already measured.
- The tools may have seen these complexes or data in training (StaB-ddG's training list includes the
  `1mlc` and `1n8z` complexes), so results are an optimistic bound.
- Few independent groups of antibodies (5), so intervals are wide and many differences are inconclusive.
- FoldX is not part of the replay (licensed binary). Pools differ: some are single mutants, others
  mixtures of up to 19 mutations.
- `1mlc` and `1mlc_LC` are excluded by default because their score direction looks inverted.
- The weights in `pipeline/scoring.py` were set on one antibody–antigen system (EGFR scFv), and the
  benchmark does not show that they transfer to others. Re-check them on your own data (below).

## Checking the pipeline on your own antibody

`examples/egfr_scfv/measured_kd/` holds the public measured affinities used by `pipeline/calibrate.py`.
If you have measured values for your own antibody (even 20-50 variants), run the scorers on them
before trusting a campaign: what matters is whether the signals enrich your binders, not their order.
