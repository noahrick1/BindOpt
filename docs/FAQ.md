# FAQ

Install and error messages are in [INSTALL.md](INSTALL.md#troubleshooting). This page answers the
"what do I do with it" questions.

## What do I get out of a campaign?
A **shortlist** of variants of your antibody (mutation lists and full sequences), each with the signals
behind its score. Run `./bindopt report` and open `report.md`; the folder
[`examples/egfr_scfv/sample_report/`](../examples/egfr_scfv/sample_report/) shows what it looks like.

## Can I trust the order of the list?
No. The scorers enrich a shortlist well above random picking, but none of them reliably orders variants that
are all good binders, and the weighted composite did not beat ESM-IF alone on public benchmark data (see
[BENCHMARK.md](BENCHMARK.md)). Scores are comparable only inside one campaign and are not predicted KDs.

## How many designs should I test?
Test the **suggested slate** in `report.md` (about 12 designs with different mutation sets) rather than only the
top few: near-identical sequences fail together. Include the parent as a control, and measure more designs if
your assay allows it.

## How far from the parent may the designs drift?
`constraints.min_mutations` and `constraints.max_mutations` in your campaign config (the defaults are 5 and 15).
`constraints.allow_framework` / `allow_cdr` choose which regions may change, and `bindopt init` already excludes
the scFv linker.

## Do I need a GPU? FoldX? PyRosetta?
- **GPU:** yes for real campaigns (one NVIDIA GPU is enough; tested on an A100 40 GB). No GPU is needed for
  `./bindopt demo --mock` and `python pipeline/selftest.py`, which use fake scores to show the loop.
- **FoldX:** optional and licensed. Without it, `ddg_bind` and `ddg_stab_foldx` are absent and the score uses
  the other signals (`report.md` says so).
- **PyRosetta:** optional, only for relaxing the input complex and the optional backbone relaxation.

## How long does it take and how much space does it need?
The conda environment is about 7.5 GB and the model weights about 9 GB. The shipped demo (about 200 proposed and
145 fully scored variants) takes about an hour on one A100. A real campaign runs thousands of variants per round
and is limited by `round_budget` and the GPUs you give it.

## Which antibodies work?
Anything with a complex PDB of the antibody bound to its target: a single-chain scFv, or a Fab (give the heavy
chain with `--antibody-chain` and the light chain with `--light-chain` to `bindopt init`). Check what `init`
detected (VH length, linker) before running.

## What is "mock mode"?
`--mock` replaces every model with a seeded random number so the whole loop runs in seconds with no GPU and no
weights. The results are fake and are labelled as such in the report. It exists to check the plumbing, and
`pipeline/selftest.py` uses it as the regression gate.

## Can I use the results commercially?
BindOpt's code is MIT, but some tools it runs are not: **AbNatiV and the AntiBERTa2 weights are
non-commercial**, FoldX and PyRosetta need their own licences, and the ESM weight terms were not verified. See
[THIRD_PARTY.md](../THIRD_PARTY.md) before any commercial use.

## Can I change the weights or steer a running campaign?
Yes. Edit `<work_dir>/control/priorities.yaml` (objective weights, `explore_fraction`) and it takes effect at the
next scheduling cycle; drop a `.pdb` or `.fasta` into `control/seeds/` to inject a variant;
`./bindopt pause | resume | stop` control the run. The weights were set on one antibody-antigen system, so check
them on your own measured data if you have any (`pipeline/calibrate.py`).

## Something failed. Where do I look?
`./bindopt status` shows counts and recent log lines, `<work_dir>/orchestrator.log` is the orchestrator's log and
`<work_dir>/logs/worker_*.log` the workers' (local scheduler). `./bindopt doctor` repeats the install, config and
scheduler checks. If you open an issue, include the `doctor` output.

## How do I cite it?
See [`CITATION.cff`](../CITATION.cff) (GitHub shows a "Cite this repository" button), and cite the tools behind the
signals you used; the list is in [THIRD_PARTY.md](../THIRD_PARTY.md).
