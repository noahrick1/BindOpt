# Example: affinity maturation of an scFv against EGFR

A complete campaign you can run as is, and the reference for every config option. The antibody is a
single-chain scFv (VH + linker + VL, 241 aa, measured KD 9.94 nM); the target is EGFR (domain III is the epitope).
The pipeline was developed on this system.

## What is in this folder

| File | What it is |
|---|---|
| `complex.pdb` | The antibody-target complex as a structure: chain **F** = the scFv (241 residues), chain **A** = EGFR (613 residues) |
| `complex_relaxed.pdb` | The same complex after a Rosetta FastRelax (clash-free geometry; improves FoldX and the inverse-folding scores). Shipped ready-made, so **you do not need PyRosetta to run the example** |
| `antibody.fasta` | The full scFv sequence (241 aa; matches chain F residue for residue) |
| `antigen.fasta` | The EGFR domain III sequence (192 aa) |
| `campaign.yaml` | The full campaign config, every option annotated |
| `demo.yaml` | The same system as a small run (one round, ~145 designs): about 1 hour on one A100 |
| `measured_kd/` | Real measured affinities of 12 + 36 scFv variants, for checking the scorer (see below) |

## Run it

```bash
./bindopt doctor                          # is everything installed? (add --container if you use the image)
./bindopt demo --mock                     # seconds, no GPU: the whole loop with FAKE scores, to see the moving parts
./bindopt demo --scheduler local          # ~1 h on one GPU machine, real models
./bindopt demo                            # same on SLURM: the orchestrator submits GPU/CPU pilot jobs
```

While it runs, from any terminal: `./bindopt status`. When it ends: `./bindopt report`.

The full campaign (many rounds, thousands of designs) uses `campaign.yaml`:

```bash
./bindopt run --config examples/egfr_scfv/campaign.yaml --scheduler local     # omit --scheduler on SLURM
./bindopt status --config examples/egfr_scfv/campaign.yaml
./bindopt report --config examples/egfr_scfv/campaign.yaml
./bindopt stop   --config examples/egfr_scfv/campaign.yaml                    # finish running tasks, then exit
```

## What you get

Everything lands in the campaign's `work_dir` (`work_demo/` for the demo, `work_egfr_example/` for the
full config; both git-ignored):

| Path | Contents |
|---|---|
| `leaderboard.csv` | every scored design with its signals and composite score, best first |
| `report/report.md` | `bindopt report`: run summary, warnings (absent signals, mock data), a suggested slate of about 12 different designs, the top 20 |
| `report/top_designs.csv`, `report/designs.fasta` | the top designs with their mutations and signals, and their full sequences next to the parent |
| `orchestrator.log` | what the scheduler did, round by round (`tail -f` it) |
| `logs/` | one log per worker (local scheduler; SLURM pilots write `bl-*.out` in the submit directory) |
| `state/taskdb.sqlite` | the task queue and design table |
| `control/` | live steering: edit `priorities.yaml` to reweight objectives, drop a `.pdb`/`.fasta` into `seeds/` to inject a variant, `touch PAUSE` / `STOP` |

**What to expect.** The demo (`demo.yaml`) is a few small rounds and takes about an hour on one GPU; it
is meant to show the moving parts, not to find the best variants (the full `campaign.yaml` runs many more
rounds). Without a FoldX binary the FoldX signals are absent and the score renormalizes over the rest; the
report says so. An example report (made with `--mock`, so fake scores and real layout) is in [`sample_report/`](sample_report/).

Each design gets a weighted score over four axes (binding, expression, stability, developability);
see [`docs/PIPELINE.md`](../../docs/PIPELINE.md) §5. The scores are model predictions: **a high score is a
candidate to test, not a measured improvement.**

## How the config maps to your own antibody

`campaign.yaml` is annotated line by line. These are the entries that describe *your* system (everything
else can stay as it is):

| Entry | In this example | For your antibody |
|---|---|---|
| `parent.heavy_chain` | `F` (the scFv chain) | the chain to optimise: the scFv chain, or the VH chain of a Fab |
| `parent.light_chain` | `~` (none, it is an scFv) | the VL chain id for a Fab |
| `parent.vh_length` | `120` | residues in the VH (AbNatiV scores the VH only) |
| `parent.scfv_fasta` | `antibody.fasta` | the full antibody sequence |
| `target.complex_pdb` | `complex_relaxed.pdb` | your complex (relaxed if you can, see below) |
| `target.antigen_chain` | `A` | the target chain in your PDB |
| `target.antigen_fasta` | `antigen.fasta` | the target sequence |
| `constraints.min_mutations` / `max_mutations` | `5` / `15` | how many mutations a design may carry |
| `pipeline.propose.esmif_dms.exclude_positions` | the linker, residues 119-134 | positions that must not change (here the Gly-Ser linker) |

You rarely write these by hand: `./bindopt init --pdb your_complex.pdb --antibody-chain H --antigen-chain A --name my_ab`
reads your PDB, finds the VH domain and the linker, and writes a validated config to `campaigns/my_ab/`.
`bindopt run` then checks the config against your files before it creates anything or submits a job.

**Relaxing your own complex** (optional, needs PyRosetta): `BL_REPO=$PWD BL_INPUT=path/to/complex.pdb sbatch slurm/relax_input.sbatch`
writes `complex_relaxed.pdb` next to the input. Without it everything still runs, with slightly less accurate FoldX and
inverse-folding scores.

## Checking the scorer against measured affinities

[`measured_kd/`](measured_kd/) holds real KDs for 12 improved variants of this scFv and for 36 scFvs from other
designers (10 binders, 26 non-binders). To see how well the scorer agrees with the lab:

```bash
python pipeline/run_calibration.py --config examples/egfr_scfv/campaign.yaml    # GPU: scores the 48 sequences with ESM-IF + ProteinMPNN
```

It prints the rank correlation with the measured KD (can the scorer order the strong binders?) and the AUROC for
binder vs non-binder. `python pipeline/calibrate.py --scores <jsonl>` runs the fuller analysis (per-signal ablation) on a
file of ensemble scores, and `python pipeline/calibrate.py --self-check` verifies its statistics on synthetic data.
Read [`measured_kd/README.md`](measured_kd/README.md) first: these files are for validation only. On this scFv the
zero-shot scorer separates binders from non-binders well but ranks strong binders only weakly (see
[`../../docs/BENCHMARK.md`](../../docs/BENCHMARK.md)); expect that on your own system too.
