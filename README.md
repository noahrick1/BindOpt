# BindOpt — antibody affinity maturation

[![selftest](https://github.com/noahrick1/BindOpt/actions/workflows/selftest.yml/badge.svg)](https://github.com/noahrick1/BindOpt/actions/workflows/selftest.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](environment.yml)

Takes an existing antibody (scFv or Fab) bound to its target and proposes a **diverse shortlist of improved
variants to test in the lab**. ESM-IF deep-mutational scanning finds the beneficial single mutations,
combinations of them are sampled, and an ensemble of inverse-folding (ESM-IF, ProteinMPNN, StaB-ddG),
physics-based (FoldX, optional) and language-model scorers scores the result. It runs unattended on a
**SLURM cluster or on a single GPU machine**, and any antibody + target complex PDB works as input.

| You get | You do not get |
|---|---|
| mutation lists and full sequences of candidate variants, with the signals behind each score | a validated ranking or a predicted KD: the order inside the shortlist is not reliable |
| a suggested slate of about 12 designs with different mutation sets | a lab result: BindOpt has been tested on public measured data only |
| a one-command workflow: `init`, `doctor`, `run`, `status`, `report` | a tool that runs without a GPU: real campaigns need one NVIDIA GPU (`--mock` fakes the models to try the loop) |

> **Status:** *optimize* mode is implemented; a complete worked campaign (an EGFR-binding scFv vs.
> EGFR domain III) ships in [`examples/egfr_scfv/`](examples/egfr_scfv/). *De novo* binder design
> (RFdiffusion → ProteinMPNN → the same scorer) is planned.

![BindOpt pipeline: propose, phase 1, phase 2, score, driven by the orchestrator](docs/figures/fig1_pipeline_architecture.png)

## Quickstart

```bash
git clone --recurse-submodules https://github.com/noahrick1/BindOpt.git && cd BindOpt
conda env create -f environment.yml && conda activate bindopt   # one env runs everything
python pipeline/fetch_weights.py                                 # once, needs internet (~9 GB of weights)

./bindopt doctor                                                 # is everything installed?
./bindopt demo --scheduler local                                 # small real campaign (see below)
```

**No conda?** Use the container image instead: `./bindopt pull --core`, `./bindopt weights --container`,
then add `--container` to `doctor`, `demo` and `run` ([docs/INSTALL.md](docs/INSTALL.md)).

Your own antibody:

```bash
./bindopt init --pdb my_complex.pdb --antibody-chain H --antigen-chain A --name my_ab
./bindopt run --config campaigns/my_ab/campaign.yaml --scheduler local     # omit --scheduler on SLURM
./bindopt status        # progress, pilots, best designs        (any time, any terminal)
./bindopt report        # top_designs.csv + designs.fasta in <work_dir>/report/
./bindopt stop          # finish running tasks, then exit
```

`init` reads the PDB, finds the VH domain and the scFv linker and writes a validated config; `run` checks
the config against your files before it creates anything or submits a job. **Full walkthrough:
[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).**

No GPU yet? `./bindopt demo --mock` and `python pipeline/selftest.py` run the whole loop with fake
scores using only Python + PyYAML (clone with `--recurse-submodules`; the config check wants the StaB-ddG checkpoint).

## Sample output

`./bindopt report` writes `report.md` (a run summary, warnings, a suggested slate with different mutation
sets, the top designs), `top_designs.csv` and `designs.fasta`. An example from a real demo run is in
[`examples/egfr_scfv/sample_report/`](examples/egfr_scfv/sample_report/); how to read it is in the [FAQ](docs/FAQ.md).

## Where it runs

| | |
|---|---|
| **SLURM** (default) | the orchestrator submits GPU/CPU pilot jobs (`slurm/pilot_*.sbatch`); partition names, GRES and walltime are overridable from the config (`sites.<site>.sbatch_args`) |
| **One machine** | `--scheduler local` (or `sites.<site>.scheduler: local`): worker subprocesses, one per GPU (`gpus: [0, 1]`), no scheduler needed |

FoldX (licensed) is optional: without `sites.<site>.foldx_binary` / `$BL_FOLDX_BINARY` the two FoldX
signals are absent and the score renormalizes over the rest. Install details and troubleshooting:
[docs/INSTALL.md](docs/INSTALL.md).

## How it works

A design moves through four stages, all driven by one orchestrator:

1. **propose** (GPU): ESM-IF scans every position, then beneficial singles are combined into candidates
2. **phase 1** (cheap): sequence-liability rules and plausibility rank the candidates into a pool
3. **phase 2** (GPU): the best-ranked candidates get the full ensemble: ESM-IF and ProteinMPNN complex
   likelihoods, FoldX ΔΔG, StaB-ddG binding ΔΔG, ThermoMPNN stability, AbNatiV nativeness, ESM-2
4. **score** (CPU): a weighted multi-objective composite writes the results table (`leaderboard.csv`), an
   enriched shortlist for the lab, not a validated ranking

The best designs seed new rounds (extension and crossover), which jump the queue. The principle behind
the scoring: *inverse folding is the best affinity signal available; antibody language models only judge
plausibility; never rely on a single proxy.* Details: [docs/PIPELINE.md](docs/PIPELINE.md) · model roles:
[docs/PIPELINE.md §12](docs/PIPELINE.md#12-models-and-roles) · [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Steering a running campaign

`bindopt pause | resume | stop`, and everything under `<work_dir>/control/` takes effect at the next
scheduling cycle without a restart: edit `priorities.yaml` to reweight objectives or change
`explore_fraction`; drop a `.pdb`/`.fasta` into `control/seeds/` to inject a variant. Designs orphaned by
a failed task are detected and re-queued automatically (`<work_dir>/stuck_report.json`;
`python pipeline/stuck.py --db <work_dir>/state/taskdb.sqlite` to inspect).

## Repository layout

```
bindopt                     the CLI (shim for pipeline/bindopt.py; run it from anywhere)
pipeline/                   the pipeline; scripts also work on their own, run from the repo root
  orchestrator.py worker.py taskdb.py   loop brain, pilot worker, SQLite queue + leaderboard
  stages.py models.py scoring.py selection.py   the four stages, model layer, composite score
  config_check.py           config validation      fetch_weights.py verify_real.py   install checks
  selftest.py smoke_test.sh the mock regression gate (must stay green)
tools/                      model entrypoint scripts + submodules ProteinMPNN, ThermoMPNN, StaB-ddG
benchmark/                  tests of the scorers and the pipeline on public measured data (see its README)
docker/                     Dockerfile of the core image + a rootless SIF build script
config/example.yaml         annotated config template for a new campaign
examples/egfr_scfv/         a complete worked campaign: inputs, full + demo configs, measured KDs, walkthrough
campaigns/                  your own campaigns, written by `bindopt init` (git-ignored)
slurm/                      SLURM job templates          control/   live-control template
docs/                       GETTING_STARTED, INSTALL, FAQ, PIPELINE, METHODOLOGY, BENCHMARK, DEVELOPMENT
tests/                      pytest wrapper of the selftest, check_links.py (link checker used by CI)
CLAUDE.md                   short pointer for coding agents (the developer guide is docs/DEVELOPMENT.md)
```

## Documentation

[Getting started](docs/GETTING_STARTED.md) · [Install](docs/INSTALL.md) · [FAQ](docs/FAQ.md) · [Methodology](docs/METHODOLOGY.md) ·
[Pipeline details](docs/PIPELINE.md) · [Benchmarks](docs/BENCHMARK.md) · [Development](docs/DEVELOPMENT.md) ·
[Third-party licences](THIRD_PARTY.md) · [Changelog](CHANGELOG.md)

## Validation and limitations

BindOpt has been tested on public measured data only; it has not been validated by new lab experiments
here. On the public AbBiBench benchmark ([github.com/MSBMI-SAFE/AbBiBench](https://github.com/MSBMI-SAFE/AbBiBench)),
the structure-based scorers enrich a shortlist well above random picking, but no scorer reliably orders
variants that are all good binders, and the weighted composite did not beat ESM-IF alone. Read the output
as a **shortlist of diverse candidates to test**, not a ranking, and use measured data on your own
antibody to check the signals before trusting a campaign. How to reproduce the test, what it showed and
its limits: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Licence and third-party components

BindOpt's code is [MIT](LICENSE). It runs other tools with their own licences; **AbNatiV and the AntiBERTa2
weights are non-commercial**, FoldX and PyRosetta are licensed software that you supply yourself, and the
ESM weight terms are unverified. See [THIRD_PARTY.md](THIRD_PARTY.md) before any commercial use.

## Acknowledgements

BindOpt grew out of a team effort at a protein-design competition; the contributions of the original team
members are gratefully acknowledged. It builds on ESM-IF, ESM-2, ProteinMPNN, ThermoMPNN, StaB-ddG, AbNatiV,
AntiBERTa2, FoldX and the public SKEMPI and AbBiBench benchmarks, and the example data come from the public
EGFR design competition of Adaptyv Bio (ODbL).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): `python pipeline/selftest.py` must pass (CI runs it), a missing
signal is absent and never a fake value, and no cluster-specific paths in code. PBS/LSF support is
welcome. Citation: [CITATION.cff](CITATION.cff). The scoring design is grounded in the **AbBiBench**
benchmark (arXiv 2506.04235), which found structure-conditioned inverse folding (ESM-IF, ProteinMPNN)
better than antibody language models for affinity ranking.
