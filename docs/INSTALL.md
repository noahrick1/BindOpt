# BindOpt — Installation

Two ways to get the same environment. Pick one; both end with the same `./bindopt` commands.

| | **A. Container image** (recommended) | **B. conda** |
|---|---|---|
| You install | `apptainer` or `singularity` (or `docker` on one machine) and Python 3 + PyYAML | `conda`/`mamba` |
| Environment | one pulled image, identical everywhere | solved on your machine (`environment.yml`) |
| Needs a compiler / matching system libraries | no | usually no, but the node's `libstdc++` can matter |
| Pros | nothing to solve, nothing drifts, works the same on every node | no container runtime needed |

Both need the repo checkout with its three git submodules (ProteinMPNN, ThermoMPNN, StaB-ddG), the model weights
(~9 GB, once), and, optionally, a licensed **FoldX binary**. Additional tools (Boltz-2 and anything
new) run as their own container images through `pipeline/containers.py` in either route.

## A. Container image (recommended)

The image holds the whole `bindopt` environment and **nothing else**: not the code (your git checkout
is mounted into it, so a code change never needs a new image), not the weights (they stay in
`$BL_CACHE`), and not FoldX (licensed; you mount it). The CUDA runtime ships inside the PyTorch
wheels, so the host only needs an NVIDIA driver >= 525.

```bash
git clone --recurse-submodules https://github.com/noahrick1/BindOpt.git && cd BindOpt
pip install --user pyyaml                  # the host only runs the CLI and the orchestrator (no GPU libraries)

./bindopt pull --core                      # once, on a node WITH internet: the image (~4 GB download)
./bindopt weights --container              # once, same node: model weights (~9 GB) into $BL_CACHE
./bindopt doctor --container               # runs the install check inside the image
```

Then start campaigns with `--container`, or switch it on for good in the config:

```yaml
sites:
  default:
    container: true            # or an image / .sif path, or {image: ..., binds: [/extra/dir], env: {...}}
```

```bash
./bindopt run --config campaigns/my_ab/campaign.yaml --container --scheduler local   # one GPU machine
./bindopt run --config campaigns/my_ab/campaign.yaml --container                      # SLURM pilots
```

How it works: the orchestrator stays on the host (it only needs Python + PyYAML and must reach
`sbatch`). Every worker it starts is `<runtime> exec --nv <image> python pipeline/worker.py ...`, with
the repo, the work directory, the weights cache and every folder named in the config bound at the
same path inside. Compute nodes can stay offline (`BL_OFFLINE=1` is passed through). On SLURM the
runtime must be `apptainer` or `singularity`; docker is supported for `--scheduler local` only.

Details worth knowing:
* `--container IMAGE` (or `container: IMAGE`) takes `docker://registry/name:tag` or a path to a `.sif`.
  The image is cached under `$BL_CONTAINER_CACHE` (default `~/.cache/bindopt/containers`).
* FoldX: set `sites.<site>.foldx_binary` (or `$BL_FOLDX_BINARY`) as usual; its folder is bound automatically.
* Build it yourself: `docker build -f docker/Dockerfile -t bindopt .` (the CI workflow
  `.github/workflows/image.yml` publishes it to `ghcr.io/<owner>/bindopt` on every change of
  `environment.yml`). A published package starts out private: set it to public in the GitHub package
  settings so `bindopt pull` works without a login.

## B. conda

BindOpt needs **one conda environment** (`bindopt`), **three git submodules** (ProteinMPNN,
ThermoMPNN, StaB-ddG) and, optionally, a **FoldX binary**. The core models share that one environment.

```bash
git clone --recurse-submodules https://github.com/noahrick1/BindOpt.git
cd BindOpt

conda env create -f environment.yml      # creates env "bindopt" (~7.5 GB)
conda activate bindopt

python pipeline/fetch_weights.py         # once, on a node WITH internet: downloads weights + checks the install
python pipeline/selftest.py              # mock end-to-end regression gate -> SELFTEST PASS
python pipeline/verify_real.py           # optional: runs every real model once on a tiny input -> 8/8 checks passed
```

That is the whole install. Everything below is detail and troubleshooting (written for route B; with
the image, the conda env of §1 is already inside it).

## Requirements

| | |
|---|---|
| OS | Linux x86-64 (developed on a SLURM cluster; the mock mode runs anywhere with Python 3.10+) |
| Tools | `git` ≥ 2.13 (submodules), `conda` or `mamba` |
| Disk | ~7.5 GB for the env, ~9 GB for model weights (AbNatiV alone is ~5.6 GB; ESM ~2.2 GB, Hugging Face ~0.8 GB), ~0.3 GB for the three submodules |
| GPU | recommended for real campaigns (ESM-IF/ESM-2 scoring); not needed for mock mode, `selftest.py` or `verify_real.py` |
| Network | needed once, to fetch weights (`fetch_weights.py`); compute nodes can stay offline |
| Optional | FoldX 5 binary (licensed), PyRosetta (licensed) — see §3 and §5 |

---

## 1. What is in the environment

`environment.yml` provides everything the pipeline calls:

| Component | Used for |
|---|---|
| PyTorch 2.5.1 (cu124) + `fair-esm` + `biotite` + PyG (`torch-geometric/scatter/sparse/cluster`) | ESM-IF1 (DMS scan, complex LL) and ESM-2 pseudo-LL |
| `transformers==5.9.0` + `rjieba` | AntiBERTa2 plausibility (`plausibility`, phase1); newer transformers need torch ≥ 2.6 |
| `abnativ` + `hmmer` + `anarci` | AbNatiV VH nativeness (`ab_nativeness`); needs `hmmscan` and ANARCI numbering |
| `omegaconf`, `einops`, `biopython`, `scipy`, `pandas`, `tqdm` | ThermoMPNN, ProteinMPNN, StaB-ddG, structure helpers |
| `pdbfixer` + `openmm` | `pipeline/prep_structure.py` (fill missing residues) |
| `pyyaml` | the orchestrator itself (the only dependency of the mock mode) |

**Pinned on purpose:** `torch==2.5.1` (the PyG wheels and ThermoMPNN need a matching, pre-2.12 torch), `numpy==1.26.4` (biotite 0.40 for ESM-IF is compiled against numpy 1.x — pip would otherwise pull numpy 2 and ESM-IF fails to import), `transformers==5.9.0`, and the exact `fair-esm` GitHub commit the campaigns ran on (PyPI has no 2.0.1). Validated: these versions reproduce the old multi-env scores (ESM-IF and ThermoMPNN identical to 4 digits).

The same interpreter runs the orchestrator, the workers **and** every model subprocess
(`common.tool_python()` = `$BL_PYTHON` or the running `python`), so there is nothing to wire up.

**Other CUDA version?** Edit the two `cu124` URLs in `environment.yml` (PyTorch index and the
`data.pyg.org/whl/torch-2.5.0+cuXXX.html` find-links). **No GPU?** The mock mode and the CPU
signals work; ESM-IF/ESM-2 scoring is only practical on a GPU.

## 2. Submodules (ProteinMPNN, ThermoMPNN, StaB-ddG)

Cloned by `--recurse-submodules`; if you cloned without it:

```bash
git submodule update --init --recursive
```

All three ship their own weights (`tools/ProteinMPNN/vanilla_model_weights/`,
`tools/ThermoMPNN/models/thermoMPNN_default.pt`, `tools/StaB-ddG/model_ckpts/stabddg.pt`), so nothing else
to download. To use existing checkouts instead, set `BL_PROTEINMPNN_DIR` / `BL_THERMOMPNN_DIR` /
`BL_STABDDG_DIR`. StaB-ddG is on by default (`pipeline.use_stabddg: false` turns it off); `bindopt doctor` and
`config_check.py` then check that the checkpoint is present.

> ThermoMPNN note: never import `pytorch_lightning`/`TransferModelPL` (breaks on torch ≥ 2.12).
> `batch_thermompnn.py` loads `TransferModel` directly; the env pins torch 2.5.x anyway.

## 3. FoldX (optional, recommended)

FoldX 5 is licensed (free for academics: <https://foldxsuite.crg.eu/>) and cannot be bundled.
Point the config at the binary:

```yaml
sites:
  default:                       # any name; the first/`site:`-selected entry is used
    foldx_binary: /path/to/foldx_20XXXXXX
```

or `export BL_FOLDX_BINARY=/path/to/foldx_20XXXXXX` (preferred for a shared repo: the shipped
the shipped `examples/egfr_scfv/campaign.yaml` leaves `foldx_binary` empty so no personal path is committed; the config
value wins if both are set). Without FoldX the `ddg_bind` and
`ddg_stab_foldx` signals are simply absent and scoring renormalizes over what is left.

## 4. Model weights

`python pipeline/fetch_weights.py` downloads into `$BL_CACHE` (default `~/.cache`; torch hub under
`$BL_CACHE/torch`, Hugging Face under `$BL_CACHE/huggingface`):

* ESM-IF1 (`esm_if1_gvp4_t16_142M_UR50`, ~0.5 GB) and ESM-2 150M (`esm2_t30_150M_UR50D`)
* AntiBERTa2 (`alchemab/antiberta2`)
* AbNatiV models (~5.6 GB; AbNatiV stores these itself in `~/.abnativ`, not under `$BL_CACHE`)

Run it on a login node with internet. The SLURM pilots set `BL_OFFLINE=1`, so compute nodes
without internet work from the cache. `python pipeline/fetch_weights.py --check` verifies
without downloading.

## 5. PyRosetta (optional, separate)

Only needed to (a) relax a new input complex once (`slurm/relax_input.sbatch`) or (b) the
optional per-variant window relax (`pipeline.use_backbone_relax: true`). PyRosetta is
licence-gated and conflicts with the pinned stack, so it is the one thing that lives outside
the `bindopt` env:

```bash
conda create -n rosetta python=3.10 && conda activate rosetta
# install PyRosetta per https://www.pyrosetta.org/downloads
export BL_ROSETTA_PYTHON=$(which python)      # or leave at ~/.conda/envs/rosetta/bin/python
```

The EGFR example ships with its relaxed complex (`examples/egfr_scfv/complex_relaxed.pdb`).

## 6. SLURM

The `slurm/*.sbatch` templates call `~/.conda/envs/$BL_CONDA_ENV/bin/python` (default env name
`bindopt`; set `BL_PYTHON` to the env's interpreter if your envs do not live under `$HOME`).

**Cluster-specific scheduler settings** (partition, GRES, time, memory) are the only things tied to
one machine. The shipped values are those of the cluster the pipeline was developed on (`qblg.p`/`mpcg.p` GPU,
`mpcs.p` CPU); treat them as an example. Adapt them without editing the templates through the site block of your config; the
orchestrator passes these options to every pilot it submits (they override the `#SBATCH` lines):

```yaml
sites:
  default:
    max_gpu_pilots: 4
    max_cpu_pilots: 2
    sbatch_args:
      gpu: "--partition=gpu --gres=gpu:a100:1 --time=24:00:00"
      cpu: "--partition=cpu"
```

For the orchestrator job itself (`slurm/orchestrator.sbatch`) and the one-off relax job pass the
option on the command line: `sbatch --partition=<yours> slurm/orchestrator.sbatch`. Launch:

```bash
BL_REPO=$PWD sbatch slurm/orchestrator.sbatch          # or: tmux + python pipeline/orchestrator.py
tail -f <work_dir>/orchestrator.log                    # the orchestrator always logs here
```

### No SLURM: one GPU machine

Set `scheduler: local` in the site block of your config (or pass `--scheduler local` to `bindopt run` /
`orchestrator.py`) and the orchestrator starts the workers itself, as subprocesses of the same
interpreter. Nothing in `slurm/` is used.

```yaml
sites:
  default:
    scheduler: local
    gpus: [0]            # GPU indices to use; default: every GPU nvidia-smi sees
    max_gpu_pilots: 1    # optional cap on the number of GPUs used
```

- One `gpu` worker per GPU plus one `cpu` worker for scoring, as on SLURM (no GPU at all → a single slow CPU-only worker).
- Each worker is pinned with `CUDA_VISIBLE_DEVICES`; logs are `<work_dir>/logs/worker_*.log`.
- A worker that dies is restarted (at most 5 times); all workers stop when the orchestrator exits or
  receives `SIGTERM`. `bindopt run` detaches the orchestrator, so it survives logging out.
- Weights must already be cached (`fetch_weights.py`); set `BL_OFFLINE=1` on a machine without internet.
- Tested on one A100 40 GB (see [GETTING_STARTED.md](GETTING_STARTED.md) for the demo timing); smaller GPUs are untested.


### Example: a SLURM cluster

One layout that works (adapt names to your site):

- The orchestrator needs only Python + PyYAML and `sbatch`; run it on a login node inside `tmux` or `screen`
  (`tmux new -s bindopt`), not as a batch job that can be killed at its time limit.
- Install the conda env somewhere every partition sees (for example `~/.conda/envs/bindopt`, or a shared
  project directory) and keep `paths.work_dir` on shared scratch; compute nodes need no internet if you run
  `python pipeline/fetch_weights.py` once on a node that has it and let pilots run with `BL_OFFLINE=1`.
- Set partition, GRES, time and memory in the `sites.<site>` block of your config (a GPU partition for
  `gpu` pilots, a CPU partition for `cpu` pilots); they override the `#SBATCH` lines of the templates.
- Where `singularity`/`apptainer` is installed (often only on the login node), container tools and the core
  image can be started from there; without fakeroot, build images in CI or with
  `docker/build_sif_rootless.sh`.

## 7. Environment variables (all optional)

| Variable | Default | Meaning |
|---|---|---|
| `BL_PYTHON` | running interpreter | interpreter used for every model call |
| `BL_CONDA_ENV` | `bindopt` | env name the sbatch templates look for |
| `BL_CACHE` | `~/.cache` | weights cache root (`TORCH_HOME`, `HF_HOME` live below it) |
| `BL_OFFLINE` | unset | `1` = offline Hugging Face/transformers flags (set by the pilots) |
| `BL_FOLDX_BINARY` | unset | FoldX binary if not set in the config |
| `BL_PROTEINMPNN_DIR` / `BL_THERMOMPNN_DIR` | `tools/<tool>` | tool checkouts |
| `BL_SCRIPTS` | `tools/scripts` | model entrypoint scripts |
| `BL_ROSETTA_PYTHON` / `BL_BOLTZ_PYTHON` | `$BL_CONDA_ENVS/<name>/bin/python` | optional extras |

## 8. Verify

Three levels, cheapest first:

```bash
python pipeline/selftest.py              # mock loop + unit checks; needs only Python + PyYAML; must print SELFTEST PASS
python pipeline/fetch_weights.py --check # packages, tools and cached weights are all present (no downloads)
BL_OFFLINE=1 python pipeline/verify_real.py   # executes every model once on a tiny input (CPU ok, ~5 min)
```

`verify_real.py` goes through the same `models.*` / `stages._batch_*` calls a campaign uses
(AbNatiV, ESM-2, AntiBERTa2, ThermoMPNN, ProteinMPNN, ESM-IF, and StaB-ddG) and prints one PASS/FAIL line per
tool, so a broken dependency shows up here instead of hours into a SLURM campaign. FoldX is not
exercised; check it with `fetch_weights.py --check`. `bash pipeline/smoke_test.sh` additionally
probes the cluster (partitions, internet, quota) and runs a short mock campaign.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `PyYAML missing` | you are not in the `bindopt` env (`conda activate bindopt`) |
| `Pre-flight check failed: ProteinMPNN checkout missing` | `git submodule update --init --recursive` |
| AbNatiV returns nothing / `hmmscan not found` / `ImportError` from `get_antibodyVD_numbers` | `hmmer` or `anarci` missing from the env; run via the pipeline (it puts the env's `bin/` on `PATH`) or `conda install -c bioconda hmmer anarci` |
| `GLIBCXX_3.4.29 not found` when running a script by hand | `conda activate bindopt` first (the pipeline itself prepends the env's `lib/` to `LD_LIBRARY_PATH`) |
| `numpy.core.multiarray failed to import` (biotite) | numpy 2 got installed: `pip install numpy==1.26.4` |
| `transformers`: "PyTorch was not found" | transformers ≥ 5.10 with torch 2.5: `pip install transformers==5.9.0` |
| Model download fails on a compute node | run `fetch_weights.py` on a login node first; pilots use `BL_OFFLINE=1` |
| `SQLite database is locked` | keep `work_dir` on fast shared storage (GPFS/Lustre) |
| `No CA atoms found for chain X` | wrong chain id — check with `python pipeline/structure.py --pdb campaigns/my_ab/complex.pdb` |
| FoldX signals missing | set `foldx_binary` / `BL_FOLDX_BINARY` to an executable file |
| Workers exit immediately | queue empty — the orchestrator seeds it on its first round |
| `ModuleNotFoundError: numpy` when running a script by hand | wrong interpreter (e.g. the base conda `python`): `conda activate bindopt` |
| `verify_real.py` fails for one tool | the line shows the exception tail; run `python pipeline/fetch_weights.py` (missing weights) or see the matching row above |
| `conda env create` takes over an hour (stuck in "Executing transaction") | the env is ~7.5 GB of small files; on a slow home filesystem build it on fast scratch instead: `CONDA_PKGS_DIRS=<fast>/pkgs conda env create -f environment.yml -p <fast>/env` (about 25 min), then set `BL_PYTHON=<fast>/env/bin/python` for the orchestrator and pilots |
| Pilots run but never claim tasks (propose stays `queued`) | the pilot is reading another config. Pilots get the orchestrator's config via `BL_CONFIG` (set automatically since the fix to `keep_pilots`); with older checkouts export `BL_CONFIG=<abs path to your config>` before starting the orchestrator |
| Orchestrator logs "N design(s) stuck in phase2_queued" | a phase2 task failed; they are re-queued automatically (max 2 retries). Look for `task … failed` in the worker logs, or run `python pipeline/stuck.py --db <work_dir>/state/taskdb.sqlite` |
