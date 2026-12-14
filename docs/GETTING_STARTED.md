# Getting started

From a fresh clone to a shortlist of designs for **your** antibody. Everything goes through one
command, `./bindopt` (it works from any directory; `./bindopt <command> --help` explains each one).

You need a complex PDB of your antibody bound to its target, and either a SLURM cluster or one
machine with an NVIDIA GPU (tested on an A100 40 GB; smaller GPUs are untested).

## 1. Install (once)

```bash
git clone --recurse-submodules https://github.com/noahrick1/BindOpt.git && cd BindOpt
conda env create -f environment.yml && conda activate bindopt   # ~25 min, ~7.5 GB
python pipeline/fetch_weights.py                                 # on a node with internet, ~9 GB
./bindopt doctor                                                 # everything required should say ok
```

`doctor` checks the packages, tool checkouts and cached weights, and (once you have a config) your
config and your scheduler. Details and troubleshooting: [INSTALL.md](INSTALL.md).

**Without conda**, install the environment as a container image instead (needs apptainer or singularity):

```bash
git clone --recurse-submodules https://github.com/noahrick1/BindOpt.git && cd BindOpt
./bindopt pull --core          # on a node with internet: the environment as one image
./bindopt weights --container  # on a node with internet, ~9 GB
./bindopt doctor --container
```

and add `--container` to `demo` and `run` (or set `sites.<site>.container: true` in the config). The
code stays your git checkout; only the environment is in the image.

## 2. Try the demo (optional, ~1 h)

A small real campaign on the example complex shipped in `examples/egfr_scfv/` (an example scFv vs EGFR domain III; see its README):

```bash
./bindopt demo --scheduler local     # one GPU machine: workers run on this machine
./bindopt demo                       # SLURM: the orchestrator submits GPU/CPU pilot jobs
./bindopt status                     # in another terminal, any time
```

It proposes ~200 variants, scores ~145 of them with every model, refines the best, and writes
`work_demo/leaderboard.csv`. No GPU at all? `./bindopt demo --mock` runs the whole loop with fake
scores in seconds, only to show the plumbing.

## 3. Run your own antibody

```bash
./bindopt init --pdb my_complex.pdb --antibody-chain H --antigen-chain A --name my_ab
./bindopt doctor --config campaigns/my_ab/campaign.yaml
./bindopt run --config campaigns/my_ab/campaign.yaml --scheduler local     # or omit for SLURM
```

`init` reads the PDB, extracts the antibody and antigen sequences, finds the VH domain (ANARCI) and
the scFv linker, and writes `campaigns/my_ab/campaign.yaml` (git-ignored) with the linker excluded from
mutation. It prints what it detected: **check it** (a Fab needs `--light-chain`; `--vh-length`
overrides the detection). Then open the config and adjust what matters:

| Setting | Why you might change it |
|---|---|
| `constraints.max_mutations` | how far from the parent the designs may drift (default 15) |
| `objectives.weights` | trade binding against expression / stability / developability |
| `sites.default.scheduler`, `gpus` | `local` to use this machine; `gpus: [0, 1]` to pick GPUs |
| `sites.default.foldx_binary` | optional licensed FoldX; without it `ddg_bind`/`ddg_stab_foldx` are absent and scoring uses the other signals |
| `round_budget` | variants proposed per round (the demo uses 200, a real campaign thousands) |

A relaxed complex gives better FoldX/ESM-IF geometry; see `slurm/relax_input.sbatch` (needs PyRosetta).

## 4. Watch it, steer it, read the results

```bash
./bindopt status                 # task/design counts, pilots, best designs, last log lines
./bindopt report --top 50        # <work_dir>/report/report.md, top_designs.csv, designs.fasta
./bindopt pause | resume | stop  # stop = finish running tasks, then exit
```

`report` writes three files. `report.md` is the one to read first: a run summary, warnings (for example
"FoldX is absent"), a **suggested slate of about 12 designs with different mutation sets**, and the top 20.
`top_designs.csv` has one row per design: score, number of mutations, the mutation list (PDB numbering of
your antibody chain) and the main signals; `designs.fasta` holds the parent and each design's full
sequence. Scores are comparable **within one campaign** only and are not a predicted KD, and the order
inside the top group is not reliable: test the suggested slate, not just the best-scoring design (the
`origin` column says whether a design came from exploration, refinement or crossover). An example of
the output is in [`examples/egfr_scfv/sample_report/`](../examples/egfr_scfv/sample_report/).

A running campaign also reads `<work_dir>/control/` every scheduling cycle: edit `priorities.yaml` to
reweight objectives without a restart, or drop a `.pdb`/`.fasta` into `control/seeds/` to inject a
variant. See [PIPELINE.md](PIPELINE.md) for how the stages work.

## When something goes wrong

| What you see | Do this |
|---|---|
| `config check failed` | the message names the key and the fix; `./bindopt doctor --config …` repeats it |
| nothing happens for a long time | the first propose task scans every position of the antibody (minutes); `tail -f <work_dir>/orchestrator.log` and `<work_dir>/logs/worker_*.log` (local) |
| `Disk quota exceeded` | the work dir, `~/.cache` (weights) or the conda env is on a full filesystem; put `paths.work_dir` on scratch |
| designs stuck in `phase2_queued` | the orchestrator re-queues them automatically; `python pipeline/stuck.py --db <work_dir>/state/taskdb.sqlite` shows why |
| anything else | the table in [INSTALL.md](INSTALL.md#troubleshooting) |
