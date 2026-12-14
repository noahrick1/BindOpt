# BindOpt developer guide

For contributors and coding agents. Users start with the [README](../README.md) and [GETTING_STARTED.md](GETTING_STARTED.md).

BindOpt is a standalone **antibody optimization pipeline**: a reusable tool for antibody
affinity maturation and (planned) de novo binder design.

Two operating modes (only **optimize** is currently implemented):
- **Optimize** — take an existing antibody and improve binding affinity via combinatorial
  mutation sampling guided by ESM-IF deep-mutational scanning.
- **De novo** *(planned)* — RFdiffusion scaffold generation → ProteinMPNN sequence
  design → same phase2 scorer. (The BindCraft conda env has the tooling; it is not part of the `bindopt` env.)

Read `PIPELINE.md` and `INSTALL.md` (same folder) before making changes.

## What this project is

Standalone autonomous antibody optimization pipeline. The worked example improves an
**EGFR-binding scFv** (241 aa, 9.94 nM KD) against **EGFR domain III**, but the pipeline
is general — any antibody + target complex PDB can be used as input.

## Commands

Activate the single conda env first (`conda activate bindopt`, built from `environment.yml`). All pipeline scripts must be run from the **repo root** (modules import each other by bare name, no `sys.path` tricks):

```bash
# One CLI for the workflow (works from any directory): init a config from a PDB, check, run, watch, report
./bindopt init --pdb complex.pdb --antibody-chain H --antigen-chain A --name my_ab   # -> campaigns/my_ab/campaign.yaml
./bindopt doctor --config campaigns/my_ab/campaign.yaml      # install + config + scheduler check
./bindopt run --config campaigns/my_ab/campaign.yaml [--scheduler local|slurm]
./bindopt status | report | stop | pause | resume            # --config optional if exactly one campaign exists
./bindopt demo [--scheduler local] [--mock]                  # small real campaign on examples/egfr_scfv/demo.yaml
python pipeline/config_check.py --config examples/egfr_scfv/campaign.yaml   # validate a config against its input files

# Mock end-to-end loop (no GPU, no weights) — day-one sanity check
bash pipeline/smoke_test.sh

# Real-mode install check: runs every model once on a tiny input (CPU ok, ~5 min)
BL_OFFLINE=1 python pipeline/verify_real.py

# Hardened mock self-test — the regression gate; must stay green
python pipeline/selftest.py   # exits 0 on PASS

# Run a mock campaign manually (3 rounds, 4 local workers)
python pipeline/orchestrator.py --mock --rounds 3 --local-workers 4

# Run a single worker in mock mode against a given config
python pipeline/worker.py --config examples/egfr_scfv/campaign.yaml --mock --role all

# Post-hoc analysis on the results table
python pipeline/calibrate.py     # Spearman/AUROC of the ensemble vs measured KD
python pipeline/analyze_round.py # WT/S492R delta distributions, ensemble spread

# Inspect leaderboard
column -t -s, <work_dir>/leaderboard.csv | head

# Check for / recover designs stuck in phase2_queued with no live task (exit 1 if any remain)
python pipeline/stuck.py --db <work_dir>/state/taskdb.sqlite [--requeue] [--dry-run]

# Re-inject scored designs that are missing ddg_stab (e.g. after a ThermoMPNN fix)
# Resets their status to phase1_done so the orchestrator re-queues them for phase2_batch
python pipeline/reinject_thermompnn.py --db <work_dir>/state/taskdb.sqlite [--dry-run]
```

**Install = the `bindopt` environment, as a conda env (`conda env create -f environment.yml`) or as a container image (`docker/Dockerfile`, published by `.github/workflows/image.yml` to `ghcr.io/noahrick1/bindopt`; `bindopt pull --core`, then `--container` on `doctor`/`demo`/`run` or `sites.<site>.container: true`) **+ three git submodules** (`tools/ProteinMPNN`, `tools/ThermoMPNN`, `tools/StaB-ddG`, ship their own weights; `tools/scripts/` holds the model entrypoints) **+ optional FoldX binary**. **Tool packaging policy:** the core models (ESM-IF, ProteinMPNN, ThermoMPNN, ESM-2, AbNatiV, AntiBERTa2) run in the single `bindopt` env — the interpreter that runs the orchestrator/worker also runs them (`common.tool_python()`; `common.tool_env()` puts the env `bin/` on `PATH` for `hmmscan`). **Every other tool (Boltz-2, and anything new) is packaged as a container image if its licence allows**, and is started only through `pipeline/containers.py` (apptainer → singularity → docker → podman; `tools.<name>.image` in the config; images pulled once on a node with internet into `$BL_CONTAINER_CACHE`, then used offline). **Core image** (`containers.core_spec/core_command/core_prefix`): the image holds ONLY the environment — the code is the user's git checkout, bind-mounted, the weights live in `$BL_CACHE` on the host, FoldX is mounted. The orchestrator stays on the host (needs only Python + PyYAML and `sbatch`); each worker is `<runtime> exec --cleanenv [--nv] <image> python pipeline/worker.py ...` — spawned by `_spawn_local_worker` (local scheduler) or by `slurm/pilot_*.sbatch` via `BL_WORKER_PREFIX` (apptainer/singularity only; the GPU assignment is handed over as `APPTAINERENV_CUDA_VISIBLE_DEVICES`). Where there is no fakeroot (as on the development cluster) the image cannot be built on the cluster: CI builds it; a rootless test build is `docker/build_sif_rootless.sh` (no root, no fakeroot). `freesasa` is a conda dependency because it has no wheel and pip would need gcc. Licensed software (FoldX, PyRosetta, AF3 weights) is never put in an image; the user mounts it via `tools.<name>.binds`. The mock mode and `selftest.py` need only Python + PyYAML. Workers run either as SLURM pilots (default) or, with `sites.<site>.scheduler: local` / `--scheduler local`, as subprocesses on one machine (GPU pinning via `sites.<site>.gpus`; no SLURM needed). The orchestrator validates the config (`pipeline/config_check.py`) before creating anything, and exports its own config to pilots as `BL_CONFIG`. One-time on a node with internet: `python pipeline/fetch_weights.py` (downloads ESM-IF/ESM-2/AntiBERTa2/AbNatiV weights, verifies the install); pilots then run with `BL_OFFLINE=1`. Details: `docs/INSTALL.md`.

## Architecture

### Loop topology (funnel pipeline)

```
propose (GPU) → phase1 (CPU, cheap) → phase1_done pool (ranked by phase1_composite)
                                                │
                              orchestrator scheduling cycle (every 60 s)
                                  ├─ top-N from pool → phase2_batch (GPU, priority 0; `phase2_per_task` variants/task)
                                  └─ top-K winners → _extend_seed → phase1 (priority 1)
                                                            │
                                                       phase2_batch → score → leaderboard
```

**Key invariant**: phase2 always works on the best-phase1-scored candidates available. The pool is continuously replenished by new propose rounds; refinement variants are injected at higher priority so they jump the exploration queue.

Three long-lived pieces:

- **`pipeline/orchestrator.py`** — the brain on the login node (runs in tmux). Does no compute. Each round: enqueues `propose` tasks (explore only; refinement driven by scheduling cycle), tops up SLURM pilots demand-driven, runs the scheduling cycle every 60 s (`requeue_stale` for tasks orphaned by dead pilots — `task_claim_timeout_s`, default 6 h; `_inject_phase2_batch` from ranked pool; `_check_stuck` every `stuck_check_interval_s` (600 s) for designs orphaned in `phase2_queued`; `_inject_refinements` from leaderboard top-K), waits until all open tasks drained AND phase1_done pool empty (a forced stuck check runs before the round may end), exports `leaderboard.csv`.
  - **Stuck designs**: a `phase2_queued` design that no queued/claimed task references (failed batch/score task, variant skipped for bad mutations) can never be scored. `TaskDB.stuck_designs()` finds them, `requeue_stuck_designs()` returns them to `phase1_done` (retry counter `p2_retries` in metrics; after `max_phase2_retries`=2 → status `phase2_failed`). Config (top level): `stuck_action: requeue|warn`, `stuck_design_age_s` 1800. Writes `<work_dir>/stuck_report.json`. Batch task ids hash all design ids + retry counts so a retry is never swallowed by `INSERT OR IGNORE`.
- **`pipeline/worker.py`** — SLURM glidein pilot. Holds one GPU or CPU allocation and drains many tasks from the queue. `ROLE_STAGES` maps `gpu` → propose/phase1/phase2/phase2_batch and `cpu` → score. Claims tasks `ORDER BY priority DESC` so refinement variants pre-empt exploration.
- **`pipeline/taskdb.py`** — single-file SQLite (WAL, 60s busy_timeout). Two tables: `tasks` (work queue with `priority` column) and `designs` (leaderboard with `phase1_score` column). `claim()` uses `ORDER BY priority DESC, round ASC, ts ASC`. New statuses: `phase1_done` (passed gates, in pool), `phase2_queued` (injected by orchestrator). New methods: `top_phase1_ready(n)`, `set_design_status()`, `phase1_done_count()`.

### The four stages (`pipeline/stages.py`)

1. **propose** — Two sub-modes controlled by `mode` in the task payload:
   - **Explore**: full ESM-IF DMS scan on the fixed Ab–Ag complex; scores every single-point mutation vs WT, combinatorially samples 5–15 beneficial mutations, writes per-position ΔLL scores to `{work_dir}/tmp/singles_landscape.jsonl`. Each scan is also registered in `{work_dir}/tmp/landscape_registry.json` keyed by MD5 of the parent PDB path (`_register_landscape` / `_lookup_landscape` in `stages.py`) so multiple parent PDBs can coexist and variants carry a `landscape_key` to identify which scan they came from. For large rounds, combos are sharded across GPU pilots for batch scoring with a single model load (~33h → ~15min for 10k variants). Two campaign sub-modes: **exploit** (`keep_better_than_wt: true`) and **landscape**. After sampling, three **zero-model-load pre-filters** trim the pool: (1) **`add_wt` hard floor** — drop bottom 50% by additive ESM-IF ΔLL (computed for free from landscape); (2) **liability hard gates** — hard-reject unpaired Cys, >1 glycosylation site, |net charge| > 10; (3) **near-duplicate suppression** — drop variants with Jaccard >0.8 on mutation positions vs top-500 scored designs. No AntiBERTa2/AbNatiV/ESM-2 runs in propose.
   - **Refine** (`mode: "refine"`, `seed_muts` in payload): no model call. `_extend_seed()` reads the singles landscape from the previous explore run, filters to beneficial singles (ΔLL > 0) not already at seed positions, and samples extensions weighted by ΔLL. Falls back to a full DMS scan on round 0 when no landscape exists yet. Variants tagged `origin: "extend_seed"` in the leaderboard.

2. **phase1** (CPU) — Applies cheap gates (mutation-count floor, unpaired Cys veto). Phase1 adds sequence liability rules (pure Python) and computes `phase1_composite = add_wt - 0.05 * liability_score`. Survivors are stored in the DB with status `phase1_done` and `phase1_score`; **phase1 does NOT emit phase2 tasks**. Phase2 injection is driven by the orchestrator's scheduling cycle. (Mock mode unchanged: still emits phase2 task directly.)

3. **phase2_batch** (GPU) — Heavy scoring of survivors, `phase2_per_task` (50) variants per task so each model loads once and FoldX runs one BuildModel per task: FoldX, ThermoMPNN, AbNatiV, ESM-2, ESM-IF, ProteinMPNN (PyRosetta relax only with `use_backbone_relax`). The older per-variant `phase2` still exists in the code but is no longer enqueued. Two modes gated by `plausibility_min_percentile` in config:
   - **Landscape batch mode** (`plausibility_min_percentile: 0.0`): runs ESM-IF + ProteinMPNN batch scoring only; no FoldX/ThermoMPNN/AbNatiV/ESM-2. Fast — designed for the initial DMS landscape-mapping rounds.
   - **Per-variant mode** (`plausibility_min_percentile > 0`): runs the full signal ensemble per design. Refine-path variants (`origin: "extend_seed"`) always enter per-variant mode regardless of this setting.

   **Signal inventory** (per-variant / `phase2_batch` mode; verified against the code):

   *Live — feed into composite score:*
   - `esmif_ll` / `proteinmpnn_ll` — ESM-IF + ProteinMPNN complex LL (affinity, 2× weight each) ✓. `inverse_folding_ll()` passes `--chain` from `cfg["parent"]["heavy_chain"]`; omitting it caused a silent KeyError on complexes whose antibody chain is not H.
   - `ddg_bind` + `ddg_stab_foldx` — FoldX 5.1; BuildModel once → both signals; RepairPDB cached per campaign ✓
   - `stabddg` — StaB-ddG binding ΔΔG (thread B2 in phase2_batch, per parent group; on unless `pipeline.use_stabddg: false`); affinity vote, 1× weight for now ✓
   - `ddg_stab` — ThermoMPNN ΔΔG (per-single additive sum); `tools/ThermoMPNN` submodule, checkpoint `tools/ThermoMPNN/models/thermoMPNN_default.pt`; entrypoints `batch_thermompnn.py` / `thermompnn_stability.py` (tracked in git since `edaa2ff`). ✓
   - `ab_nativeness` — AbNatiV VH nativeness (developability); `hmmscan` comes from the env (`tool_env()` puts its `bin/` on `PATH`) ✓
   - `plm_ll` / `esm2_pll` — ESM-2 PLL (expression + external-screening proxy); `esm2_t30_150M_UR50D` (650M not cached → use 150M) ✓
   - `plausibility` — AntiBERTa2 LL (expression); computed in **phase1** for every variant (`if "plausibility" not in m`); `transformers`, `alchemab/antiberta2` weights ✓

   *Live — stored in leaderboard, used for pool ranking and selection; NOT in composite score:*
   - `add_wt` — additive ΔLL from singles landscape (propose/phase1); drives `phase1_composite` pool ordering
   - `liability_score` + flags (`deamidation_motifs`, `isomerization_motifs`, `glycan_sites`, `unpaired_cys`, `hydrophobic_patches`, `net_charge`) — computed in phase1 (pure Python)
   - `ensemble_spread` / `ensemble_spread_wt` — affinity signal disagreement; used by `robust_select` spread penalty
   - `wt_score` — affinity sub-score (informational)

   *Inactive — wired in scoring but never computed:*
   - `iptm` / `af2_pae` / `boltz_ptm` — **Boltz removed** (MSA server unreachable from the compute nodes it was developed on; 5-min wait per call). `is_disrupted()` disruption gate silently inactive.
   - `epitope_dsasa` — FreeSASA not wired; always `None`
   - `tap_flags` — only in `_mock_variant()`; no real-mode implementation; `_developability()` gate is inactive
   - `humanness` — BioPhi not in pipeline at all; `_developability()` gate is inactive

4. **score** — Finalizes the weighted multi-objective composite and writes the leaderboard row.

### Model roles (defined in `pipeline/models.py`, roles and evidence in `docs/PIPELINE.md` §12)

**Core rule: inverse folding = affinity; antibody LMs = plausibility only. Never rank on a single proxy.**

| Model | Role |
|---|---|
| **ESM-IF** | Primary proposer (DMS) AND primary affinity ranker (complex LL). Base ESM-IF — NOT AntiFold (antibody-finetuned, worse due to catastrophic forgetting). |
| **ProteinMPNN** | Secondary affinity ranker (complex LL). Requires `--path_to_fasta`, designed-chain-first chain order, 8-pass seed averaging — else mutations are ignored. |
| **AntiBERTa2** | `plausibility` — antibody-LM LL; computed in **phase1** as expression signal (not propose). Removed from *propose-stage pre-filter* because `add_wt` is a better gate. Still active in phase1 (`if "plausibility" not in m`) → feeds `_expression()` in the composite score. Runs on GPU workers in the `bindopt` env. ✓ live |
| **ESM-2** | `plm_ll` / `esm2_pll` — expression axis signal + external-screening proxy (some screening services use ESM-2 scores to decide which designs get tested). Runs in phase2 only. `tools/scripts/esm2_pll.py` / `batch_esm2_pll.py`; `esm2_t30_150M_UR50D` (650M not cached). ✓ live |
| **StaB-ddG** | Binding ΔΔG (`stabddg`; MIT, Deng et al.): folding ΔΔG(complex) − folding ΔΔG(antibody side) − folding ΔΔG(antigen side) with a fine-tuned ProteinMPNN, 20 Monte-Carlo samples. Git submodule `tools/StaB-ddG` (ships `model_ckpts/stabddg.pt`), entrypoint `tools/scripts/batch_stabddg.py`, wrapper `models.stabddg_batch`/`stabddg_chains`. **On by default** (`pipeline.use_stabddg: false` turns it off, `common.use_stabddg(cfg)`); best scorer we measured on SKEMPI, including on complexes outside its training set, but on the AbBiBench replay it did not beat ESM-IF alone (`docs/BENCHMARK.md`). Positive = weaker binding; one vote in `scoring.py`, range provisional. A variant whose wild-type residue does not match is skipped (`None`), never faked. ✓ live |
| **ThermoMPNN** | Stability ΔΔG (`ddg_stab`); sums per-single-mutation ΔΔG additively. Git submodule at `tools/ThermoMPNN/`. Checkpoint at `tools/ThermoMPNN/models/thermoMPNN_default.pt`. ✓ live |
| **AbNatiV** | VH nativeness score (`ab_nativeness`, developability axis). Requires `hmmscan` on PATH — provided by the env (`hmmer` in `environment.yml`; `tool_env()` prepends the env `bin/`). ✓ live |
| **Boltz** | **Removed from phase2/phase2_batch.** MSA server unreachable from the compute nodes it was developed on → `boltz_iptm()` returned `None` every call + added a 5-min thread wait blocking ESM-IF. Code still present (optional separate interpreter via `BL_BOLTZ_PYTHON`); `is_disrupted()` gate in selection.py checks `"iptm" in m` (passive when absent). Re-enable when MSA is reachable. |
| **FoldX 5.1** | `ddg_bind` (binding ΔΔG) + `ddg_stab_foldx` (stability ΔΔG). Licensed standalone binary (not in the repo; `sites.<site>.foldx_binary` or `BL_FOLDX_BINARY`). `foldx_scores()` runs BuildModel once and extracts both. RepairPDB cached per campaign. ✓ live |
| **GearBind** | **Removed from pipeline.** PyRosetta loaded ~10-30s per phase2 task → checkpoint failed → returned `None` — pure overhead with zero signal contribution. |

### Scoring and selection

**`pipeline/scoring.py`** — Weighted multi-objective composite. Every signal passes a `_finite()` gate before entering a score; a NaN from a failed tool is absent, not a perfect vote. Default weights: `binding_wt: 0.50 / expression: 0.25 / stability: 0.15 / developability: 0.10`. The stability axis (`_stability()`) averages ThermoMPNN `ddg_stab` and FoldX `ddg_stab_foldx` when both are present; renormalizes over whichever is available.

**`pipeline/selection.py`** — `robust_select` penalizes ensemble disagreement (`ensemble_spread`) and drops structurally-disrupted variants via `is_disrupted()` (checks `boltz_ptm < 0.7`, `af2_pae > 20`, `iptm < 0.4`). **The disruption gate is currently inactive** — Boltz is not called in phase2, so none of these keys are ever present in metrics. `portfolio_select` builds the submission slate as a diversity-spread mix of best-affinity designs and "gate-safe" designs (those that would pass an external AF2/ESM2 screening filter, for setups that have one). The gate-metric trap: such filters can disagree with real affinity, so gate metrics are tracked but quarantined from the affinity score.

### Config and portability

`config/example.yaml` is the annotated template; `examples/egfr_scfv/campaign.yaml` is the worked example and the default of every script (`common.DEFAULT_CONFIG`); own campaigns live in `campaigns/<name>/` (`bindopt init`). A live `<work_dir>/control/priorities.yaml` overlay (weights, explore_fraction, focus_note) takes effect each round without a restart. The repo hardcodes **no absolute paths** — cluster-specific resources are set via env vars:

All variables are **optional** (see `docs/INSTALL.md` §7 and the header of `pipeline/common.py`):

| Var | Default |
|---|---|
| `BL_PYTHON` | the running interpreter (used for every model call) |
| `BL_CONDA_ENV` | `bindopt` (env name the sbatch templates look for) |
| `BL_CACHE` | `~/.cache` (`TORCH_HOME` / `HF_HOME` are placed under it) |
| `BL_OFFLINE` | unset; `1` = offline HF flags (pilots set it) |
| `BL_FOLDX_BINARY` | unset (or `sites.<site>.foldx_binary` in the config) |
| `BL_PROTEINMPNN_DIR` / `BL_THERMOMPNN_DIR` / `BL_STABDDG_DIR` / `BL_SCRIPTS` | `tools/ProteinMPNN` / `tools/ThermoMPNN` / `tools/StaB-ddG` / `tools/scripts` |
| `BL_ROSETTA_PYTHON` / `BL_BOLTZ_PYTHON` | `$BL_CONDA_ENVS/<name>/bin/python` — the only optional separate interpreters |

The `sites:` block is looked up with `common.site_cfg(cfg)` (`site:` key, else `rosa`, else the first entry), so generic configs can use any site name. `selftest` check U19 enforces that no cluster path / literal `singularity exec` / `BL_CONTAINERS` (the old multi-env layout) creeps back into `pipeline/` or `tools/scripts/`; container calls are built only in `pipeline/containers.py` (checks U28, core image U30).

### Cluster

Scheduler settings, the conda env location and an example SLURM layout are in `docs/INSTALL.md`
("Example: a SLURM cluster"). Nothing cluster-specific belongs in the code.

### Steering a running campaign

Control channel lives at `<work_dir>/control/`:
- Edit `priorities.yaml` to reweight objectives or change `explore_fraction`
- Drop a `.pdb`/`.fasta` into `control/seeds/` to inject a variant for refinement
- `touch control/PAUSE` / `control/STOP` to pause or cleanly halt

### Findings that shape the design

Details and limits: `docs/BENCHMARK.md` (replay on the public AbBiBench data).

- ESM-IF complex LL is a good binder/dud classifier but only a coarse fine-ranker. No available signal fine-ranks affinity on an already-optimized parent; the output is a shortlist, not a ranking.
- Exploit mode: combining beneficial singles beats the parent reliably on the example scFv (additive ΔLL).
- **Don't search VL** — VH-only scoring beat VH+VL on the measured EGFR set.
- **Two-phase campaign strategy**: landscape rounds (`plausibility_min_percentile: 0.0`, ESM-IF+ProteinMPNN batch only) followed by refine rounds (`plausibility_min_percentile: 0.2`, full per-variant heavy scoring on top variants).
- **Live in the composite**: `esmif_ll`, `proteinmpnn_ll`, `ddg_bind`, `ddg_stab_foldx`, `stabddg`, `ddg_stab`, `esm2_pll`, `ab_nativeness`, `plausibility`. All four scoring axes have at least one live signal. **Not active**: `iptm`/`af2_pae` (Boltz removed — MSA unreachable), `epitope_dsasa` (not wired), `tap_flags` (mock only), `humanness` (not in pipeline).
- **GearBind removed**: loading PyRosetta (~10-30 s) per phase2 call, then failing, returned `None` every time. Scoring renormalizes without it.
- **ProteinMPNN batch mode** fails gracefully in non-landscape propose (parse_multiple_chains.py exits 2 → NaN stored in metrics). Phase2 skips recompute since the key is already present; not a crash.
- **Default scoring filters**: `max_mutations: 15`, `plausibility_min_percentile: 0.20`, `ddg_bind_max: 999.0` (effectively disabled — don't require tighter binding than WT as a hard gate); `phase2_batch_size` and `phase2_max_queued` are 5000.

### ThermoMPNN operational notes

`tools/scripts/batch_thermompnn.py` and `thermompnn_stability.py` are tracked in git (since `edaa2ff`; this note used to say they were not). If they are ever lost or corrupted, the key implementation decisions are:

1. **Do NOT use `pytorch_lightning`** (`TransferModelPL` / `get_trained_model`). As of torch 2.12.0 (installed June 4, 2026), a circular import in `torch._dynamo.utils` (`NP_SUPPORTED_MODULES` defined inside a `try:` block that gets interrupted) breaks any pytorch_lightning import. Instead, load `TransferModel` directly:
   ```python
   from transfer_model import TransferModel
   ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
   state_dict = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
   model.load_state_dict(state_dict, strict=True)
   ```

2. **Position indexing**: `transfer_model.py:forward()` uses `mut.position` as a **0-indexed** array index into MPNN hidden states. Mutation strings use **1-indexed** PDB residue numbers (e.g. "A241V" → pos=241). Convert via `resn_list.index(str(pos))` where `resn_list` comes from `alt_parse_PDB(...)[0].get("resn_list", [])` — this is the raw PDB residue number string list, so `resn_list.index("241")` returns 240 (0-indexed). **Never** pass `pos` directly as the array index — that causes `IndexError: index 241 is out of bounds for dimension 0 with size 241` for the last residue.

3. **Env pin**: `environment.yml` pins torch 2.5.1 (also required by the PyG wheels ESM-IF needs), so the torch ≥ 2.12 import problem does not occur in the unified env; keep the direct `TransferModel` loading anyway.

4. **Historical note**: ThermoMPNN worked before torch 2.12.0. After that date, per-variant mode silently returned `None` (caught by `except Exception`); batch mode crashed loudly. 3,527/3,902 scored designs have `ddg_stab` from the pre-June-4 era. 375 designs scored after June 4 were missing `ddg_stab`; these were reset to `phase1_done` and re-queued via `reinject_thermompnn.py`.

5. **Debugging**: `thermompnn_stability_batch` in `models.py` logs subprocess stderr when the call fails — check worker SLURM logs for `--- stderr ---` blocks to see the actual Python traceback.

6. **Position indexing is ThermoMPNN-specific**: All other tools handle positions correctly — ESM-IF/ProteinMPNN use `pos - 1`, FoldX uses PDB residue numbers in the mutation string directly, ESM-2/AbNatiV/Boltz are sequence/structure-level with no per-position mutation array indexing.

### Keeping docs in sync

After any change to `pipeline/*.py` that affects stage behaviour, model roles, scoring weights, or the refine/explore flow, update these three files:
- **`docs/DEVELOPMENT.md`** (this file) — the stages, scoring & selection, and findings sections
- **`docs/PIPELINE.md`** — §3 stages, §4 model roles, §5 scoring table
- **`pipeline/README.md`** — the four-stages module table

### Adding a new real-mode stage implementation

1. Edit the relevant stage function in `pipeline/stages.py`. The mock branch stays; add the real branch below it.
2. Run `python pipeline/selftest.py` — all L-checks and U-checks must pass.
3. Add or update unit checks in `selftest.py` for any new model-layer function in `models.py`.
4. Keep signals absent (return `None`) rather than returning fake values when a tool isn't wired yet — scoring renormalizes; a fake value silently contaminates the ensemble and misdirects refinement.
