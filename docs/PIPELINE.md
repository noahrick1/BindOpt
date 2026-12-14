# BindOpt Pipeline — Detailed Step-by-Step Guide

**Contents:** [1 Goal](#1-goal) · [2 Infrastructure](#2-infrastructure-layer) · [3 Propose](#3-stage-1--propose) · [4 Phase 1](#4-stage-2--phase-1) · [5 Scheduling cycle](#5-orchestrator-scheduling-cycle-between-phases) · [6 Phase 2](#6-stage-3--phase-2-phase2_batch) · [7 Score](#7-stage-4--score) · [8 Scoring](#8-scoring-pipelinescoringpy) · [9 Selection](#9-selection-pipelineselectionpy) · [10 Evolution](#10-evolution-loop) · [11 Control](#11-control-mechanisms) · [12 Models](#12-models-and-roles) · [13 Data flow](#13-data-flow-summary) · [14 File map](#14-file-map)

## 1. Goal

The pipeline is an autonomous **antibody affinity maturation** loop. Starting from any parent antibody + target complex PDB (the bundled example: an EGFR-binding scFv with a measured KD of 9.94 nM, against EGFR domain III), it searches for mutant variants (`constraints.min_mutations`…`max_mutations`, default 5–15) predicted to bind tighter, evaluates them with a multi-signal ensemble, and iteratively refines winners — all without human intervention between rounds.

All models run from **one conda environment** (`bindopt`, see [INSTALL.md](INSTALL.md)); the orchestrator, the workers and every model subprocess use the same interpreter (`common.tool_python()`).

---

## 2. Infrastructure Layer

![Pipeline architecture](figures/fig1_pipeline_architecture.png)

### 2.1 SQLite Task Database (`pipeline/taskdb.py`)

Everything is coordinated through a single SQLite file at `<work_dir>/state/taskdb.sqlite`, opened in WAL mode with a 60 s busy timeout. It has two tables:

**`tasks`** — the work queue:
- `id` (12-char SHA1 hex), `stage`, `status` (`queued` / `claimed` / `done` / `failed` / `filtered`), `payload` (JSON), `round`, `priority`, `ts`, `worker`
- Claims use `ORDER BY priority DESC, round ASC, ts ASC` — higher priority = served first, earlier rounds = served first within a priority level
- A pilot that dies mid-task leaves its task `claimed`; the orchestrator's 60 s cycle calls `TaskDB.requeue_stale()` to return claims older than `task_claim_timeout_s` (default 6 h) to the queue, so a dead pilot cannot wedge a round
- Designs can also be orphaned without a dead pilot: a failed `phase2_batch`/`score` task, or a variant skipped for bad mutations, leaves its designs `phase2_queued` with no task that will ever process them. `_check_stuck` (every `stuck_check_interval_s`, default 600 s, and once more before a round may end) finds designs older than `stuck_design_age_s` (1800 s) not referenced by any queued/claimed task, and with `stuck_action: requeue` (default; `warn` only reports) returns them to the `phase1_done` pool. After `max_phase2_retries` (2) a design becomes `phase2_failed`. Report: `<work_dir>/stuck_report.json`; manual check/recovery: `python pipeline/stuck.py --db <db> [--requeue]`.

**`designs`** — the leaderboard/results store:
- `id`, `round`, `origin`, `seq` (comma-joined mutation list), `metrics` (JSON), `score`, `phase1_score`, `status` (`phase1_done` / `phase2_queued` / `scored` / `filtered` / `phase2_failed`)

Key status flow for a design: `phase1_done` → `phase2_queued` → `scored`  (a design that phase2 repeatedly loses ends in `phase2_failed`; see §5.4)

### 2.2 Orchestrator (`pipeline/orchestrator.py`)

A long-lived, **compute-free** process running on the login node (or in a small CPU SLURM job). It never touches a model — it only schedules work. At startup it validates the config against the input files (`pipeline/config_check.py`: chains exist in the PDB, `vh_length` / `exclude_positions` fit the chain, FASTA vs PDB, weights, FoldX path, writable `work_dir`; exit code 2 on errors before any directory is created or job submitted; `--skip-checks` overrides). Its main loop:

```
while True:
    seed_round()          ← enqueue propose tasks
    keep_pilots()         ← submit GPU/CPU SLURM pilots (scheduler: slurm) or start local workers (scheduler: local)
    wait_for_round()      ← scheduling loop (every 60 s):
                              _inject_phase2_batch()    inject top-N phase1_done → phase2
                              _inject_refinements()     every 5 min: extend+crossover from winners
                              _check_rescan_trigger()   every 5 min: check for RESCAN control file
                              _check_stuck()            every 10 min: recover orphaned designs (§5.4)
    export leaderboard.csv
    rnd += 1
```

Round end condition: `open_tasks() == 0 AND phase1_done_count() == 0`, after a final forced stuck-design check (if that check re-queues anything, the round continues).

### 2.3 Workers (`pipeline/worker.py`)

SLURM **glidein pilots** — each holds one GPU or CPU allocation for its entire walltime and drains many tasks from the queue. Two roles:

- **GPU pilots** (`role=gpu`): handle `propose`, `phase1`, `phase2`, `phase2_batch`
- **CPU pilots** (`role=cpu`): handle `score` only

Each iteration: claim one task (priority-ordered) → run it → enqueue successors → mark done. Workers exit when the queue is empty or walltime nears.

**Where pilots run** is `sites.<site>.scheduler` (or `orchestrator.py --scheduler`):

- `slurm` (default): the orchestrator calls `submit_pilots.sh`, which `sbatch`es `slurm/pilot_{gpu,cpu}.sbatch`. It exports its own config as `BL_CONFIG` so every pilot polls the same task DB.
- `local`: no scheduler needed. `keep_pilots()` keeps a pool of `worker.py` subprocesses on this machine: one `gpu` worker per GPU (`sites.<site>.gpus`, default every GPU `nvidia-smi` sees, capped by `max_gpu_pilots`) plus one `cpu` worker for scoring (same topology as SLURM, so scored winners exist early enough for refinement), each pinned with `CUDA_VISIBLE_DEVICES`. Dead workers are restarted (at most 5 times per slot); logs go to `<work_dir>/logs/worker_*.log`; all workers are stopped when the orchestrator exits.

### 2.4 Task ID Deduplication

Every task ID is a 12-char SHA1 of `(stage, variant_id, mutation_key, round)`; `phase2_batch` ids hash *all* design ids of the batch plus their retry counts, so a retried batch never collides with the failed one. `db.enqueue()` uses `INSERT OR IGNORE` — re-enqueueing the same work is a silent no-op. This makes preemption-safe restarts free.

---

## 3. Stage 1 — Propose

**Where**: GPU node (ESM-IF requires GPU)
**Purpose**: Generate candidate mutation sets from the parent scFv

### 3.1 Input

A `propose` task carries a payload with:
- `method`: `"esmif_dms"` (other methods are stubs)
- `mode`: `"explore"`, `"refine"`, or `"rescan"`
- `n`: number of candidates to generate
- Optionally: `seed_muts` (list of mutations for refine mode)

### 3.2 Landscape Caching (crucial optimisation)

The DMS scan (scoring every single amino-acid substitution at every position) takes ~30 minutes of GPU time for one model load. After the first scan, results are cached at `<work_dir>/tmp/singles_landscape.jsonl` — a JSONL file with one record per position/substitution: `{"mut": "N56K", "delta_wt": 0.47, ...}`.

A metadata sidecar (`singles_landscape_meta.json`) records which PDB was scanned. If the complex PDB changes (e.g. after Rosetta relaxation), the cache is automatically invalidated and re-run.

**All subsequent propose tasks sample combos from this cache in pure Python (seconds), skipping the GPU entirely.**

### 3.3 Explore Mode (first propose run)

1. **DMS scan via ESM-IF** (`tools/scripts/dms_scan.py`, run with the `bindopt` interpreter):
   Scores every single-point mutation at every position of the scFv chain against the fixed Ab–Ag complex PDB. Outputs per-position ΔLL = `LL(mutant) − LL(WT)`. Positions with ΔLL > 0 are beneficial.

2. **Combo sampling** from the landscape:
   Uses weighted random sampling to draw combos of 5–12 mutations, weighted by per-position ΔLL. Generates `n_generate = n_out / keep_fraction` candidates so the soft filter has a pool to trim.

3. **Additive ΔLL soft filter**:
   For each combo, `add_wt = Σ delta_wt(single)`. Sorts by `add_wt` descending, keeps top `n_out`. This is a fast epistasis-ignoring proxy — combos with many individually beneficial singles rank first.

4. **`add_wt` hard floor** (free — no model loading):
   Drops the bottom 50% of the remaining pool by `add_wt`. Since `add_wt` is already computed from the DMS landscape, this costs nothing and removes the weakest half of candidates before phase1.

5. **Liability hard gates** (pure Python, instant):
   Hard-rejects variants with any of: unpaired cysteine (broken disulfide), >1 N-linked glycosylation sequon, or |net charge| > 10. These are developability dealbreakers no affinity improvement can overcome.

6. **Near-duplicate suppression** (pure Python, instant):
   Drops variants whose mutation positions overlap >80% (Jaccard similarity) with any of the top-500 already-scored designs. Avoids re-spending phase2 GPU compute on effectively identical sequences.

7. **Output**: one `phase1` task per surviving variant, carrying the variant ID, mutation list, full sequence, and pre-computed metrics (`n_mut`, `add_wt`).

### 3.4 Refine Mode

Does **not** run the DMS scan. Instead:

1. Reads the cached `singles_landscape.jsonl`
2. Identifies beneficial singles (ΔLL > 0) whose positions **do not collide** with the seed's existing mutations
3. Samples 1–N additional mutations from these, weighted by ΔLL, to extend the seed to a valid combo (5–12 mutations total)
4. Falls back to a full DMS scan if the landscape doesn't exist yet (round 0)

### 3.5 Rescan Mode

Triggered by touching `<work_dir>/control/RESCAN`. Runs the full DMS scan, but on the **FoldX-relaxed mutant PDB** of the current top design instead of the WT parent. This updates `singles_landscape.jsonl` with an epistatic background, so all subsequent extend_seed and crossover calls use the mutant's fitness landscape rather than the WT's.

---

## 4. Stage 2 — Phase 1

**Where**: GPU pilot (CPU-only work, but claimed by GPU pilots)
**Purpose**: Fast, cheap pre-screening of every candidate before expensive phase2

### 4.1 What it computes

Phase1 receives only `n_mut` and `add_wt` from propose (no pre-computed model scores). It adds:

- **AntiBERTa2 `plausibility`** (antibody-LM pseudo-log-likelihood, `tools/scripts/antibody_ll.py`) for every variant that does not already carry it — the expression-axis signal. Plausibility only; never an affinity ranker.
- **Sequence liability rules** (pure Python, milliseconds): deamidation motifs (NG/NS/NT), isomerization motifs (DG/DS), N-glycosylation sequons (NxS/T), unpaired cysteines, hydrophobic patches, net charge. Returns a `liability_score` (sum of weighted flags) and individual flag counts.

### 4.2 Hard gates (variants that fail are stored as `filtered` and discarded)

1. Mutation count outside [min_mutations=5, max_mutations=15]
2. **Unpaired cysteine** — breaks the disulfide network, hard veto

Note: the `add_wt` hard floor, glycosylation gate, and near-duplicate suppression run in the propose stage before phase1 tasks are even created (zero model loading cost there).

### 4.3 Phase1 composite score

Survivors are stored in the DB with status `phase1_done` and a `phase1_score`:

```
phase1_score = add_wt − 0.05 × liability_score
```

This score ranks the phase1_done pool. The orchestrator uses it to inject phase2 tasks **best-first** — the most promising variants always enter phase2 before the rest.

**Phase1 does NOT emit a phase2 task.** It just writes to the DB. The orchestrator's scheduling cycle reads the ranked pool and injects `phase2_batch` tasks of `phase2_per_task` (default 50) designs each.

---

## 5. Orchestrator Scheduling Cycle (between phases)

Every 60 seconds while a round is in progress, `wait_for_round()` runs:

### 5.1 `_inject_phase2_batch(db, cfg, rnd, n)`

1. `n = phase2_max_queued − (designs already in phase2_queued)` (config: `pipeline.phase2_max_queued`, 5000 in the production config; `phase2_batch_size` is the per-cycle cap)
2. `db.top_phase1_ready(n)` — top designs by `phase1_score DESC` with status `phase1_done`
3. Designs are chunked into groups of `pipeline.phase2_per_task` (default 50) and each chunk is enqueued as ONE **`phase2_batch`** task (`INSERT OR IGNORE`, so re-injection is a no-op); every design in the chunk is set to `phase2_queued`
4. Calls `keep_pilots()` to top up GPU pilots (demand-driven, capped at `sites.<site>.max_gpu_pilots`)

### 5.2 `_inject_refinements(db, cfg, rnd, last_refined_ids)` (every 5 minutes)

1. Fetches the **top-K scored designs** from the leaderboard (default K=10)
2. For each **new winner** (not previously seeded):
   - Runs `_extend_seed()`: generates 5 new variants by extending the winner's mutations with non-overlapping beneficial singles from the landscape, sampled weighted by ΔLL
   - These are enqueued directly as **`phase1` tasks at priority=1** — they jump ahead of all exploration tasks in the queue
3. Runs `_crossover_seeds()` on the full top-K pool:
   - Takes every pair of top-K designs
   - Merges their mutation sets, resolving position conflicts in favour of the higher-scoring parent
   - Trims to max_mutations (keeping highest ΔLL singles) or extends with beneficial singles to meet min_mutations
   - Enqueues as `phase1` tasks at priority=1

### 5.3 `_check_rescan_trigger()` (every 5 minutes)

Checks for `<work_dir>/control/RESCAN`. If present, enqueues a `propose` task in rescan mode targeting the top design's FoldX mutant PDB, then deletes the trigger file.

### 5.4 `_check_stuck(db, cfg, rnd)` (every `stuck_check_interval_s`, default 600 s)

Two failure modes would otherwise leave work unfinished without any error:

| Failure | Detected by | Recovery |
|---|---|---|
| Pilot dies mid-task (walltime, `scancel`, node failure) → task stays `claimed` | `requeue_stale()` every 60 s: claim older than `task_claim_timeout_s` (6 h) | task returns to the queue |
| A `phase2_batch`/`score` task *fails*, or a variant is skipped (bad mutation string) → design stays `phase2_queued` with no task that will process it | `stuck_designs()`: `phase2_queued` for more than `stuck_design_age_s` (1800 s) **and** referenced by no queued/claimed task | back to the `phase1_done` pool, re-batched by the normal injection; counter `p2_retries` in the metrics; after `max_phase2_retries` (2) → `phase2_failed` |

Designs waiting behind a long queue are never flagged — coverage by a live task, not age alone, decides.
Top-level config keys: `stuck_action` (`requeue` default, or `warn` = report only), `stuck_design_age_s`,
`stuck_check_interval_s`, `max_phase2_retries`. Each check writes `<work_dir>/stuck_report.json`
(design counts by status, failed tasks per stage, oldest claim age, sample of stuck ids). By hand:
`python pipeline/stuck.py --db <work_dir>/state/taskdb.sqlite [--requeue] [--dry-run]` (exit 1 if stuck designs remain).

---

## 6. Stage 3 — Phase 2 (`phase2_batch`)

**Where**: GPU pilot
**Purpose**: full multi-signal scoring of the best phase1-ranked survivors

The orchestrator only ever enqueues **`phase2_batch`** tasks (`stages.phase2_batch`): one task scores
`phase2_per_task` (default 50) variants, so every model is loaded once per task and FoldX runs one
`BuildModel` for the whole chunk. Variants are grouped by the parent PDB they were mutated from (the
landscape registry resolves WT vs. rescan parents), and each group runs:

| Step | Signal(s) | Notes |
|---|---|---|
| Thread A, per group: FoldX `BuildModel` (CPU) | `ddg_bind`, `ddg_stab_foldx` | standalone binary (`sites.<site>.foldx_binary` / `BL_FOLDX_BINARY`); RepairPDB cached per campaign; mutant PDBs saved under `<work_dir>/foldx/mutants/` |
| Thread B, per group: ThermoMPNN batch | `ddg_stab` | per-single ΔΔG summed additively; loads `TransferModel` directly (no pytorch_lightning) |
| Thread B2, per group (unless `pipeline.use_stabddg: false`): StaB-ddG batch | `stabddg` | binding ΔΔG = folding ΔΔG(complex) − folding ΔΔG(antibody side) − folding ΔΔG(antigen side), fine-tuned ProteinMPNN, 20 Monte-Carlo samples; handles multi-mutants natively; positive = weaker binding (`tools/StaB-ddG` submodule, ships its checkpoint) |
| Thread C, all variants: AbNatiV batch | `ab_nativeness` | VH only (`parent.vh_length`); needs `hmmscan` on PATH (provided by the env) |
| Thread C, all variants: ESM-2 batch | `esm2_pll` = `plm_ll` | `esm2_t30_150M_UR50D` (the 650M model is not cached on the cluster) |
| After FoldX/ThermoMPNN: ESM-IF batch | `esmif_ll` | one model load per shard; **primary affinity ranker** (good binder/non-binder classifier, coarse fine-ranker; see `docs/BENCHMARK.md`) |
| After ESM-IF: ProteinMPNN batch | `proteinmpnn_ll` | secondary affinity ranker; 8-pass seed averaging, designed-chain-first order (`tools/ProteinMPNN` submodule) |

Optional: with `pipeline.use_backbone_relax: true`, each FoldX mutant is relaxed with a PyRosetta
mobile-window FastRelax (persistent server, optional `BL_ROSETTA_PYTHON`) and ESM-IF/ProteinMPNN
score the relaxed mutant per variant instead of in batch. Off by default.

Each variant leaves as one **`score`** task carrying all finite metrics plus `ensemble_spread_wt`,
`wt_score` and the FoldX mutant PDB path. Failed tools simply leave their key absent.

**Two campaign modes** (`objectives.filters.plausibility_min_percentile`):

- **Landscape** (`0.0`): the propose-stage landscape batch scores ESM-IF (+ ProteinMPNN) only — fast, used for the initial DMS rounds (tens of thousands of designs).
- **Per-variant / refine** (`> 0`, default 0.20): the full ensemble above. Refinement variants (`origin: extend_seed`/`crossover`) always get the full ensemble.

**Not computed** (keys never present, so scoring renormalizes and the matching gates are inactive):
`iptm`/`af2_pae`/`boltz_ptm` (Boltz disabled — MSA server unreachable; code kept), `epitope_dsasa`
(FreeSASA not wired), `tap_flags`, `humanness`. GearBind was removed entirely.

> The older per-variant `stages.phase2` (same signals, one design per task, FoldX + sequence signals in
> parallel threads) is still in the code and worker role list but is no longer enqueued by the orchestrator.

---

## 7. Stage 4 — Score

**Where**: CPU pilot
**Purpose**: Finalize the composite score and write the leaderboard row

1. Computes `ensemble_spread` — the standard deviation of all normalised affinity signal votes (ESM-IF, ProteinMPNN, ddg_bind, etc.). Low spread = all signals agree = robust prediction.
2. Calls `scoring.score(metrics, weights)` to compute the composite (see §8)
3. Calls `db.upsert_design(...)` with `status="scored"` — the design is now in the leaderboard

---

## 8. Scoring (`pipeline/scoring.py`)

![Scoring ensemble](figures/fig2_scoring_ensemble.png)

All signals pass a `_finite()` gate first — None/NaN/inf are **absent**, never treated as data. A missing or failed tool is renormalized out, not silently scored as perfect.

### Normalisation

Each signal is mapped to [0, 1] via `_norm(x, lo, hi)` where `lo` and `hi` are empirically calibrated ranges. Inverting `lo > hi` makes lower-is-better signals (like `ddg_bind`) map correctly.

| Signal | Range (lo → hi) | Notes |
|---|---|---|
| `esmif_ll` | −2.5 → −0.5 | complex log-likelihood |
| `proteinmpnn_ll` | −2.5 → −0.5 | complex log-likelihood |
| `ddg_bind` | +3.0 → −6.0 | FoldX binding ΔΔG; inverted (negative = tighter) |
| `iptm` | 0.4 → 0.9 | Boltz complex ipTM — absent (Boltz disabled) |
| `stabddg` | +3.0 → −1.0 | StaB-ddG binding ΔΔG; inverted (negative = tighter); range from the replay distribution (5th pct −0.5, median +0.2, 95th pct +6) |
| `ddg_stab` / `ddg_stab_foldx` | +3.0 → −3.0 | stability ΔΔG; inverted |
| `plausibility` | −1.0 → −0.4 | AntiBERTa2 LL — computed in phase1 (not in propose) |
| `plm_ll` | −4.0 → −1.0 | ESM-2 PLL |
| `ab_nativeness` | 0.5 → 0.95 | AbNatiV score |

### Axis aggregation

- **Affinity** (weight 0.50): mean of all available affinity votes. ESM-IF and ProteinMPNN count **double** (primary rankers per AbBiBench benchmark); `ddg_bind` and `stabddg` count once. `stabddg` is absent when `pipeline.use_stabddg` is false or the tool fails; absent signals are skipped, never faked.
- **Expression** (weight 0.25): mean of plausibility + ESM-2 PLL
- **Stability** (weight 0.15): mean of ThermoMPNN `ddg_stab` + FoldX `ddg_stab_foldx`
- **Developability** (weight 0.10): AbNatiV nativeness (TAP flags would join it but are not computed in real mode)

### Final composite

```
score = Σ(weight_i × axis_i) / Σ(weight_i over present axes)
```

Missing axes are excluded and weights renormalize — a failed tool never contaminates the score.

---

## 9. Selection (`pipeline/selection.py`)

Run post-hoc on the finished leaderboard to choose a submission slate:

### `robust_select(variants, k=12)`

1. Computes `robust_score = score − 0.5 × ensemble_spread` — penalises designs where signals disagree
2. Flags structurally disrupted variants (`boltz_ptm < 0.7` or `af2_pae > 20` or `iptm < 0.4`) — currently **passive**: none of those keys is computed
3. Drops disrupted variants, returns top-k by robust_score

### `portfolio_select(variants, k=12, gate_fraction=0.4)`

Builds a diversity-spread, **gate-aware** slate:

1. **Affinity best**: greedy diversity selection — always accept the next-best design unless its mutation set has Jaccard similarity > 0.7 with an already-accepted design
2. **Gate-safe**: designs ranked by an optional external-screening proxy (`af2_pae` + `af2_ptm` + `esm2_pll`), for setups where a service pre-screens designs with AF2/ESM-2 metrics before testing them. These metrics are tracked but kept out of the affinity score.
3. Slate = union of gate-safe (40%) + affinity-best (60%), capped at 12, deduplicated

---

## 10. Evolution Loop

![Two-phase campaign strategy](figures/fig3_campaign_strategy.png)

The pipeline is not a one-shot screen. Rounds repeat and each feeds the next:

```
Round 0 (explore):
  DMS scan → ~10,000 combos → phase1 filter → ~1,500 phase1_done
  phase2_batch scores the top designs (50 per task)
  Best winners emerge

Round 1+ (exploit):
  seed_round() → new explore propose task (re-samples from cached landscape)
  _inject_refinements() every 5 min:
    For each new winner:
      extend_seed() → 5 new variants (seed + extra beneficial singles)
      crossover()   → up to 20 variants (merge mutation sets from pairs of winners)
    All at priority=1 → jump the queue ahead of explore tasks
  Refinement variants get full per-variant phase2 scoring
  New winners emerge → feed next refinement cycle

RESCAN (manual trigger):
  touch control/RESCAN → DMS re-scan on the best mutant's FoldX structure
  Updates singles_landscape.jsonl with epistatic background
  All future extend_seed/crossover uses the updated landscape
```

Re-DMS-scanning is not automatic. The singles landscape is computed from the WT parent once and reused. The underlying assumption — that beneficial WT-background singles remain beneficial in multi-mutant backgrounds — is empirically supported for this scFv (additive ΔLL holds). Trigger RESCAN manually if winners plateau and epistasis is suspected.

---

## 11. Control Mechanisms

All in `<work_dir>/control/`:

| Action | How |
|---|---|
| Pause the campaign | `touch control/PAUSE` (delete to resume) |
| Stop cleanly | `touch control/STOP` |
| Inject a variant | Drop a `.pdb` or `.fasta` into `control/seeds/` — auto-ingested as a refine seed next round |
| Reweight objectives | Edit `control/priorities.yaml` — re-read every round, no restart needed |
| Re-DMS-scan on best mutant | `touch control/RESCAN` (optionally write a design-ID prefix to target a specific variant) |

`priorities.yaml` overlays on top of `campaign.yaml` — change `explore_fraction`, objective weights, or `focus_note` in real time while pilots are running.

---

## 12. Models and Roles

Central rule: **inverse folding = affinity; antibody LMs = plausibility only. Never rank on a single proxy.**

| Model | Role | Status |
|---|---|---|
| **ESM-IF** | Primary proposer (DMS) + primary affinity ranker (complex LL). Base ESM-IF, NOT AntiFold (antibody-finetuned = catastrophic forgetting, ranked worse in AbBiBench). | ✓ live |
| **ProteinMPNN** | Secondary affinity ranker (complex LL). Submodule `tools/ProteinMPNN`, run with the bindopt interpreter. | ✓ live |
| **AntiBERTa2** | `plausibility` (antibody-LM LL, expression axis). Computed in **phase1**; removed only as a propose-stage pre-filter (`add_wt` is the better, free gate). Plausibility only — never affinity. | ✓ live (phase1) |
| **ESM-2** | `esm2_pll` / `plm_ll` expression signal + optional external-screening proxy. 150M model (650M not cached). | ✓ live (phase2) |
| **ThermoMPNN** | `ddg_stab` stability ΔΔG (summed additively). Submodule `tools/ThermoMPNN` (ships its checkpoint). | ✓ live |
| **StaB-ddG** | `stabddg` binding ΔΔG (MIT, Deng et al.). Submodule `tools/StaB-ddG` (ships `model_ckpts/stabddg.pt`), run with the bindopt interpreter. On by default (`pipeline.use_stabddg: false` turns it off); antibody side = optimised chain + `parent.light_chain`, antigen side = `target.antigen_chain`. | ✓ live (default on) |
| **AbNatiV** | `ab_nativeness` VH nativeness (developability). Needs `hmmscan` (in the env). | ✓ live |
| **FoldX 5.1** | `ddg_bind` + `ddg_stab_foldx`. Standalone licensed binary. RepairPDB cached per campaign. | ✓ live (if binary configured) |
| **Boltz 2.x** | `boltz_ptm` / `iptm` / PAE disruption gate. Disabled: MSA server unreachable on the cluster (5-min waits, always `None`). Code + optional `BL_BOLTZ_PYTHON` kept. | ✗ disabled |
| **GearBind** | **Removed.** PyRosetta init per call, checkpoints failed → always `None`. | ✗ removed |
| **PyRosetta** | One-time input relax (`slurm/relax_input.sbatch`) and optional window relax (`use_backbone_relax`). Only extra interpreter outside the env (`BL_ROSETTA_PYTHON`). | optional |
| **FreeSASA** | `epitope_dsasa`. Not wired. | ✗ None |

---

## 13. Data Flow Summary

```
campaign.yaml  (+ control/priorities.yaml, re-read every round)
     │
     ▼
orchestrator.py ─────────────────────────────────────────────────────────────┐
     │                                                                        │
     │ seed_round()                           scheduling cycle (60 s)         │
     │ → enqueue propose tasks                → _inject_phase2_batch()        │
     │                                        → _inject_refinements()         │
     │                                        → _check_rescan_trigger()       │
     │                                        → _check_stuck() + requeue_stale│
     │                                                                        │
     ▼                                                                        │
taskdb.sqlite ◄──────── worker.py (GPU pilot) ──────────────────────────────►│
     │                        │                                               │
     │                   [propose]                                            │
     │                  ESM-IF DMS scan (dms_scan.py)                         │
     │                  Combo sampling from landscape                         │
     │                  add_wt hard floor (free, no model load)               │
     │                  Liability hard gates (pure Python)                    │
     │                  Near-duplicate suppression (Jaccard vs leaderboard)   │
     │                  → phase1 tasks                                        │
     │                        │                                               │
     │                   [phase1]                                             │
     │                  Sequence liability rules                              │
     │                  Hard gates (mut count, unpaired Cys)                  │
     │                  → phase1_done pool (ranked by phase1_score)           │
     │                        │                                               │
     │              orchestrator injects                                      │
     │              top-N as phase2_batch tasks                               │
     │                        │                                               │
     │                   [phase2_batch]                                       │
     │                  FoldX BuildModel ──── ddg_bind, ddg_stab_foldx        │
     │                  (Rosetta relax: only if use_backbone_relax)           │
     │                  ESM-IF           ──── esmif_ll          (PRIMARY)     │
     │                  ProteinMPNN      ──── proteinmpnn_ll    (SECONDARY)   │
     │                  ESM-2            ──── esm2_pll                        │
     │                  ThermoMPNN       ──── ddg_stab                        │
     │                  AbNatiV          ──── ab_nativeness                   │
     │                  → score tasks                                         │
     │                        │                                               │
     │              worker.py (CPU pilot)                                     │
     │                   [score]                                              │
     │                  Composite scoring (renormalized over present axes)    │
     │                  ensemble_spread                                       │
     │                  → designs.status = "scored"                           │
     │                                                                        │
     ▼                                                                        │
leaderboard.csv (written at round end)                                        │
     │                                                                        │
     ▼                                                                        │
selection.py                                                                  │
  robust_select()    → penalise spread, gate disrupted variants               │
  portfolio_select() → diversity-spread, gate-aware submission slate ─────────┘
```

---

## 14. File Map

| Path | Purpose |
|---|---|
| `bindopt` (shim) → `pipeline/bindopt.py` | One CLI: `init`, `doctor`, `run`, `status`, `report`, `stop`/`pause`/`resume`, `demo` |
| `pipeline/config_check.py` | Config validation against the input files (used by the orchestrator, `bindopt`, standalone) |
| `pipeline/orchestrator.py` | Round loop, scheduling cycle, control channel, pilot top-up (SLURM or local workers) |
| `pipeline/worker.py` | Pilot that drains the task queue |
| `pipeline/taskdb.py` | SQLite work queue + leaderboard |
| `pipeline/stages.py` | propose → phase1 → phase2 → score implementations |
| `pipeline/models.py` | Model layer (ESM-IF, ProteinMPNN, FoldX, ThermoMPNN, AbNatiV, ESM-2, AntiBERTa2; Boltz kept but disabled) |
| `pipeline/scoring.py` | Multi-objective weighted score, signal normalisation |
| `pipeline/selection.py` | Robust + gate-aware portfolio selection |
| `pipeline/common.py` | Config loading, control-channel helpers, `tool_python()` / `tool_env()` (single-env wiring), `site_cfg()` |
| `pipeline/fetch_weights.py` | One-time weight download + install check |
| `pipeline/verify_real.py` | Runs every real model once on a tiny input (real-mode install check) |
| `pipeline/stuck.py` | CLI: report / recover designs stuck in `phase2_queued` |
| `pipeline/reinject_thermompnn.py` | Re-queue scored designs that are missing `ddg_stab` |
| `environment.yml` | The single `bindopt` conda env |
| `pipeline/selftest.py` | Mock-mode loop-integrity regression gate |
| `tools/scripts/dms_scan.py` | ESM-IF DMS proposer (singles + combos) |
| `tools/scripts/complex_ll_esmif.py` | Per-variant ESM-IF complex LL scorer |
| `tools/scripts/complex_ll_proteinmpnn.py` | Per-variant ProteinMPNN complex LL scorer |
| `tools/scripts/batch_complex_ll.py` | Batched ESM-IF complex LL (one model load per shard) |
| `tools/scripts/batch_stabddg.py` | StaB-ddG binding ΔΔG for many variants of one complex (skips a variant whose wild-type residue does not match) |
| `tools/scripts/thermompnn_stability.py` | ThermoMPNN per-mutation stability ΔΔG |
| `tools/scripts/abnativ_score.py` | AbNatiV VH nativeness |
| `tools/scripts/esm2_pll.py` | ESM-2 pseudo-log-likelihood |
| `tools/scripts/boltz_iptm.py` | Boltz single-chain scFv pTM (disabled) |
| `tools/ProteinMPNN`, `tools/ThermoMPNN`, `tools/StaB-ddG` | git submodules (tool code + weights) |
| `config/example.yaml` | Annotated template for a new campaign |
| `examples/egfr_scfv/` | The worked example: `campaign.yaml` (full config, default for all scripts), `demo.yaml` (small real run for `bindopt demo`), input complex + FASTAs, `measured_kd/`, README walkthrough |
| `campaigns/<name>/` | Per-campaign config + FASTAs written by `bindopt init` (git-ignored) |
| `tools/README.md` | What lives in `tools/` and how it is located (`BL_SCRIPTS`, `BL_*_DIR`) |
| `slurm/orchestrator.sbatch` | SLURM job for the production orchestrator |
