# `pipeline/` — the durable affinity-maturation pipeline

The long-lived code that runs the search-and-refine loop. For the conceptual
overview read [`../docs/PIPELINE.md`](../docs/PIPELINE.md) first; this file is the
per-module map.

> **Imports:** modules import each other by bare name (`import common`,
> `import models`, …) with no `sys.path` setup, so they must stay together in
> this one directory. Run entry points from the **repo root**
> (e.g. `python pipeline/orchestrator.py`).

## What you run, and what is for maintainers

Day to day you only use `./bindopt` (`bindopt.py`). The other scripts are called by it, by the
orchestrator, or are for debugging and development.

| You run these | Purpose |
|---|---|
| `../bindopt` (`bindopt.py`) | `init`, `doctor`, `run`, `status`, `report`, `stop`, `demo`, `pull`, `weights` |
| `fetch_weights.py`, `verify_real.py` | one-time weight download; check that every model really runs |
| `config_check.py`, `prep_structure.py` | validate a config against its files; fill gaps in an input structure |
| `calibrate.py`, `run_calibration.py` | optional: check the scorers on your own measured affinities |
| `selftest.py`, `smoke_test.sh` | regression gate and plumbing check, no GPU needed |

| Maintenance and development only | Purpose |
|---|---|
| `orchestrator.py`, `worker.py`, `submit_pilots.sh` | started by `bindopt run` (call them directly only for debugging) |
| `stuck.py`, `reinject_thermompnn.py` | recover designs that no task will ever score; re-queue designs that lack a signal |
| `analyze_round.py`, `review.py`, `bench_phase2.py` | post-hoc inspection and timing of a finished run |
| `evolve.py`, `combiner.py` | experimental search and learned-combiner prototypes (not used by the campaign loop) |
| `taskdb.py`, `common.py`, `models.py`, `stages.py`, `scoring.py`, `selection.py`, `structure.py`, `containers.py` | library modules (see below) |

## Orchestration & state (the loop)
| Module | Role |
|---|---|
| `bindopt.py` (+ `../bindopt` shim) | The one CLI: `init` (config from a PDB), `doctor`, `run`, `status`, `report`, `stop`/`pause`/`resume`, `demo`. Wraps the scripts below. |
| `config_check.py` | `validate_config(cfg)` → (errors, warnings): chains, lengths, FASTA vs PDB, weights, FoldX, work dir, scheduler keys. Run by the orchestrator at startup and by `bindopt doctor`. |
| `orchestrator.py` | Long-lived "brain". Validates the config, then each round: read control channel → enqueue explore propose → continuous scheduling cycle (`_inject_phase2_batch` best-first from phase1 pool, `_inject_refinements` from leaderboard top-K, `_check_stuck` requeues designs orphaned in `phase2_queued`) → demand-driven pilot top-up (SLURM pilots, or local worker subprocesses with `scheduler: local`) → drain → export `leaderboard.csv`. Does no compute. |
| `worker.py` | Pilot that claims tasks `ORDER BY priority DESC` and runs stages until walltime/queue-drain (glidein pattern). `ROLE_STAGES` splits gpu vs cpu work. |
| `taskdb.py` | Single-file SQLite: `tasks` (with `priority` column) + `designs` (with `phase1_score` column). Statuses: `phase1_done` (ranked pool), `phase2_queued` (injected). `top_phase1_ready(n)` feeds the scheduling cycle. |
| `common.py` | Config loading (overlays `control/priorities.yaml`), control-channel helpers (STOP/PAUSE/seeds), logging, `design_id`; single-env wiring: `tool_python()` / `tool_env()` (one interpreter + env for every model call), `site_cfg()`. |

## The four stages
| Module | Role |
|---|---|
| `stages.py` | Funnel pipeline. **propose**: ESM-IF DMS → cached landscape → combo sampling → three zero-model-load pre-filters (add_wt hard floor, liability hard gates, near-duplicate suppression) → phase1 tasks. No AntiBERTa2/AbNatiV/ESM-2 in propose. DMS cache validated by `singles_landscape_meta.json`. **phase1**: liability gates → stores `phase1_done` + `phase1_score` (= add_wt − 0.05×liability). Returns `[]`; orchestrator injects phase2. **phase2_batch** (what the orchestrator enqueues; `phase2_per_task` variants per task, one model load each): FoldX BuildModel, ThermoMPNN, StaB-ddG (`pipeline.use_stabddg`, default on), AbNatiV, ESM-2, ESM-IF, ProteinMPNN; PyRosetta window relax only with `use_backbone_relax`. Landscape rounds (`plausibility_min_percentile: 0`) score ESM-IF + ProteinMPNN only. The older per-variant `phase2` remains in the code but is not enqueued. |
| `models.py` | Model layer: `inverse_folding_ll` (ESM-IF/ProteinMPNN, passes `--chain` from config), `esm2_pll` (ESM-2 150M, not 650M), `thermompnn_stability` (checkpoint at `models/`, not `analysis/`), `stabddg_batch` (StaB-ddG binding ΔΔG, default on; `stabddg_chains` picks the antibody/antigen sides), `ab_nativeness` (hmmscan comes from the env, put on PATH by `tool_env()`), `foldx_scores` — all live (`boltz_iptm` disabled). Every call runs `<bindopt python> tools/scripts/<script>` with `common.tool_env()`; no containers. `antibody_plausibility` (AntiBERTa2) runs in phase1. GearBind removed entirely; Boltz kept but disabled. `epitope_dsasa` stub returns None. FoldX runs as a standalone binary — no container. |
| `scoring.py` | Multi-objective weighted score (binding_wt: 0.50, expression: 0.25, stability: 0.15, developability: 0.10). `_stability()` averages ThermoMPNN + FoldX when both present. Finite-gating so absent signals are excluded, not scored as perfect. |
| `selection.py` | Robust selection (penalize ensemble disagreement, drop disrupted) + gate-aware diversity portfolio for the submission slate. |

## Analysis & tools (post-hoc on the results table; no models retrained)
| Module | Role |
|---|---|
| `calibrate.py` | Calibrate the zero-shot ensemble vs measured KD (Spearman / AUROC). |
| `evolve.py` | Evolutionary search over the existing fitness (crossover/mutation of mutation-sets). |
| `combiner.py` | Optional learned pairwise-ranking head (trained on EXTERNAL data only; refuses the held-out set). |
| `structure.py` | Fv extraction (score variable domains, not constant) + Cβ–Cβ coupling graph. |
| `review.py` | Read-only per-stage product viewer; exports flat CSVs for the wet-lab team. |
| `analyze_round.py` | Post-round landscape distributions (WT/S492R deltas, ensemble spread). |
| `run_calibration.py` | Score the held-out calibration variants with the real ESM-IF/ProteinMPNN. |

## Verification & cluster glue
| File | Role |
|---|---|
| `selftest.py` | Hardened mock self-test (fan-out == budget, growth, score variety, model-helper units). The regression gate. |
| `smoke_test.sh` | Day-one probe + mock end-to-end loop + the self-test. |
| `submit_pilots.sh` | Idempotently top up the SLURM gpu/cpu pilot pools (called by the orchestrator). |
| `fetch_weights.py` | One-time (internet node) weight download + install check: `python pipeline/fetch_weights.py [--check]`. |
| `verify_real.py` | Real-mode install check: runs AbNatiV, ESM-2, AntiBERTa2, ThermoMPNN, ProteinMPNN and ESM-IF (plus StaB-ddG unless `pipeline.use_stabddg` is false) once on a tiny synthetic input (CPU ok, ~5 min); exit 0 only if all pass. |
| `stuck.py` | Report / recover designs stuck in `phase2_queued` with no live task (`--requeue`, `--dry-run`); the orchestrator runs the same check automatically. |

Quick check (mock, no GPU): `python pipeline/selftest.py` → `SELFTEST PASS`.
