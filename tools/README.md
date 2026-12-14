# tools/

Model entrypoint scripts and the two third-party tool checkouts (container-packaged tools are configured under `tools:` in the campaign config, not here). The core models run in the single
`bindopt` conda env (see [`../docs/INSTALL.md`](../docs/INSTALL.md)).

```
tools/
├── scripts/          tracked — Python entrypoints called by pipeline/models.py and stages.py
├── ThermoMPNN/       git submodule (ships its own checkpoint in models/)
└── ProteinMPNN/      git submodule (ships its own weights)
```

```bash
git submodule update --init --recursive      # if you cloned without --recurse-submodules
```

Override locations with `BL_SCRIPTS`, `BL_THERMOMPNN_DIR`, `BL_PROTEINMPNN_DIR`.

---

## scripts/

Each script is run by the pipeline as `<bindopt python> tools/scripts/<script> ...` with the
environment from `common.tool_env()` (env `bin/` on `PATH`, tool checkouts exported, caches under
`$BL_CACHE`, `BL_OFFLINE=1` honoured). Scripts are plain files — editing one needs no rebuild.

| Script | Purpose | Called from |
|---|---|---|
| `dms_scan.py` | ESM-IF deep-mutational scan + combo sampling | propose |
| `batch_complex_ll.py` | batch ESM-IF complex log-likelihood (one model load per shard) | phase2 batch |
| `complex_ll_esmif.py`, `esmif_server.py` | per-variant / persistent-server ESM-IF LL | phase2 (per-variant) |
| `batch_proteinmpnn_complex_ll.py`, `complex_ll_proteinmpnn.py` | ProteinMPNN complex LL (calls `tools/ProteinMPNN`) | phase2 |
| `batch_esm2_pll.py`, `esm2_pll.py` | ESM-2 150M pseudo-LL | phase2 |
| `batch_thermompnn.py`, `thermompnn_stability.py` | ThermoMPNN ΔΔG (loads `TransferModel` directly) | phase2 |
| `batch_abnativ.py`, `abnativ_score.py` | AbNatiV VH nativeness (needs `hmmscan`) | phase2 |
| `antibody_ll.py`, `embed_seq.py` | AntiBERTa2 plausibility / embedding | phase1 |
| `rosetta_fastrelax.py`, `rosetta_relax_server.py`, `rosetta_relax_window.py` | PyRosetta relax (optional env, `BL_ROSETTA_PYTHON`) | `slurm/relax_input.sbatch`, optional phase2 |
| `boltz_iptm.py` | Boltz scoring — **disabled in the pipeline** (MSA server unreachable) | — |

## FoldX

Licensed (academic-free): <https://foldxsuite.crg.eu/>. Not bundled. Set
`sites.<site>.foldx_binary` in the campaign config or `BL_FOLDX_BINARY`.
