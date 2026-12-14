# Third-party software, weights and data

BindOpt's own code is MIT-licensed (see `LICENSE`). It orchestrates other people's tools, and **those keep
their own licences**. Some of them forbid commercial use, so the default pipeline as a whole may not be
usable commercially. Check every row for your use case before relying on it.

Status column: *verified* = the licence statement was read at the source listed; *not verified* = we could not
read a licence statement, check upstream yourself.

## Tools and model weights

| Component | Used for | Licence | Status / notes |
|---|---|---|---|
| [ESM](https://github.com/facebookresearch/esm) (ESM-IF1, ESM-2), via `fair-esm` | proposals, complex likelihood, expression signal | **Code: MIT.** Weights: not verified | The README states MIT for the source code only and names no licence for the ESM-2 or ESM-IF1 weights. The repository is now archived. Read the weight terms before commercial use. |
| [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) (submodule) | complex likelihood | MIT | verified (LICENSE in the submodule); ships its weights |
| [ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) (submodule) | stability ddG | MIT | verified (LICENSE in the submodule). Its training data (Megascale, Tsuboyama et al. 2023) is not covered by this statement. |
| [StaB-ddG](https://github.com/LDeng0205/StaB-ddG) (submodule) | binding ddG | MIT | verified (LICENSE in the submodule); ships its checkpoint |
| [AbNatiV](https://pypi.org/project/abnativ/) | VH nativeness (developability axis) | **CC BY-NC-SA 4.0, non-commercial** | verified on the PyPI page ("This software is not to be used for commercial purposes"); the PyPI text does not separate code from weights |
| [AntiBERTa2](https://huggingface.co/alchemab/antiberta2) | plausibility (expression axis) | **"other": non-commercial only** | verified on the model card ("only available for non-commercial use"); commercial use is arranged with the authors |
| [HMMER](https://github.com/EddyRivasLab/hmmer) (`hmmscan`, conda) | needed by AbNatiV | BSD-3-Clause | verified |
| [ANARCI](https://github.com/oxpig/ANARCI) (conda) | antibody numbering for AbNatiV | BSD-3-Clause (its MUSCLE copy: public domain) | verified |
| [Boltz-2](https://github.com/jwohlwend/boltz) | optional co-folding benchmark (disabled in the scoring) | MIT (code and weights) | verified (README) |
| [FoldX](https://foldxsuite.crg.eu/) | optional binding and stability ddG | proprietary; academic and commercial licences | **not redistributed**: you register, download and point `sites.<site>.foldx_binary` or `BL_FOLDX_BINARY` at your own binary |
| [PyRosetta](https://www.pyrosetta.org/home/licensing-pyrosetta) | optional backbone relaxation | free for academic and non-profit use, commercial users pay | **not redistributed** |

The conda/pip dependencies in `environment.yml` (PyTorch, PyG, transformers, biotite, biopython, scipy,
pandas, ...) carry their own, mostly permissive, licences; check them for redistribution of the container image.
The core container image holds only the environment: no weights, no FoldX, no PyRosetta.

## Data

| Dataset | Used for | Licence | Status / notes |
|---|---|---|---|
| [SKEMPI 2.0](https://life.bsc.es/pid/skempi2) | tool-level benchmark | CC BY 4.0 | verified. Not included in this repo: `benchmark/skempi_prep.py` downloads it. Cite Jankauskaite et al. 2019, Bioinformatics. |
| [AbBiBench](https://github.com/MSBMI-SAFE/AbBiBench) | pipeline-level replay | code: Apache-2.0 (repository sidebar) | data licence not verified. Not included in this repo: you download it yourself. Cite arXiv 2506.04235. |
| [EGFR design competition, round 2](https://github.com/adaptyvbio/egfr_competition_2) (Adaptyv Bio) | `examples/egfr_scfv/measured_kd/` (48 rows) | data **ODbL**, code Apache-2.0 | verified from the README. **Included in this repo**: attribution is required and the ODbL's share-alike terms apply to the database, so keep `examples/egfr_scfv/measured_kd/README.md` with the data. The ODbL text itself was not reviewed here. |
| ThermoMPNN / Megascale (Tsuboyama et al. 2023) | training data of ThermoMPNN | not verified | not included |
| AbNatiV training data (Zenodo) | training data of AbNatiV | not verified | not included |

## Papers to cite when you use a signal

ESM-IF (Hsu et al. 2022), ESM-2 (Lin et al. 2023), ProteinMPNN (Dauparas et al. 2022), ThermoMPNN (Dieckhaus
et al. 2024), StaB-ddG (Deng et al. 2025), AbNatiV (Ramon et al. 2024), AntiBERTa2, FoldX (Schymkowitz et al. 2005),
SKEMPI 2.0 (Jankauskaite et al. 2019), AbBiBench (arXiv 2506.04235). Check the exact references upstream.
