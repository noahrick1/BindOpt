# measured_kd: measured affinities for validating the scorer

Real, public, wet-lab measurements of EGFR-binding scFvs. They are the **yardstick** for
`pipeline/calibrate.py`, and for nothing else.

## Rules

- **Validation only.** Never train a model on these files, and never tune the scorer until it reproduces them: they
  stop being a test the moment they become training data.
- **Do not seed a campaign with them** (do not drop them into `control/seeds/`) and do not offer them as new designs:
  they are public, known binders.

## Files

| File | Rows | What it is |
|---|---|---|
| `cradle_followups.csv` | 12 | Twelve follow-up variants of the example scFv in `../antibody.fasta`, all strong binders (median KD about 0.4-5 nM). The mutation list is the `name` (underscore-joined, e.g. `K5Q_N70S_K71R_...`, relative to the parent). Question it answers: *can the scorer order strong binders?* |
| `filtered_scfvs.csv` | 36 | scFvs from several designers: 10 binders and 26 non-binders; 7 carry a measured KD (1.4-2310 nM). Question it answers: *can the scorer separate binders from non-binders?* |

## Reading the files

KD and binding labels are inside the JSON `evaluations` column, not flat columns. Each row's `evaluations` is a
list of records `{type, metric, value, valueType, unit}`; the experimental ones include `kd` (in M), `kon`, `koff`,
`binding` (bool) and `binding_strength`. Several replicates exist per design: aggregate them (median) and call a
design a binder if its `binding` replicates are true.

```python
import csv, json, statistics
def kd_nM(evjson):
    ev = json.loads(evjson)
    ks = [e["value"] for e in ev if e["type"] == "experimental" and e["metric"] == "kd"
          and isinstance(e["value"], (int, float))]
    return statistics.median(ks) * 1e9 if ks else None     # None = no measured KD
```

## Provenance and licence

- Source: the ProteinBase collection (proteinbase.com) of the 2024 Adaptyv EGFR design competition, round 2;
  KD from BLI kinetics; retrieved 2026-05-30.
- The underlying open dataset is https://github.com/adaptyvbio/egfr_competition_2, licensed **ODbL**: attribution is
  required, keep this note with the data.
- KD depends on the assay: use it as a relative ladder for ranking, not as an absolute target.
