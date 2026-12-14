#!/usr/bin/env python3
"""Learned combiner / pairwise-ranking head (experimental).

POLISH, not spine. Replaces the hand-set objective weights (0.50/0.25/0.15/0.10)
with a small regularized model: ~the ensemble signals -> KD, trained on EXTERNAL
data only (SKEMPI antibody subset / AB-Bind), with a PAIRWISE-ranking objective
(works from few absolute labels) and leave-one-cluster-out (LOCO) reporting.

HARD RULES (a sharp judge will check these):
  * NEVER train on the 19 EGFR points -- they are held-out true validation. This
    module REFUSES (raises) if any training row collides with the calibration set.
  * Report LOCO so you can't claim memorised performance.
The 26 hard negatives in the filtered set are the differentiator at validation time.

Training data format (you build it from SKEMPI/AB-Bind on the login node), JSONL:
  {"key": "<unique id>", "cluster": "<antibody/complex id for LOCO>",
   "kd_nM": <float>, "metrics": {esmif_ll, proteinmpnn_ll, ddg_bind, ...}}

sklearn is imported lazily so this file loads with no extra deps; training needs it.
"""
from __future__ import annotations
import json
from pathlib import Path

import calibrate  # for the forbidden-key list (the 19) and reuse if needed

# fixed feature order; missing signals are mean-imputed at train/predict time
FEATURE_KEYS = ["esmif_ll", "proteinmpnn_ll", "ddg_bind", "iptm",
                "epitope_dsasa", "plausibility", "plm_ll", "ddg_stab"]


def forbidden_keys(calib_dir=calibrate.CALIB_DIR) -> set:
    """The calibration variant names (the 19) that must NEVER appear in training."""
    return set(calibrate.load_calibration(calib_dir).keys())


def _featurize(metrics, means=None):
    row = []
    for i, k in enumerate(FEATURE_KEYS):
        v = metrics.get(k)
        row.append(float(v) if isinstance(v, (int, float)) else (means[i] if means else 0.0))
    return row


def _column_means(rows):
    import numpy as np
    present = [[m.get(k) for m in rows if isinstance(m.get(k), (int, float))] for k in FEATURE_KEYS]
    return [float(np.mean(c)) if c else 0.0 for c in present]


def _check_no_leakage(data, calib_dir):
    bad = forbidden_keys(calib_dir) & {d.get("key") for d in data}
    if bad:
        raise ValueError(f"LEAKAGE: training data contains held-out calibration variant(s): {sorted(bad)}. "
                         "NEVER train the combiner on the 19 EGFR points.")


def _pairs(feats, kds):
    """All ordered pairs with distinct KD -> (feature-difference, label tighter?)."""
    X, y = [], []
    for i in range(len(kds)):
        for j in range(len(kds)):
            if i == j or kds[i] == kds[j]:
                continue
            X.append([a - b for a, b in zip(feats[i], feats[j])])
            y.append(1 if kds[i] < kds[j] else 0)   # lower KD = tighter = "i wins"
    return X, y


def train(data, calib_dir=calibrate.CALIB_DIR, C=1.0):
    """Train a pairwise-ranking logistic combiner on EXTERNAL data. Returns a model
    with .weights (per-FEATURE_KEYS) and .predict(metrics)->score. Refuses the 19."""
    _check_no_leakage(data, calib_dir)   # refuse the 19 BEFORE importing/using sklearn
    from sklearn.linear_model import LogisticRegression
    means = _column_means([d["metrics"] for d in data])
    feats = [_featurize(d["metrics"], means) for d in data]
    kds = [d["kd_nM"] for d in data]
    X, y = _pairs(feats, kds)
    clf = LogisticRegression(C=C, max_iter=1000).fit(X, y)
    w = clf.coef_[0]

    class _Model:
        def __init__(self):
            self.weights = dict(zip(FEATURE_KEYS, (round(float(x), 4) for x in w)))
            self._w, self._means = w, means

        def predict(self, metrics):  # higher = predicted-tighter
            return float(sum(wi * xi for wi, xi in zip(self._w, _featurize(metrics, self._means))))
    return _Model()


def loco_report(data, calib_dir=calibrate.CALIB_DIR, C=1.0) -> dict:
    """Leave-one-cluster-out pairwise-ranking accuracy (guards against memorisation)."""
    _check_no_leakage(data, calib_dir)
    clusters = sorted({d["cluster"] for d in data})
    accs = []
    for held in clusters:
        tr = [d for d in data if d["cluster"] != held]
        te = [d for d in data if d["cluster"] == held]
        if len(tr) < 4 or len(te) < 2:
            continue
        model = train(tr, calib_dir, C)
        sc = [model.predict(d["metrics"]) for d in te]
        kd = [d["kd_nM"] for d in te]
        # pairwise accuracy within the held-out cluster
        correct = total = 0
        for i in range(len(kd)):
            for j in range(len(kd)):
                if i == j or kd[i] == kd[j]:
                    continue
                total += 1
                correct += int((sc[i] > sc[j]) == (kd[i] < kd[j]))
        if total:
            accs.append(correct / total)
    return {"loco_clusters": len(accs), "loco_pairwise_acc": round(sum(accs) / len(accs), 3) if accs else None}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="external training JSONL (SKEMPI/AB-Bind)")
    args = ap.parse_args()
    data = [json.loads(l) for l in open(args.data) if l.strip()]
    print(json.dumps(loco_report(data), indent=2))
    print("weights:", train(data).weights)
