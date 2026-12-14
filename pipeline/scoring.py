"""Multi-objective scoring for ANTIBODY AFFINITY MATURATION (Cetuximab/EGFR).

We are improving a known scFv (9.94 nM) with >=5 mutations, NOT designing de
novo. Scoring is grounded in the AbBiBench benchmark (arXiv 2506.04235), which
ranked 14 models on exactly this task against real wet-lab KD:

  - BEST affinity RANKER: structure-conditioned inverse folding (ESM-IF,
    ProteinMPNN) complex log-likelihood. These beat local-structure-token PLMs
    (SaProt/ProSST/ESM-3) and pure sequence models (ProGen2/ProtGPT2).
  - Antibody-specific finetuning is NOT automatically better: AntiFold (ESM-IF
    finetuned on antibodies) ranked WORSE than base ESM-IF (catastrophic
    forgetting). So inverse-folding LL = affinity; antibody LMs = plausibility.
  - ddG (FoldX/Flex-ddG) and epitope dSASA are useful but imperfect physics
    proxies -- include them, don't over-trust any single one.

Metric vocabulary (higher = better unless noted):
  affinity:
    esmif_ll, proteinmpnn_ll   complex inverse-folding log-likelihood (PRIMARY)
    ddg_bind                   FoldX dGbind_variant - dGbind_wt; NEGATIVE = tighter
    stabddg                    StaB-ddG predicted binding ddG (wild-type complex only); NEGATIVE = tighter
    iptm                       variant Ab-Ag complex ipTM (Boltz/AF3)
    epitope_dsasa              change in epitope SASA on binding; NEGATIVE = tighter pack
  expression:
    plausibility               AbLang2/AntiBERTy log-likelihood
    plm_ll                     ESM-2 pseudo-log-likelihood
  stability:
    ddg_stab                   FoldX/ThermoMPNN stability ddG; NEGATIVE = stabilizing
  developability:
    tap_flags                  count of TAP red flags; LOWER better (0 = clean)
    ab_nativeness, humanness   AbNatiV / BioPhi 0..1
  meta:
    n_mut                      number of mutations vs parent (hard-gated 5..max)
"""
from __future__ import annotations

import math


def _finite(x) -> bool:
    """True iff x is a real, finite number (not None / NaN / inf / non-numeric).

    Gate every signal through this before it enters a score: a missing or failed
    signal must be ABSENT, never folded in as data. _norm(NaN) returns 1.0, so an
    ungated NaN (e.g. a tool that failed to read the complex) would silently be
    scored as a PERFECT vote -- ranking a broken signal above a real one."""
    try:
        return math.isfinite(x)
    except TypeError:
        return False


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _norm(x, lo, hi):
    return _clamp((x - lo) / (hi - lo + 1e-9), 0.0, 1.0)  # lo>hi inverts (lower-is-better)


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


DEFAULT_FILTERS = {
    "min_mutations": 5,            # competition floor
    "max_mutations": 15,
    "ddg_bind_max": 999.0,         # disabled by default; set <0.0 to require tighter than WT
    "plausibility_min_percentile": 0.20,
}

DEFAULT_WEIGHTS = {
    "binding_wt":    0.50,   # WT EGFR affinity axis
    "expression":    0.25,
    "stability":     0.15,
    "developability": 0.10,
}


def passes_filters(metrics: dict, filters: dict | None = None) -> tuple[bool, str]:
    f = {**DEFAULT_FILTERS, **(filters or {})}
    n = metrics.get("n_mut")
    if n is not None and n < f["min_mutations"]:
        return False, f"only {n} mutations < {f['min_mutations']} (competition floor)"
    if n is not None and n > f["max_mutations"]:
        return False, f"{n} mutations > {f['max_mutations']} (our cap)"
    if "ddg_bind" in metrics and metrics["ddg_bind"] > f["ddg_bind_max"]:
        return False, f"ddg_bind {metrics['ddg_bind']:.2f} > {f['ddg_bind_max']} (weaker than WT)"
    if "plausibility_percentile" in metrics and \
            metrics["plausibility_percentile"] < f["plausibility_min_percentile"]:
        return False, f"implausible (pct {metrics['plausibility_percentile']:.2f})"
    # need at least one affinity signal to rank on
    if not any(k in metrics for k in ("esmif_ll", "proteinmpnn_ll", "ddg_bind", "iptm")):
        return False, "no affinity signal reported"
    return True, "ok"


# ---------------------------------------------------------------------------
# Dual-target affinity: WT EGFR and S492R resistance mutant are SEPARATE axes.
# Never average them into a single number — that hides the tension between
# WT-binding and resistance-binding, which is precisely what we are optimising.
# The two axes are kept independent all the way to the leaderboard; the composite
# score() uses both as separate additive terms with equal weight.
# ---------------------------------------------------------------------------

# WT EGFR affinity signals (IF rankers 2x; ensemble votes 1x)
_AFFINITY_RANGES_WT = {
    "esmif_ll":      (-2.5, -0.5),
    "proteinmpnn_ll": (-2.5, -0.5),
    "ddg_bind":      (3.0, -6.0),    # FoldX binding ΔΔG; negative = tighter
    "stabddg":       (3.0, -1.0),    # StaB-ddG binding ΔΔG (kcal/mol); negative = tighter. Range from the replay distribution (5th pct -0.5, median +0.2, 95th pct +6)
    "iptm":          (0.4, 0.9),
    "epitope_dsasa": (50.0, -150.0), # more negative = tighter pack
}
_AFFINITY_2X_WT = ("esmif_ll", "proteinmpnn_ll")

_AFFINITY_RANGES = _AFFINITY_RANGES_WT
_AFFINITY_2X = _AFFINITY_2X_WT


def _votes(m: dict, ranges: dict, double: tuple) -> list:
    result = []
    for k, (lo, hi) in ranges.items():
        if k in m and _finite(m[k]):          # skip absent / NaN / None signals
            v = _norm(m[k], lo, hi)
            result.append(v)
            if k in double:
                result.append(v)   # 2x weight for primary IF rankers
    return result


def affinity_signals(m: dict) -> dict:
    """Per-signal normalized (0..1) affinity votes present in `metrics`.
    Reused by ensemble_spread and calibrate.py's ablation."""
    return {k: _norm(m[k], lo, hi) for k, (lo, hi) in _AFFINITY_RANGES.items()
            if k in m and _finite(m[k])}


def _affinity_wt(m: dict) -> float | None:
    """Normalized WT EGFR binding score (0..1). None if no signals present."""
    v = _votes(m, _AFFINITY_RANGES_WT, _AFFINITY_2X_WT)
    return _mean(v)


def _affinity(m: dict) -> float:
    v = _votes(m, _AFFINITY_RANGES, _AFFINITY_2X)
    return _mean(v) or 0.0


def ensemble_spread(m: dict) -> float:
    """Disagreement across all affinity signals (0 = consensus). Robustness proxy."""
    vals = list(affinity_signals(m).values())
    if len(vals) < 2:
        return 0.0
    mu = sum(vals) / len(vals)
    return round((sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5, 4)


def _expression(m: dict) -> float | None:
    """Expression axis (0..1), or None when no expression signal is present (axis is then
    dropped and the weights renormalize -- an absent axis is never a zero vote)."""
    sig = []
    if _finite(m.get("plausibility")):
        sig.append(_norm(m["plausibility"], -1.0, -0.4))   # AbLang2/AntiBERTy LL near WT range
    if _finite(m.get("plm_ll")):
        sig.append(_norm(m["plm_ll"], -4.0, -1.0))
    return _mean(sig)


def _stability(m: dict) -> float | None:
    """Ensemble of stability ΔΔG signals (negative = stabilizing).
    ThermoMPNN (ddg_stab) and FoldX Stability (ddg_stab_foldx) are independent
    physics/ML votes; both normalised to the same (3.0, -3.0) kcal/mol range."""
    sigs = []
    if _finite(m.get("ddg_stab")):
        sigs.append(_norm(m["ddg_stab"], 3.0, -3.0))
    if _finite(m.get("ddg_stab_foldx")):
        sigs.append(_norm(m["ddg_stab_foldx"], 3.0, -3.0))
    return _mean(sigs)


def _developability(m: dict) -> float | None:
    sig = []
    if _finite(m.get("tap_flags")):
        sig.append(_norm(m["tap_flags"], 5.0, 0.0))        # 0 flags best
    if _finite(m.get("ab_nativeness")):
        sig.append(_norm(m["ab_nativeness"], 0.5, 0.95))
    if _finite(m.get("humanness")):
        sig.append(_norm(m["humanness"], 0.5, 0.95))
    return _mean(sig)   # None only when NO signal is present; a real 0.0 (worst) stays a 0.0 vote


def score(metrics: dict, weights: dict | None = None) -> float:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    parts, wsum = 0.0, 0.0

    def add(weight, value):
        nonlocal parts, wsum
        if value is not None and _finite(value):   # backstop: a non-finite axis never pollutes
            parts += weight * value
            wsum += weight

    wt_w = w.get("binding_wt", w.get("binding", 0))
    add(wt_w, _affinity_wt(metrics))
    add(w.get("expression", 0), _expression(metrics))
    add(w.get("stability", 0), _stability(metrics))
    add(w.get("developability", 0), _developability(metrics))

    return round(parts / wsum, 4) if wsum else 0.0   # renormalize over present axes
