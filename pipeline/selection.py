#!/usr/bin/env python3
"""Post-hoc selection: robust selection and a diversity-spread slate.

All POST-HOC on the results table; touches no model, triggers no re-run. Each
variant is a dict: {"variant", "muts": [...], "score": float, "metrics": {...}}
where metrics carries the raw signals + ensemble_spread (+ gate metrics if logged).

Robust selection:
  * Master uncertainty for SELECTION = ensemble disagreement (ensemble_spread).
    Prefer low-disagreement (robust) designs, not just top-mean.
  * AF confidence (interface PAE / ipTM) is a RELIABILITY GATE + DISRUPTION TRIPWIRE,
    NOT an affinity ranker (affinity maturation = point mutations on a fixed fold, so
    interface PAE/ipTM sit high-and-flat). So: flag variants whose interface confidence
    tanks (structural disruption); do NOT fold AF confidence into the affinity number
    (that's the gate-metric fallacy in a Bayesian hat).

Diversity-spread portfolio:
  * Pick the slate as a PORTFOLIO: maximise P(>=1 winner) via mutation-diversity spread,
    not 12 near-identical sequences.
  * Optionally gate-aware: some designs chosen to pass an external screening filter on
    AF-PAE/pTM+ESM2-PLL (so they get tested), some chosen as genuine best-affinity.
    A selection tactic for setups with such a filter, not a headline.
"""
from __future__ import annotations


def _jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    return 1.0 - len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0


def _gate_score(m: dict):
    """External-screening gate proxy (af2 PAE/pTM + ESM2 PLL). None if not logged."""
    g = []
    if "af2_pae" in m: g.append(_clamp((20.0 - m["af2_pae"]) / 15.0))      # lower PAE better
    if "af2_ptm" in m: g.append(_clamp((m["af2_ptm"] - 0.5) / 0.4))        # higher better
    if "esm2_pll" in m: g.append(_clamp((m["esm2_pll"] + 4.0) / 3.0))      # higher better
    return sum(g) / len(g) if g else None


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def is_disrupted(m: dict, pae_max=20.0, iptm_min=0.4, ptm_min=0.7) -> bool:
    """Tripwire: antibody fold confidence tanked => mutation likely broke the scFv structure.

    boltz_ptm: pTM from single-chain scFv Boltz prediction (fold confidence, not binding).
    af2_pae / iptm: legacy complex Boltz signals, retained for backwards compatibility.
    """
    return (("boltz_ptm" in m and m["boltz_ptm"] < ptm_min) or
            ("af2_pae"   in m and m["af2_pae"]   > pae_max) or
            ("iptm"      in m and m["iptm"]       < iptm_min))


def robust_select(variants, k=12, spread_penalty=0.5):
    """Rank by robustness-adjusted score = score - spread_penalty * ensemble_spread,
    dropping structurally-disrupted variants. Returns the ranked top-k (each annotated
    with robust_score + disrupted flag). AF confidence gates/flags; it never ranks affinity."""
    ranked = []
    for v in variants:
        m = v.get("metrics", {})
        disrupted = is_disrupted(m)
        robust = v["score"] - spread_penalty * m.get("ensemble_spread", 0.0)
        ranked.append({**v, "robust_score": round(robust, 4), "disrupted": disrupted})
    ok = [v for v in ranked if not v["disrupted"]]
    ok.sort(key=lambda v: v["robust_score"], reverse=True)
    return ok[:k]


def _diverse_topk(variants, k, key, diversity_min=0.3):
    """Greedy: best by `key` first, accept only if mutation-set is diverse enough from kept."""
    kept = []
    for v in sorted(variants, key=key, reverse=True):
        if all(_jaccard(v["muts"], u["muts"]) >= diversity_min for u in kept):
            kept.append(v)
        if len(kept) >= k:
            break
    return kept


def portfolio_select(variants, k=12, gate_fraction=0.4, diversity_min=0.3):
    """A diversity-spread, gate-aware submission slate.
    Returns {"slate", "gate_safe", "affinity_best"}:
      * affinity_best: diverse top variants by our (robust) affinity score
      * gate_safe:     diverse top variants by the external-screening gate proxy (so they get tested)
    The slate is their union capped at k (gate_fraction of k reserved for gate-safe)."""
    pool = robust_select(variants, k=len(variants))  # drop disrupted, attach robust_score
    n_gate = int(round(k * gate_fraction))
    gate_ranked = [v for v in pool if _gate_score(v.get("metrics", {})) is not None]
    gate_safe = _diverse_topk(gate_ranked, n_gate,
                              key=lambda v: _gate_score(v["metrics"]), diversity_min=diversity_min)
    affinity_best = _diverse_topk(pool, k, key=lambda v: v["robust_score"], diversity_min=diversity_min)
    slate, seen = [], set()
    for v in gate_safe + affinity_best:
        key = tuple(sorted(v["muts"]))
        if key not in seen:
            seen.add(key)
            slate.append(v)
        if len(slate) >= k:
            break
    return {"slate": slate, "gate_safe": gate_safe, "affinity_best": affinity_best}
