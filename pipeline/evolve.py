#!/usr/bin/env python3
"""Evolutionary search over the existing fitness (experimental).

Pure ORCHESTRATION: nothing to train, no model, air-gapped-trivial. The mutation-set
space is too big to enumerate, so this is a population search whose fitness is the
EXISTING ensemble scorer -- crossover recombines two mutation sets (the direct
epistasis probe + the somatic-hypermutation story), mutation adds/swaps/drops a
mutation, selection keeps top-by-score with a diversity guard. Logs the population's
score distribution per generation (the "marching left" demo).

HARD ORDER (Goodhart guard): evolve ONLY on a calibrated fitness. Search amplifies
the fitness including its errors; an uncalibrated run mass-produces adversarial examples
of your scorer. Calibration (pipeline/calibrate.py) comes first.

`fitness(mut_set) -> float` (higher = better) is injected: on the cluster it wraps the
real phase1/phase2 ensemble scoring of the variant; selftest passes a synthetic fitness.
"""
from __future__ import annotations
import random
import statistics


def _jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    return 1.0 - len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0


def _select_diverse(scored, k, diversity_min):
    """Greedy: highest score first, accept only if >= diversity_min from all kept."""
    kept = []
    for muts, fit in sorted(scored, key=lambda t: t[1], reverse=True):
        if all(_jaccard(muts, k_muts) >= diversity_min for k_muts, _ in kept):
            kept.append((muts, fit))
        if len(kept) >= k:
            break
    # backfill if the diversity guard left us short
    if len(kept) < k:
        for muts, fit in sorted(scored, key=lambda t: t[1], reverse=True):
            if (muts, fit) not in kept:
                kept.append((muts, fit))
            if len(kept) >= k:
                break
    return kept[:k]


def _crossover(a, b, max_mut, rng):
    pool = list(dict.fromkeys(list(a) + list(b)))  # union, order-preserving, deduped
    rng.shuffle(pool)
    return pool[:max_mut]


def _mutate(muts, pool, min_mut, max_mut, rng):
    m = list(muts)
    op = rng.choice(["add", "swap", "drop"])
    avail = [x for x in pool if x not in m]
    if op == "add" and avail and len(m) < max_mut:
        m.append(rng.choice(avail))
    elif op == "swap" and avail and m:
        m[rng.randrange(len(m))] = rng.choice(avail)
    elif op == "drop" and len(m) > min_mut:
        m.pop(rng.randrange(len(m)))
    return list(dict.fromkeys(m))


def evolve(seed_sets, fitness, mutation_pool, *, n_gen=8, pop_size=24,
           min_mut=5, max_mut=12, diversity_min=0.2, elite=4, seed=0):
    """Run the GA. Returns (best_sets_sorted, generations_log).
    generations_log[g] = {"best", "mean", "median", "n"} of that generation's scores."""
    rng = random.Random(seed)
    pop = [list(s) for s in seed_sets] or [rng.sample(mutation_pool, min_mut)]
    log = []
    best_overall = []
    for g in range(n_gen):
        scored = [(m, fitness(m)) for m in pop]
        fits = [f for _, f in scored]
        log.append({"gen": g, "best": round(max(fits), 4), "mean": round(statistics.mean(fits), 4),
                    "median": round(statistics.median(fits), 4), "n": len(scored)})
        best_overall = sorted(set_dedup(scored + best_overall), key=lambda t: t[1], reverse=True)[:pop_size]
        parents = _select_diverse(scored, elite, diversity_min)
        # next generation: elites + crossover/mutation offspring
        nxt = [list(m) for m, _ in parents]
        while len(nxt) < pop_size:
            (a, _), (b, _) = rng.choice(parents), rng.choice(parents)
            child = _mutate(_crossover(a, b, max_mut, rng), mutation_pool, min_mut, max_mut, rng)
            if min_mut <= len(child) <= max_mut:
                nxt.append(child)
        pop = nxt
    return best_overall, log


def set_dedup(scored):
    seen, out = set(), []
    for muts, fit in scored:
        key = tuple(sorted(muts))
        if key not in seen:
            seen.add(key)
            out.append((muts, fit))
    return out


if __name__ == "__main__":  # tiny demo with a synthetic fitness
    pool = [f"A{i}V" for i in range(1, 60)]
    target = set(pool[:8])
    best, log = evolve([], lambda m: -len(target ^ set(m)), pool, seed=1)
    for row in log:
        print(row)
    print("best:", best[0])
