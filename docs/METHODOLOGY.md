# Methodology: Antibody Affinity Maturation Pipeline

## Starting Point

The example optimization target is an EGFR-binding scFv (shipped in `examples/egfr_scfv/`) — a single-chain antibody fragment (VH + linker + VL fused into one 241 amino acid chain) that binds EGFR domain III with a measured affinity of 9.94 nM. The goal is to find variants with ≥5 amino acid substitutions that bind tighter. The parent structure has been Rosetta-relaxed (energy minimized with implicit solvent) to produce a geometrically clean starting point for all downstream calculations.

---

## Step 1: Mapping the Fitness Landscape (DMS Scan)

The first step asks: *which single amino acid substitutions are beneficial?*

A **deep mutational scan (DMS)** is performed using ESM-IF, an inverse folding model trained to predict the log-likelihood of an amino acid sequence given a protein backbone structure. For every position in the scFv and every possible amino acid substitution (4,820 single mutants total), it computes:

**ΔLL = LL(mutant) − LL(wild-type)**

A positive ΔLL means the model considers the substitution more compatible with the fixed backbone than the original residue — a proxy for structural fitness. ESM-IF scores the antibody in the context of the full antibody–antigen complex, so it implicitly captures interface geometry. This produces a map of which residues tolerate change and in which direction.

The DMS runs in **exploit mode**: only substitutions with ΔLL > 0 are kept. Rather than exploring neutral or destabilizing space, the pipeline focuses on combining mutations that each independently improve predicted fitness.

Linker positions (GGGGSGGGGSGGGGS connecting VH and VL) are excluded — mutating the linker disrupts the scFv fold entirely.

---

## Step 2: Combinatorial Sampling

With the set of beneficial singles identified, the pipeline samples **combinations** of 5–12 of them, weighted by ΔLL magnitude so high-scoring singles appear in more combinations. This produces a pool of proposed variants.

The key rationale: on the example scFv parent, ESM-IF ΔLL values of beneficial singles stack nearly **additively**. Combinations of beneficial singles score above the parent by the model's own measure (not a measured binding gain), and combinatorial sampling explores this additive space efficiently without needing to test all possible combinations explicitly.

---

## Step 3: Cheap Filtering (Phase 1)

Before committing expensive GPU compute, each proposed variant passes a set of fast, CPU-based filters:

- **Mutation count gate** — variants with fewer than 5 mutations are discarded (competition floor)
- **Unpaired cysteine veto** — free cysteines would form non-native disulfide bonds; hard-rejected
- **Sequence liability score** — counts deamidation motifs (NG, NS), isomerization motifs (DG, DS), glycosylation sites, hydrophobic patches, and net charge excursions, aggregated into a penalty
- **ESM-IF percentile gate** — the additive ΔLL from the DMS scan ranks each variant against the full proposed pool; low-percentile variants are deprioritized

These filters produce a **phase1 composite score** that ranks survivors. The highest-ranked variants are injected into the expensive phase2 queue first — the pipeline always works best-first.

---

## Step 4: Full Ensemble Scoring (Phase 2)

Each surviving variant receives a battery of independent structure- and sequence-based signals. These are deliberately drawn from different modalities so that their errors are uncorrelated — no single proxy can reliably rank antibody affinity, so the ensemble hedges against the weaknesses of any individual signal.

### Affinity Signals (Primary)

**ESM-IF complex log-likelihood**
ESM-IF scores the mutant sequence against the antibody–antigen complex backbone. It asks: how well does this sequence fit this binding interface geometry? Higher log-likelihood means the sequence is more compatible with the complex. It separates binders from non-binders well, but it is only a coarse ranker among already-optimized sequences: treat its output as a way to enrich a shortlist, not to order it (see `docs/BENCHMARK.md`).

**ProteinMPNN complex log-likelihood**
A second inverse folding model scoring the same complex using a different architecture and training objective. Acts as an independent vote on interface compatibility. Disagreement between ESM-IF and ProteinMPNN flags unreliable predictions and increases `ensemble_spread`.

**FoldX ΔΔG_bind**
A physics-based empirical energy function that estimates the change in binding free energy caused by the mutations. Positive ΔΔG_bind is destabilizing; negative means tighter binding. FoldX runs its own internal side-chain optimization (BuildModel) and computes the energy difference between the mutant and WT complex.

### Stability Signals

**FoldX ΔΔG_stab**
The same FoldX BuildModel run also reports the change in folding stability. Variants that bind tighter but fold worse are penalized — an antibody that misfolds cannot bind.

**ThermoMPNN ΔΔG_stab**
A neural network trained on thermostability data predicts per-mutation stability changes, summed additively across all mutations in the variant. Provides a stability estimate independent of FoldX's force field assumptions.

### Developability Signals

**AbNatiV nativeness score**
Measures how similar the VH sequence is to natural human antibody sequences using a hidden Markov model trained on observed human repertoires. Low nativeness predicts immunogenicity and poor developability — sequences too far from human germline are penalized.

**ESM-2 pseudo-log-likelihood**
A protein language model score on the isolated antibody sequence (no structure). Serves as a proxy for expressibility — sequences with low PLM scores tend to be poorly expressed. Also usable as a proxy for external screening filters that use ESM-2 scores to decide which designs get tested.

### Structure Preparation for Scoring

After FoldX generates the mutant structure, **Rosetta window relax** is applied — a local backbone and side-chain minimization within an 8 Å shell around the mutated positions. The result is a geometrically clean mutant structure, which ESM-IF and ProteinMPNN then score. This matters because both models are sensitive to backbone geometry: a FoldX-generated structure with clashing side-chains would artificially depress the inverse folding scores. FoldX's own ΔΔG calculation uses its internal minimization and is unaffected by this step.

---

## Step 5: Composite Scoring and Selection

All signals are combined into a single composite score with fixed weights:

| Axis | Weight | Signals |
|---|---|---|
| Binding | 0.50 | ESM-IF LL, ProteinMPNN LL, FoldX ΔΔG_bind |
| Expression | 0.25 | ESM-2 PLM, AbNatiV |
| Stability | 0.15 | FoldX ΔΔG_stab, ThermoMPNN |
| Developability | 0.10 | AbNatiV nativeness |

Each signal passes a finiteness gate before contributing — if a tool fails, it is absent from that axis's calculation and the remaining signals are renormalized. This prevents a single tool failure from zeroing out an entire axis.

Selection additionally penalizes **ensemble disagreement** (`ensemble_spread`): variants where ESM-IF and ProteinMPNN strongly disagree are down-weighted. A variant that both models agree is good is more likely to be a genuine improvement rather than an artifact of one model's blind spots.

---

## Step 6: Iterative Refinement

The top-K variants from each scoring cycle seed two refinement mechanisms that run continuously throughout the campaign:

**Extend-seed (hill climbing)**
Takes a winning variant's mutation set, reads the singles landscape, identifies beneficial singles not already at the variant's mutated positions, and samples extensions (adding 1–3 mutations weighted by ΔLL). This is hill climbing — starting from a known good point and nudging it further uphill on the same fitness landscape.

**Crossover (recombination)**
Takes pairs of top-K winners and merges their mutation sets — positions from variant A combined with positions from variant B, deduplicated and subsampled to stay within the 5–12 mutation constraint. This is analogous to genetic recombination: combining motifs that independently reached high scores via different paths through sequence space, on the hypothesis that they may be complementary.

Refinement variants are injected at higher priority than new exploration variants, so they are scored first. This creates a feedback loop where the best candidates continuously spawn children that are immediately evaluated.

---

## Limitations

The strategy is effective because:
- The ESM-IF DMS scan identifies beneficial mutations efficiently without needing to experimentally test each one
- Additive ΔLL on this parent means combinations of good singles reliably outperform the parent
- The multi-signal ensemble catches variants that score well on one proxy but fail others (e.g. tight-binding but unstable, or stable but non-native)

The fundamental limitation is that **no available signal can fine-rank affinity among already-optimized variants**. ESM-IF separates good binders from non-binders well but cannot reliably order variants that are all good binders. The composite score identifies a promising region of sequence space and enriches a shortlist; the order within the top candidates is not reliable until wet-lab Kd measurement (see `docs/BENCHMARK.md`).

A further limitation is the **fixed backbone assumption**: all structure-based scoring (ESM-IF, ProteinMPNN, FoldX) uses a static reference backbone. Mutations that induce backbone rearrangements — particularly near loops — will be scored less accurately than those with purely local, side-chain-dominated effects. An MD-equilibrated reference structure would capture backbone flexibility and water-mediated contacts more faithfully, at significantly higher computational cost.
