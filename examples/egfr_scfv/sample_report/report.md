# BindOpt report: cetuximab_scFv vs EGFR

Generated 2026-12-14 20:02 by bindopt 0.1.0.

> **Warning:** FoldX is not configured: `ddg_bind` and `ddg_stab_foldx` are absent and the score uses the remaining signals (set `sites.<site>.foldx_binary` or `BL_FOLDX_BINARY`).

> **How to read this.** BindOpt returns a shortlist of candidates to test in the lab, not a ranking of binding strength. Scores are comparable only inside this campaign, and the order inside the top group is not reliable. Test the suggested slate (diverse mutation sets), not only the top-scoring design.

## Run summary

- Parent: chain `F`, 241 residues, measured KD 9.94 nM
- Target: EGFR (antigen chain `A`)
- Designs: filtered 1, scored 180
- Signals present in the top 20: `esmif_ll`, `proteinmpnn_ll`, `stabddg`, `ddg_stab`, `ab_nativeness`, `plausibility`, `esm2_pll`, `liability_score`

## Suggested slate to test (12 designs with different mutation sets)

Mean pairwise distance between the mutation sets (0 = identical, 1 = disjoint): 0.76

| # | id | score | n_mut | mutations |
|---|---|---|---|---|
| 1 | `0cc4a558ca4f` | 0.512 | 7 | N31D G54D I87A V143K I144S E187Q I192V |
| 2 | `645a761b2068` | 0.602 | 15 | N70T E105A E213R T230L K241T Q86S E215D T113V L99A R152N V143S N31T L137R S208E P149L |
| 3 | `e2ae014cb098` | 0.616 | 15 | R152N N70T V143S P149L E105A T230L Y184N E213R L99A F196Y K241T Q86S E215D N31Q L137Q |
| 4 | `4f55c1e0b5f8` | 0.597 | 12 | N70T E105A E213R T230L K241T Q86S E215D T113V L99A R152N V143S N31Q |
| 5 | `e0a8a3a398d2` | 0.577 | 5 | N70T E105A E213R T230L K241T |
| 6 | `28148c56ec9a` | 0.571 | 13 | N31T N70T L137R V143G S208E Q161A E213Q E105V I87L R152S N227A Q171M S53A |
| 7 | `20205f2937b9` | 0.568 | 12 | N70T E105A E213R T230L K241T T113V P149Q N225A N227T K183R P14A V143R |
| 8 | `dfcbb28272a0` | 0.623 | 15 | R152N N70T V143S E105A T230L N225D Y184N R179S E213R P149Q L99A N226Y I87L N227T F196Y |
| 9 | `51905e230575` | 0.622 | 15 | N70T V143K E105A K81N S188R T230L N225D R152T N166L R179S E213R P149Q N226Y I87L N227T |
| 10 | `795a89409b75` | 0.606 | 15 | N70T E105A E213R T230L K241T K81N L137R V143K P149Y R152H N166L H168S N227E S188R E215S |
| 11 | `6405e61af448` | 0.571 | 9 | N70T E105A E213R T230L K241T N31T L137R V143G S208E |
| 12 | `82a54c8cde9d` | 0.615 | 15 | R152N N70T V143S E105A K81N S188R T230L N227E N166L E213R P149Y L99A N31T K241T S148N |

## Top 20 by score (full table: `top_designs.csv`)

| # | id | origin | score | n_mut |
|---|---|---|---|---|
| 1 | `dfcbb28272a0` | crossover | 0.623 | 15 |
| 2 | `51905e230575` | crossover | 0.622 | 15 |
| 3 | `3f6c46a4bb97` | extend_seed | 0.620 | 15 |
| 4 | `5a5ba4e05cf9` | crossover | 0.617 | 15 |
| 5 | `e2ae014cb098` | crossover | 0.616 | 15 |
| 6 | `82a54c8cde9d` | crossover | 0.615 | 15 |
| 7 | `fcc0f85bd12f` | crossover | 0.615 | 15 |
| 8 | `0525e321e739` | crossover | 0.613 | 15 |
| 9 | `2376a7759c26` | extend_seed | 0.612 | 15 |
| 10 | `72f9903661c9` | crossover | 0.609 | 15 |
| 11 | `94159aeb9c57` | crossover | 0.608 | 15 |
| 12 | `e300d7c97bdb` | crossover | 0.608 | 15 |
| 13 | `434a2ef1b65e` | crossover | 0.607 | 15 |
| 14 | `795a89409b75` | extend_seed | 0.606 | 15 |
| 15 | `a39f55c9b642` | extend_seed | 0.603 | 15 |
| 16 | `e5c06de561a3` | crossover | 0.603 | 15 |
| 17 | `645a761b2068` | crossover | 0.602 | 15 |
| 18 | `23f114c179ca` | extend_seed | 0.602 | 15 |
| 19 | `605983bf2a1a` | extend_seed | 0.599 | 15 |
| 20 | `70d135c5d5d9` | crossover | 0.598 | 14 |

## Files

- `top_designs.csv`: mutations and the individual signals for each design
- `designs.fasta`: the parent and each design's full sequence
