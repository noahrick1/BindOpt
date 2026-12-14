# BindOpt report: cetuximab_scFv vs EGFR

Generated 2026-12-14 18:46 by bindopt 0.1.0.

> **Warning:** These are MOCK results with fake scores (`--mock`); they only show the plumbing.

> **How to read this.** BindOpt returns a shortlist of candidates to test in the lab, not a ranking of binding strength. Scores are comparable only inside this campaign, and the order inside the top group is not reliable. Test the suggested slate (diverse mutation sets), not only the top-scoring design.

## Run summary

- Parent: chain `F`, 241 residues, measured KD 9.94 nM
- Target: EGFR (antigen chain `A`)
- Designs: filtered 35, scored 165
- Signals present in the top 50: `esmif_ll`, `proteinmpnn_ll`, `stabddg`, `ddg_bind`, `ddg_stab`, `ddg_stab_foldx`, `ab_nativeness`, `plausibility`, `esm2_pll`

## Suggested slate to test (12 designs with different mutation sets)

Mean pairwise distance between the mutation sets (0 = identical, 1 = disjoint): 1.00

| # | id | score | n_mut | mutations |
|---|---|---|---|---|
| 1 | `d7423e092eb3` | 0.510 | 6 | H230F H17P V172H F17S R192N E118D |
| 2 | `4a010e861c97` | 0.703 | 7 | R123D W97K A179S K141Q W142G G105S C13F |
| 3 | `41a0fbb4f623` | 0.658 | 8 | C117Q M158G Q224S R35C F75I W225M R217K F178V |
| 4 | `9efbdb020a05` | 0.613 | 9 | I126V Q122W N188V I132I T18W S222M T38R T72V C127A |
| 5 | `6f185f81868f` | 0.599 | 7 | I34Q N228S V124T Y218H F85L R120F F93R |
| 6 | `d5acc908eb27` | 0.581 | 6 | Y35C N23S S221Q T76V D190A T122P |
| 7 | `f0d0b865cbf6` | 0.651 | 9 | S1A V49R M187A A77H L164M D105D G151C P13T E193E |
| 8 | `d4ee6c55beda` | 0.635 | 7 | A231K W121Q T181K S173C V130T S200I V207R |
| 9 | `5ad0722e50a3` | 0.566 | 9 | Q11T R104K N122Q N205C N68L Y50N T115E L159E I9H |
| 10 | `6ea0d1ee2054` | 0.624 | 8 | I129P A140I Q182K Y26P K68T L221L M79M S150M |
| 11 | `b069a375124f` | 0.619 | 11 | T134T F118G N57L I138V R10V H30L I228D N41Y F149P S99E L190D |
| 12 | `c211517f7f09` | 0.581 | 10 | Q57R W132F G167P M162K M130T R70L T139K I58G Y92T P175I |

## Top 20 by score (full table: `top_designs.csv`)

| # | id | origin | score | n_mut |
|---|---|---|---|---|
| 1 | `4a010e861c97` | esmif_dms | 0.703 | 7 |
| 2 | `41a0fbb4f623` | esmif_dms | 0.658 | 8 |
| 3 | `f0d0b865cbf6` | esmif_dms | 0.651 | 9 |
| 4 | `d4ee6c55beda` | esmif_dms | 0.635 | 7 |
| 5 | `2b301d0874d1` | esmif_dms | 0.634 | 11 |
| 6 | `6ea0d1ee2054` | esmif_dms | 0.624 | 8 |
| 7 | `a6a6662b716c` | esmif_dms | 0.620 | 5 |
| 8 | `b069a375124f` | esmif_dms | 0.619 | 11 |
| 9 | `d876879f0d14` | esmif_dms | 0.619 | 9 |
| 10 | `b9be97c8d4cf` | esmif_dms | 0.615 | 5 |
| 11 | `9efbdb020a05` | esmif_dms | 0.613 | 9 |
| 12 | `6b02de5a367c` | esmif_dms | 0.611 | 9 |
| 13 | `5c2680429fc0` | esmif_dms | 0.609 | 7 |
| 14 | `9c661fe5605f` | esmif_dms | 0.601 | 9 |
| 15 | `3965ec2e9899` | esmif_dms | 0.600 | 9 |
| 16 | `6f185f81868f` | esmif_dms | 0.599 | 7 |
| 17 | `7838e2b6339e` | esmif_dms | 0.595 | 10 |
| 18 | `cb836a761397` | esmif_dms | 0.593 | 5 |
| 19 | `3173854ff8a7` | esmif_dms | 0.588 | 10 |
| 20 | `d5acc908eb27` | esmif_dms | 0.581 | 6 |

## Files

- `top_designs.csv`: mutations and the individual signals for each design
- `designs.fasta`: the parent and each design's full sequence
