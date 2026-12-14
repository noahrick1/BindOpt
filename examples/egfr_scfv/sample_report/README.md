# Sample report

What `./bindopt report` writes at the end of a campaign: `report.md` (summary, warnings, suggested slate,
top 20), `top_designs.csv` (the top 20 with all signals) and `designs.fasta` (the parent and the top 20).

**These files come from `./bindopt demo --mock`: the scores and mutations are fake** (the mock loop only
exercises the plumbing, which is why the report opens with a warning). They show the layout, not what a real
run finds. A real run of `./bindopt demo --scheduler local` (about 1 h on one GPU) produces the same files
with real scores; the warning then lists whichever signals are absent, e.g. FoldX when no binary is set.

Regenerate: `./bindopt demo --mock && ./bindopt report --config examples/egfr_scfv/demo.yaml`
(the files are in `work_demo_mock/report/`).
