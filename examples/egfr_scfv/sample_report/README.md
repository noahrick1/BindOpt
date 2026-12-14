# Sample report

What `./bindopt report` writes at the end of a campaign: `report.md` (summary, warnings, suggested slate,
top 20), `top_designs.csv` (the top 20 with all signals) and `designs.fasta` (the parent and the top 20).

These files come from a real run of the demo campaign, `./bindopt demo --scheduler local` (one GPU, 1 h 15 min,
one round, 180 designs scored). The demo is deliberately small: it shows the moving parts and the output
layout, not what a full campaign finds. No FoldX binary was configured, so the report warns that the FoldX
signals are absent and the score uses the rest. The scores are model predictions, not measurements.

Without a GPU, `./bindopt demo --mock` writes the same files with fake scores (the report then opens with a
mock warning); `./bindopt report --config examples/egfr_scfv/demo.yaml` finds them in `work_demo_mock/`.
