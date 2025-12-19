# Reports

- `project_report.md`: human-readable project write-up with embedded figures.
- `run_summary.csv`: run-level summary table (derived from processed metrics).
- `figures/`: generated PNG figures for the report.

Regenerate figures + `run_summary.csv` from the repo root:
- `conda run -n nodule-py310 python reports/make_figures.py --subject EP10 --gaze-run 1`

