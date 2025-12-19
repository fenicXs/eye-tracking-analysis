# Eye‑Tracking Analysis with EEGEyeNet (DOTS task)

This repo builds an end‑to‑end pipeline for the **EEGEyeNet** eye‑tracking dataset (DOTS task):
download raw recordings, extract/clean gaze, reconstruct trials from dot onsets, define AOIs from true dot positions, compute trial‑level attention metrics, and generate report-ready visualizations.

## What’s done so far
- A working analysis pipeline for EEGEyeNet DOTS recordings (`main.py`, `batch_process.py`, `src/eyetools/`).
- Processed outputs for **EP10 DOTS1–DOTS5** (trial metrics) and **EP10 DOTS1** (full per-sample gaze).
- A reproducible write‑up + figures in `reports/`:
  - `reports/project_report.md`
  - `reports/make_figures.py` → `reports/figures/` + `reports/run_summary.csv`

## Quickstart
### 1) Install
Python 3.9+ recommended (tested with Python 3.10).

```bash
pip install -r requirements.txt
```

`requirements.txt` installs `eoglearn` from GitHub (`git+https://github.com/lina-usc/eog-learn.git`).

### 2) Run the single-file pipeline (example)
```bash
python main.py
```

Outputs:
- `data/processed/gaze_EP10_DOTS1.csv` (sample-level gaze)
- `data/processed/metrics_dots_example.csv` (trial-level metrics)

### 3) Process multiple runs (batch)
```bash
python batch_process.py --subjects EP10 --max-runs 5
```

Outputs:
- Per-run metrics: `data/processed/metrics_{SUBJECT}_DOTS{RUN}.csv`
- Aggregated metrics: `data/processed/metrics_dots_all.csv`

Optional (large files): also write per-run gaze CSVs
```bash
python batch_process.py --subjects EP10 --max-runs 5 --save-gaze
```

### 4) Generate the report figures
```bash
python reports/make_figures.py --subject EP10 --gaze-run 1
```

Outputs:
- `reports/figures/*.png`
- `reports/run_summary.csv`

See the write‑up: `reports/project_report.md`.

## Notebooks
Open the notebooks in this order:
1. `notebooks/01_inspect_raw.ipynb`
2. `notebooks/02_clean_gaze_and_trials.ipynb`
3. `notebooks/03_metrics_and_plots.ipynb`
4. `notebooks/04_visualizations.ipynb`

They reuse the same functions from `src/eyetools/` so logic stays consistent.

## Repository layout
```
eye-tracking-eegeyenet/
  data/
    raw/          # (optional) place raw .mat files here if you manage downloads yourself
    processed/    # cleaned gaze + trial-level metrics CSVs
  notebooks/      # exploratory analysis + visual validation
  reports/        # write-up + generated figures
  src/eyetools/   # reusable pipeline code (io/cleaning/events/aoi/metrics/viz)
  main.py         # single example run (EP10 DOTS1)
  batch_process.py# multi-run processing + aggregation
```

## Metrics (what they mean)
Per trial (1.0 s window after dot onset):
- `hit`: looked at the target AOI at least once (0/1)
- `TTF_ms`: time-to-first-hit (ms) from dot onset (NaN if no hit)
- `dwell_ms`: total time on-target within the 1 s window (ms)

Implementation details:
- AOI is a square centered on the true dot position (`half_size_px=50` by default).
- `trial_id = -1` rows mean “outside any trial window” and should be ignored in analysis.

## Notes / troubleshooting
- The dataset download happens via EOGLearn and is cached on disk (location depends on your system/MNE config). Full DOTS is large; start with small batches.
- Gaze coordinates sometimes come in a large numeric scale; the pipeline auto-scales when values are unrealistically large.
- Samples with `(x=0, y=0, area=0)` are treated as invalid by default (common missing-data pattern).

## Next steps (planned)
- Scale to more subjects/runs for stable statistics.
- Add richer gaze features (fixations/saccades, path length, velocity, early-window features).
- Train simple ML models (e.g., predict `hit`, classify “fast vs slow” trials) once enough data is processed.

## References / credits
- EEGEyeNet dataset (DOTS task) and the EOGLearn tooling used to download/load it.
- `mne` for representing raw recordings and event extraction.

For a step-by-step walkthrough, see `project_steps.txt`.
