# EEGEyeNet DOTS eye‑tracking report

## Goal
Convert EEGEyeNet “DOTS” recordings into clean gaze samples + trial‑level metrics that describe whether (and how fast) the participant looked at the target dot, and visualize the results.

## Dataset (what we’re analyzing)
- **Task**: DOTS — a single dot appears at one of 27 fixed screen positions.
- **Events**: each dot onset is an annotation/event in the recording.
- **Trial definition used here**: a **1.0 s window** after each dot onset (`t_start` → `t_end`).

## What the pipeline produces
**Sample-level gaze (per recording)**
- `data/processed/gaze_EP10_DOTS1.csv` (EP10 run 1)
  - `t_sec`: time (seconds from start of recording)
  - `L-GAZE-X`, `L-GAZE-Y`: left-eye gaze coordinates (scaled to screen-like pixels)
  - `L-AREA`: left pupil area (0 often indicates missing)
  - `is_valid`: heuristic validity flag (bounds check + optional `(x,y,area)==0` invalidation)

**Trial-level metrics (per DOTS run)**
- `data/processed/metrics_EP10_DOTS1.csv` … `data/processed/metrics_EP10_DOTS5.csv`
  - `trial_id`: trial index (0..135). `-1` = “outside any trial” (ignore for analysis)
  - `event_label`: which dot position was shown (1..27)
  - `t_start`, `t_end`: trial window boundaries (seconds)
  - `hit`: 1 if at least one valid gaze sample landed in the target AOI during the trial
  - `TTF_ms`: time-to-first-hit (ms), from dot onset to first on-target gaze sample (NaN if no hit)
  - `dwell_ms`: total time on-target within the 1 s window (NaN if no on-target samples)

**Aggregates**
- `data/processed/metrics_dots_all.csv`: all runs stacked (subject/run columns included)
- `reports/run_summary.csv`: run-level summary derived from `metrics_dots_all.csv`

## AOI + metric definitions (plain language)
- **AOI (area of interest)**: a square centered on the true dot position (half-size = 50 px).
- **Hit**: “Did the person look at the dot at least once within 1 second?”
- **TTF**: “How long did it take to first look at the dot after it appeared?”
- **Dwell**: “How much total time was spent looking at the dot during that 1 second?”

## Results: EP10 DOTS1–DOTS5
Run-level summary (computed over `trial_id >= 0`; `TTF_ms`/`dwell_ms` medians ignore NaNs):

| run | trials | hit rate (%) | median TTF (ms) | median dwell (ms) |
|---:|---:|---:|---:|---:|
| 1 | 136 | 99.3 | 224.0 | 758.0 |
| 2 | 136 | 99.3 | 232.0 | 752.0 |
| 3 | 136 | 91.9 | 234.0 | 748.0 |
| 4 | 136 | 99.3 | 236.0 | 758.0 |
| 5 | 136 | 97.8 | 234.0 | 762.0 |

### Figures
**Run-to-run performance**

![EP10 run summary](figures/ep10_run_summary.png)

**Distributions across runs**

![EP10 TTF distribution](figures/ep10_ttf_distribution.png)

![EP10 dwell distribution](figures/ep10_dwell_distribution.png)

**Gaze spatial patterns (DOTS1)**

![EP10 DOTS1 gaze density](figures/ep10_dots1_gaze_density.png)

**Example single trial (DOTS1)**

![EP10 DOTS1 example trial](figures/ep10_dots1_trial_example.png)

## Notes / limitations (current state)
- We currently saved **full gaze samples** only for `EP10 DOTS1` (`gaze_EP10_DOTS1.csv`). Runs 2–5 have **metrics** saved, but not per-sample gaze CSVs.
- AOI/metrics are intentionally simple (fixed 1 s window; square AOI). More sophisticated fixation/saccade parsing can be added later.
- `trial_id = -1` rows are an implementation artifact (“outside trial”) and should be excluded from metrics summaries.

## How to reproduce the figures
From the repo root:
- `conda run -n nodule-py310 python reports/make_figures.py --subject EP10 --gaze-run 1`

Outputs:
- Figures → `reports/figures/`
- Summary table → `reports/run_summary.csv`

## Next steps (good “ML-ish” direction)
- **Scale up**: run `batch_process.py` for more subjects/runs to build a bigger `metrics_dots_all.csv`.
- **Feature engineering**: per-trial features like path length, velocity, dispersion, saccade count, time-on-target curve, etc.
- **Prediction**: predict `hit` (or binned `TTF_ms`) from gaze features (logistic regression / random forest / XGBoost).
- **Clustering (“strategy” discovery)**: cluster trials/runs using feature vectors (KMeans/HDBSCAN) to find common gaze strategies.
