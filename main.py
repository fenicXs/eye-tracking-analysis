"""Entry point for running the full eye-tracking pipeline on EEGEyeNet.

This script performs the following steps on a single example file:

1. Download + load an EEGEyeNet "dots" task file using EOGLearn.
2. Extract left-eye gaze (x, y, pupil area) into a DataFrame.
3. Mark valid samples heuristically.
4. Extract dot-onset events and trial structure.
5. Build AOIs around the true dot positions.
6. Assign gaze samples to trials and AOIs.
7. Compute hit rate, TTF, and dwell time per trial.
8. Save processed gaze and metrics to ``data/processed``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import mne
from eoglearn.io.eegeyenet import get_dot_positions

from src.eyetools import (
    get_example_file,
    load_example_raw,
    extract_gaze_dataframe,
    scale_gaze_coordinates,
    mark_valid_samples,
    get_dot_events,
    build_dot_trials,
    make_dot_aois,
    assign_trials_to_gaze,
    add_aoi_membership,
    compute_hit_rate,
    compute_ttf_ms,
    compute_dwell_ms,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_raw = root / "data" / "raw"
    data_processed = root / "data" / "processed"
    data_raw.mkdir(parents=True, exist_ok=True)
    data_processed.mkdir(parents=True, exist_ok=True)

    print("[1/8] Loading example EEGEyeNet raw file via EOGLearn...")
    raw = load_example_raw(preload=False)
    sfreq = float(raw.info["sfreq"])
    print(f"Sampling rate: {sfreq:.2f} Hz")  # sanity check

    print("[2/8] Extracting gaze channels to DataFrame...")
    gaze_df = extract_gaze_dataframe(raw)
    gaze_df = scale_gaze_coordinates(gaze_df)
    # Use bounds consistent with the dot positions (roughly 0..700 px)
    x_limits = (0, 1000)
    y_limits = (0, 800)

    print("[3/8] Marking valid samples...")
    gaze_df = mark_valid_samples(
        gaze_df,
        x_col="L-GAZE-X",
        y_col="L-GAZE-Y",
        x_limits=x_limits,
        y_limits=y_limits,
        treat_zeros_as_invalid=True,
        area_col="L-AREA",
    )

    # Save the cleaned gaze table early for inspection.
    gaze_out_path = data_processed / "gaze_EP10_DOTS1.csv"
    gaze_df.to_csv(gaze_out_path, index=False)
    print(f"Saved cleaned gaze samples to {gaze_out_path}")

    print("[4/8] Extracting dot events and building trial table...")
    events, event_id = get_dot_events(raw)
    tar_pos_dict = get_dot_positions()
    trials = build_dot_trials(events, event_id, sfreq, tar_pos_dict, window_s=1.0)
    print(f"Number of trials: {len(trials)}")  # sanity check

    print("[5/8] Creating AOIs around dot positions...")
    aoi_table = make_dot_aois(trials, tar_pos_dict, half_size_px=50.0)

    print("[6/8] Assigning trials and AOI membership to gaze samples...")
    gaze_with_trials = assign_trials_to_gaze(gaze_df, trials, t_col="t_sec")
    gaze_with_aoi = add_aoi_membership(gaze_with_trials, aoi_table)

    print("[7/8] Computing per-trial metrics (hit, TTF, dwell)...")
    hits = compute_hit_rate(gaze_with_aoi)
    ttf = compute_ttf_ms(gaze_with_aoi, trials)
    dwell = compute_dwell_ms(gaze_with_aoi, sfreq)

    metrics = hits.merge(ttf, on="trial_id", how="left").merge(
        dwell, on="trial_id", how="left"
    )
    metrics = metrics.merge(trials, on="trial_id", how="left")

    metrics_out_path = data_processed / "metrics_dots_example.csv"
    metrics.to_csv(metrics_out_path, index=False)
    print(f"Saved metrics to {metrics_out_path}")

    print("[8/8] Done. Inspect the CSVs in data/processed/ and consider using the \n"
          "notebooks for further exploration.")


if __name__ == "__main__":
    main()
