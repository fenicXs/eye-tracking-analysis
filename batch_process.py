"""Batch process multiple EEGEyeNet DOTS recordings.

This script loops over subject/run pairs, downloads each file via EOGLearn,
runs the same gaze cleaning + trial/AOI + metrics pipeline, and writes:

- Per-run metrics CSVs to ``data/processed/metrics_{SUBJECT}_DOTS{RUN}.csv``
- (Optional) Per-run gaze CSVs to ``data/processed/gaze_{SUBJECT}_DOTS{RUN}.csv``
- One aggregated metrics CSV to ``data/processed/metrics_dots_all.csv``

Warning
-------
The full DOTS dataset can be large (dozens of GB). By default this script
processes only a small number of runs unless you pass ``--all``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

import eoglearn
from eoglearn.datasets.eegeyenet import get_subjects_runs
from eoglearn.io.eegeyenet import get_dot_positions


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eyetools import (  # noqa: E402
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


@dataclass(frozen=True)
class RunSpec:
    subject: str
    run: int


def _iter_runs(
    subjects: list[str] | None,
    max_runs: int | None,
) -> list[RunSpec]:
    subj_runs = get_subjects_runs(task="DOTS")

    items: Iterable[tuple[str, Iterable[int]]]
    if subjects:
        items = [(s, subj_runs[s]) for s in subjects if s in subj_runs]
    else:
        items = subj_runs.items()

    out: list[RunSpec] = []
    for subject, runs in items:
        for run in runs:
            out.append(RunSpec(subject=subject, run=int(run)))
            if max_runs is not None and len(out) >= max_runs:
                return out
    return out


def _resolve_mat_path(fetched: str | Path, subject: str, run: int) -> Path:
    fpath = Path(fetched)
    if fpath.is_dir():
        expected = fpath / f"{subject}_DOTS{run}_EEG.mat"
        if expected.exists():
            return expected
        mats = sorted(fpath.glob("*.mat"))
        if len(mats) == 1:
            return mats[0]
        raise FileNotFoundError(f"Could not find .mat file in {fpath}")
    return fpath


def process_one_run(
    *,
    subject: str,
    run: int,
    out_dir: Path,
    save_gaze: bool,
    overwrite: bool,
    half_size_px: float = 50.0,
    window_s: float = 1.0,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    gaze_out = out_dir / f"gaze_{subject}_DOTS{run}.csv"
    metrics_out = out_dir / f"metrics_{subject}_DOTS{run}.csv"

    if metrics_out.exists() and not overwrite:
        return metrics_out

    fetched = eoglearn.datasets.fetch_eegeyenet(subject=subject, run=run)
    fname = _resolve_mat_path(fetched, subject, run)

    raw = eoglearn.io.read_raw_eegeyenet(fname)
    sfreq = float(raw.info["sfreq"])

    gaze_df = extract_gaze_dataframe(raw)
    gaze_df = scale_gaze_coordinates(gaze_df)
    gaze_df = mark_valid_samples(
        gaze_df,
        x_limits=(0, 1000),
        y_limits=(0, 800),
        treat_zeros_as_invalid=True,
        area_col="L-AREA",
    )

    if save_gaze:
        gaze_df.to_csv(gaze_out, index=False)

    events, event_id = get_dot_events(raw)
    tar_pos = get_dot_positions()
    trials = build_dot_trials(
        events,
        event_id,
        sfreq,
        tar_pos,
        window_s=window_s,
    )
    aoi_table = make_dot_aois(trials, tar_pos, half_size_px=half_size_px)

    gaze_with_trials = assign_trials_to_gaze(gaze_df, trials, t_col="t_sec")
    gaze_with_aoi = add_aoi_membership(gaze_with_trials, aoi_table)

    hits = compute_hit_rate(gaze_with_aoi)
    ttf = compute_ttf_ms(gaze_with_aoi, trials)
    dwell = compute_dwell_ms(gaze_with_aoi, sfreq)

    metrics = hits.merge(ttf, on="trial_id", how="left").merge(
        dwell, on="trial_id", how="left"
    )
    metrics = metrics.merge(trials, on="trial_id", how="left")
    metrics.insert(0, "subject", subject)
    metrics.insert(1, "run", run)

    metrics.to_csv(metrics_out, index=False)
    return metrics_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help='Optional list of subject IDs, e.g. --subjects EP10 EP12. Default: all.',
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=5,
        help="Maximum number of runs to process (default: 5). Use --all to disable.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all available DOTS runs (can be very large).",
    )
    parser.add_argument(
        "--save-gaze",
        action="store_true",
        help="Also save per-run gaze CSVs (can consume lots of disk).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing per-run metrics files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "processed",
        help="Output directory for processed CSVs.",
    )
    args = parser.parse_args()

    max_runs = None if args.all else args.max_runs
    run_specs = _iter_runs(args.subjects, max_runs=max_runs)

    if not run_specs:
        print("No runs selected.")
        return 1

    processed_paths: list[Path] = []
    failed: list[RunSpec] = []

    print(f"Planned runs: {len(run_specs)}")
    for idx, spec in enumerate(run_specs, start=1):
        print(f"[{idx}/{len(run_specs)}] {spec.subject} run {spec.run}")
        try:
            out_path = process_one_run(
                subject=spec.subject,
                run=spec.run,
                out_dir=args.out_dir,
                save_gaze=args.save_gaze,
                overwrite=args.overwrite,
            )
            processed_paths.append(out_path)
        except Exception as exc:  # noqa: BLE001
            failed.append(spec)
            print(f"  FAILED: {exc}")

    if processed_paths:
        all_metrics = pd.concat((pd.read_csv(p) for p in processed_paths), ignore_index=True)
        agg_path = args.out_dir / "metrics_dots_all.csv"
        all_metrics.to_csv(agg_path, index=False)
        print(f"Wrote aggregated metrics: {agg_path}")

    if failed:
        print(f"Failed runs: {len(failed)}")
        for spec in failed[:20]:
            print(f"  - {spec.subject} run {spec.run}")
        if len(failed) > 20:
            print("  ...")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

