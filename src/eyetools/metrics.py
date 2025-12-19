from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def assign_trials_to_gaze(
    gaze_df: pd.DataFrame,
    trials: pd.DataFrame,
    t_col: str = "t_sec",
) -> pd.DataFrame:
    """Assign a trial id to each gaze sample based on time.

    Parameters
    ----------
    gaze_df : DataFrame
        Gaze samples with a time column ``t_col`` in seconds.
    trials : DataFrame
        Trial definitions with ``trial_id``, ``t_start``, ``t_end``.
    t_col : str
        Name of the time column in ``gaze_df``.

    Returns
    -------
    DataFrame
        Copy of ``gaze_df`` with a new integer column ``trial_id``.
        Samples outside any trial window get ``-1``.
    """
    out = gaze_df.copy()
    out["trial_id"] = -1

    # Simple loop is fine for a single recording; if needed this can be
    # vectorised with merge_asof.
    for _, tr in trials.iterrows():
        mask = (out[t_col] >= tr["t_start"]) & (out[t_col] < tr["t_end"])
        out.loc[mask, "trial_id"] = int(tr["trial_id"])
    return out


def add_aoi_membership(
    gaze_df: pd.DataFrame,
    aoi_table: pd.DataFrame,
    x_col: str = "L-GAZE-X",
    y_col: str = "L-GAZE-Y",
    valid_col: str = "is_valid",
) -> pd.DataFrame:
    """Add per-sample AOI membership for the *target* dot.

    Parameters
    ----------
    gaze_df : DataFrame
        Gaze samples with ``trial_id`` and gaze coordinates.
    aoi_table : DataFrame
        Per-trial AOI bounds, with columns ``trial_id``, ``x_min``, etc.
    x_col, y_col : str
        Column names for gaze coordinates.
    valid_col : str
        Column name for the boolean validity flag.

    Returns
    -------
    DataFrame
        Copy of ``gaze_df`` with an added boolean column ``on_target``.
    """
    out = gaze_df.merge(aoi_table, on="trial_id", how="left")

    on_target = (
        out[x_col].between(out["x_min"], out["x_max"])
        & out[y_col].between(out["y_min"], out["y_max"])
    )

    if valid_col in out.columns:
        on_target &= out[valid_col]

    out["on_target"] = on_target
    return out


def compute_hit_rate(gaze_df: pd.DataFrame) -> pd.DataFrame:
    """Compute a simple hit (0/1) per trial.

    A hit occurs when there is at least one sample with ``on_target``
    set to True for that trial.
    """
    grp = gaze_df.groupby("trial_id")["on_target"].any()
    hit = grp.astype(int).rename("hit").reset_index()
    return hit


def compute_ttf_ms(
    gaze_df: pd.DataFrame,
    trials: pd.DataFrame,
    t_col: str = "t_sec",
) -> pd.DataFrame:
    """Approximate time-to-first-hit per trial in milliseconds.

    Parameters
    ----------
    gaze_df : DataFrame
        Must contain ``trial_id``, ``on_target``, and ``t_col``.
    trials : DataFrame
        Must contain ``trial_id`` and ``t_start`` (seconds).

    Returns
    -------
    DataFrame
        Columns: ``trial_id``, ``TTF_ms``. Trials without any hit are
        omitted; you can merge with the full trial table to reinsert
        them and treat missing values as "no hit".
    """
    # Time of first on-target sample per trial.
    first_hit = (
        gaze_df[gaze_df["on_target"]]
        .groupby("trial_id")[t_col]
        .min()
        .rename("t_first_hit")
        .reset_index()
    )

    trials_idx = trials.set_index("trial_id")
    t_start = trials_idx["t_start"]

    merged = first_hit.set_index("trial_id")
    merged["t_start"] = t_start.loc[merged.index]
    merged["TTF_ms"] = (merged["t_first_hit"] - merged["t_start"]) * 1000.0
    return merged[["TTF_ms"]].reset_index()


def compute_dwell_ms(
    gaze_df: pd.DataFrame,
    sfreq: float,
) -> pd.DataFrame:
    """Compute dwell time (ms) on target AOI per trial.

    Parameters
    ----------
    gaze_df : DataFrame
        Must contain ``trial_id`` and ``on_target``.
    sfreq : float
        Sampling frequency (Hz). Dwell is computed as
        ``n_samples_on_target / sfreq``.

    Returns
    -------
    DataFrame
        Columns: ``trial_id``, ``dwell_ms``.
    """
    n_samples = (
        gaze_df[gaze_df["on_target"]]
        .groupby("trial_id")
        .size()
        .rename("n_samples_on_target")
    )
    dt_ms = 1000.0 / float(sfreq)
    dwell_ms = n_samples * dt_ms
    return dwell_ms.rename("dwell_ms").reset_index()
