from typing import List, Tuple

import pandas as pd


def scale_gaze_coordinates(
    df: pd.DataFrame,
    cols: tuple[str, str] = ("L-GAZE-X", "L-GAZE-Y"),
    factor: float | None = None,
    auto_threshold: float = 1e5,
    auto_factor: float = 1e6,
) -> pd.DataFrame:
    """Scale gaze coordinates down to sensible screen units.

    If ``factor`` is None and the max absolute value exceeds
    ``auto_threshold``, divide by ``auto_factor`` (default: 1e6) to bring
    values near the hundreds range expected by the AOI definitions.
    """
    out = df.copy()
    if factor is None:
        max_abs = out[list(cols)].abs().to_numpy().max()
        if max_abs > auto_threshold:
            factor = auto_factor
    if factor is not None and factor != 0:
        for col in cols:
            out[col] = out[col] / factor
    return out


def mark_valid_samples(
    df: pd.DataFrame,
    x_col: str = "L-GAZE-X",
    y_col: str = "L-GAZE-Y",
    validity_col: str | None = None,
    x_limits: Tuple[float, float] | None = None,
    y_limits: Tuple[float, float] | None = None,
    treat_zeros_as_invalid: bool = False,
    area_col: str | None = "L-AREA",
) -> pd.DataFrame:
    """Add an ``is_valid`` column indicating usable gaze samples.

    Heuristics used:
    - Samples with NaNs in the gaze columns are invalid.
    - If ``validity_col`` is provided, any non-zero values are treated
      as invalid (this is conservative; adjust if your export uses a
      different convention).
    - If ``x_limits``/``y_limits`` are provided, samples outside the
      specified range are marked invalid.

    Parameters
    ----------
    df : DataFrame
        DataFrame containing gaze data.
    x_col, y_col : str
        Column names for gaze position.
    validity_col : str or None
        Optional column indicating validity flags.
    x_limits, y_limits : (min, max) or None
        Optional coordinate limits. If None, no limit is applied.

    Returns
    -------
    DataFrame
        Copy of ``df`` with a new boolean column ``is_valid``.
    """
    out = df.copy()

    valid = (~out[x_col].isna()) & (~out[y_col].isna())

    if validity_col is not None and validity_col in out.columns:
        # Many eye trackers use 0 as "good" and >0 as increasingly bad.
        valid &= (out[validity_col] == 0)

    if treat_zeros_as_invalid:
        zero_mask = (out[x_col] == 0) & (out[y_col] == 0)
        if area_col is not None and area_col in out.columns:
            zero_mask &= out[area_col] == 0
        valid &= ~zero_mask

    if x_limits is not None:
        xmin, xmax = x_limits
        valid &= out[x_col].between(xmin, xmax)

    if y_limits is not None:
        ymin, ymax = y_limits
        valid &= out[y_col].between(ymin, ymax)

    out["is_valid"] = valid
    return out


def find_invalid_runs(
    df: pd.DataFrame,
    is_valid_col: str = "is_valid",
    t_col: str = "t_sec",
    min_dur_ms: float = 80.0,
) -> List[tuple]:
    """Return runs of consecutive invalid samples that look like blinks.

    Parameters
    ----------
    df : DataFrame
        Data with time and an ``is_valid`` boolean column.
    is_valid_col : str
        Column indicating valid vs invalid samples.
    t_col : str
        Time column in seconds.
    min_dur_ms : float
        Minimum duration (ms) to treat a run as a blink-like invalid
        stretch.

    Returns
    -------
    runs : list of (start_idx, end_idx, duration_ms)
        Index ranges and durations of invalid runs above threshold.
    """
    invalid = ~df[is_valid_col].values
    t = df[t_col].values

    runs: List[tuple] = []
    start = None
    for i, bad in enumerate(invalid):
        if bad and start is None:
            start = i
        elif not bad and start is not None:
            dur_ms = (t[i - 1] - t[start]) * 1000.0
            if dur_ms >= min_dur_ms:
                runs.append((start, i - 1, dur_ms))
            start = None

    if start is not None:
        dur_ms = (t[-1] - t[start]) * 1000.0
        if dur_ms >= min_dur_ms:
            runs.append((start, len(df) - 1, dur_ms))

    return runs
