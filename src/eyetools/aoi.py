from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def make_dot_aois(
    trials: pd.DataFrame,
    target_positions: Dict[str, np.ndarray],
    half_size_px: float = 50.0,
) -> pd.DataFrame:
    """Construct rectangular AOIs centered on dot locations.

    Parameters
    ----------
    trials : DataFrame
        Trial table from :func:`build_dot_trials`. Must have
        ``trial_id`` and ``event_label`` columns.
    target_positions : dict
        Mapping from event label ("1".."27") to (x, y) pixel coords.
    half_size_px : float
        Half side length of the AOI in pixels. AOI is a square of
        side ``2 * half_size_px`` centered on the dot.

    Returns
    -------
    aoi_table : DataFrame
        Columns: ``trial_id``, ``x_min``, ``x_max``, ``y_min``, ``y_max``.
    """
    rows = []
    for _, tr in trials.iterrows():
        label = str(tr["event_label"])
        pos = np.asarray(target_positions[label], dtype=float)
        x, y = pos[0], pos[1]
        rows.append(
            {
                "trial_id": tr["trial_id"],
                "x_min": x - half_size_px,
                "x_max": x + half_size_px,
                "y_min": y - half_size_px,
                "y_max": y + half_size_px,
            }
        )
    return pd.DataFrame(rows)
