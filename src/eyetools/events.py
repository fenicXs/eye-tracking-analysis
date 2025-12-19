from __future__ import annotations

from typing import Dict

import mne
import numpy as np
import pandas as pd


def get_dot_events(raw: mne.io.BaseRaw) -> tuple:
    """Extract dot-onset events from annotations.

    We use MNE's :func:`events_from_annotations` with a regexp that
    matches purely numeric event labels ("1", "2", ..., "27").

    Returns
    -------
    events : ndarray, shape (n_events, 3)
        MNE-style events array.
    event_id : dict
        Mapping from annotation string (e.g. "1") to integer code.
    """
    events, event_id = mne.events_from_annotations(raw, regexp=r"^[0-9]*$")
    return events, event_id


def build_dot_trials(
    events,
    event_id: Dict[str, int],
    sfreq: float,
    target_positions: Dict[str, np.ndarray],
    window_s: float = 1.0,
) -> pd.DataFrame:
    """Build a simple trial table around dot onsets.

    Each event whose label is in ``target_positions`` becomes a trial
    with a fixed duration ``window_s``.

    Parameters
    ----------
    events : ndarray, shape (n_events, 3)
        Output from :func:`mne.events_from_annotations`.
    event_id : dict
        Mapping from annotation labels to integer codes.
    sfreq : float
        Sampling frequency of the raw recording.
    target_positions : dict
        Dict mapping string event labels ("1" .. "27") to x/y
        positions (pixels) of the dots.
    window_s : float
        Length of trial window in seconds.

    Returns
    -------
    trials : DataFrame
        Columns: ``trial_id``, ``event_label``, ``event_code``, ``t_start``,
        ``t_end``.
    """
    inv_event_id = {v: k for k, v in event_id.items()}

    rows = []
    for sample, _, code in events:
        label = inv_event_id.get(code)
        if label is None:
            continue
        if label not in target_positions:
            # Not a dot stimulus
            continue
        t_start = sample / float(sfreq)
        t_end = t_start + float(window_s)
        rows.append(
            {
                "event_label": label,
                "event_code": int(code),
                "t_start": t_start,
                "t_end": t_end,
            }
        )

    trials = pd.DataFrame(rows)
    trials = trials.reset_index().rename(columns={"index": "trial_id"})
    return trials
