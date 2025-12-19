from pathlib import Path
from typing import Sequence

import pandas as pd
import mne

import eoglearn


def get_example_file() -> Path:
    """Return a path to an example EEGEyeNet DOTS file.

    This function uses :func:`eoglearn.datasets.fetch_eegeyenet`.

    Depending on the version of EOGLearn, this may return either a
    directory or a direct path to ``EP10_DOTS1_EEG.mat``.
    We handle both cases defensively.
    """
    fpath = eoglearn.datasets.fetch_eegeyenet()
    fpath = Path(fpath)
    if fpath.is_dir():
        fname = fpath / "EP10_DOTS1_EEG.mat"
    else:
        fname = fpath
    return fname


def load_example_raw(preload: bool = False) -> mne.io.BaseRaw:
    """Load the example EEGEyeNet raw file using EOGLearn.

    Parameters
    ----------
    preload : bool
        Ignored; EOGLearn's loader does not accept a preload flag.

    Returns
    -------
    raw : mne.io.BaseRaw
        The loaded recording with EEG + eyetracking channels.
    """
    fname = get_example_file()
    raw = eoglearn.io.read_raw_eegeyenet(fname)
    return raw


def extract_gaze_dataframe(
    raw: mne.io.BaseRaw,
    picks: Sequence[str] = ("L-GAZE-X", "L-GAZE-Y", "L-AREA"),
) -> pd.DataFrame:
    """Extract gaze channels into a tidy DataFrame.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        The loaded EEGEyeNet recording.
    picks : sequence of str
        Channel names to keep. Defaults assume left-eye gaze and pupil.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame with a ``t_sec`` column and one column per picked
        channel.
    """
    df = raw.to_data_frame(picks=list(picks))
    # MNE uses ``time`` as the time column by default.
    if "time" in df.columns:
        df = df.rename(columns={"time": "t_sec"})
    return df
