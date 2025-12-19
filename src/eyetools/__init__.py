"""Utility functions for eye-tracking analysis on EEGEyeNet."""

from .io import get_example_file, load_example_raw, extract_gaze_dataframe
from .cleaning import (
    scale_gaze_coordinates,
    mark_valid_samples,
    find_invalid_runs,
)
from .events import get_dot_events, build_dot_trials
from .aoi import make_dot_aois
from .metrics import (
    assign_trials_to_gaze,
    add_aoi_membership,
    compute_hit_rate,
    compute_ttf_ms,
    compute_dwell_ms,
)
