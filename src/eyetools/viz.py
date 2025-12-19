from __future__ import annotations

from typing import Iterable, Optional

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


def plot_gaze_scatter(
    df: pd.DataFrame,
    x_col: str = "L-GAZE-X",
    y_col: str = "L-GAZE-Y",
    valid_col: Optional[str] = "is_valid",
    title: str | None = None,
) -> None:
    """Scatter plot of gaze samples (optionally highlighting valid ones)."""
    if valid_col is not None and valid_col in df.columns:
        valid = df[df[valid_col]]
        invalid = df[~df[valid_col]]
        plt.scatter(invalid[x_col], invalid[y_col], s=2, alpha=0.2, label="invalid")
        plt.scatter(valid[x_col], valid[y_col], s=2, alpha=0.7, label="valid")
        plt.legend()
    else:
        plt.scatter(df[x_col], df[y_col], s=2, alpha=0.5)

    plt.gca().invert_yaxis()
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    if title:
        plt.title(title)
    plt.tight_layout()


def plot_trial_gaze_with_aoi(
    df_trial: pd.DataFrame,
    aoi_row: pd.Series,
    x_col: str = "L-GAZE-X",
    y_col: str = "L-GAZE-Y",
    show: bool = True,
) -> None:
    """Plot gaze samples for a single trial with AOI rectangle."""
    plt.scatter(df_trial[x_col], df_trial[y_col], s=4, alpha=0.7)
    rect = Rectangle(
        (aoi_row["x_min"], aoi_row["y_min"]),
        aoi_row["x_max"] - aoi_row["x_min"],
        aoi_row["y_max"] - aoi_row["y_min"],
        fill=False,
    )
    ax = plt.gca()
    ax.add_patch(rect)
    ax.invert_yaxis()
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"Trial {int(aoi_row['trial_id'])}")
    plt.tight_layout()
    if show:
        plt.show()
