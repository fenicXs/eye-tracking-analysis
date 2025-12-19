from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from eoglearn.io.eegeyenet import get_dot_positions


def _coerce_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "t", "yes", "y"})


def load_metrics(processed_dir: Path) -> pd.DataFrame:
    all_path = processed_dir / "metrics_dots_all.csv"
    if all_path.exists():
        return pd.read_csv(all_path)

    parts: list[pd.DataFrame] = []
    for path in sorted(processed_dir.glob("metrics_*_DOTS*.csv")):
        parts.append(pd.read_csv(path))
    if not parts:
        raise FileNotFoundError(f"No metrics CSVs found in {processed_dir}")
    return pd.concat(parts, ignore_index=True)


def filter_valid_trials(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    out["trial_id"] = pd.to_numeric(out["trial_id"], errors="coerce").fillna(-1).astype(int)
    out = out[out["trial_id"] >= 0].copy()

    out["hit"] = pd.to_numeric(out["hit"], errors="coerce")
    out["TTF_ms"] = pd.to_numeric(out["TTF_ms"], errors="coerce")
    out["dwell_ms"] = pd.to_numeric(out["dwell_ms"], errors="coerce")
    out["run"] = pd.to_numeric(out["run"], errors="coerce").astype("Int64")
    out["subject"] = out["subject"].astype(str)
    return out


def compute_run_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    grp = metrics.groupby(["subject", "run"], dropna=True)
    summary = grp.agg(
        n_trials=("trial_id", "size"),
        hit_rate=("hit", "mean"),
        median_ttf_ms=("TTF_ms", "median"),
        median_dwell_ms=("dwell_ms", "median"),
    ).reset_index()

    summary["hit_rate"] = (summary["hit_rate"] * 100.0).round(1)
    summary["median_ttf_ms"] = summary["median_ttf_ms"].round(1)
    summary["median_dwell_ms"] = summary["median_dwell_ms"].round(1)
    return summary


def plot_run_summary(summary: pd.DataFrame, out_path: Path, subject: str) -> None:
    sub = summary[summary["subject"] == subject].sort_values("run")
    if sub.empty:
        raise ValueError(f"No runs found for subject {subject!r}")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(sub["run"], sub["hit_rate"], marker="o")
    axes[0].set_ylabel("Hit rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(sub["run"], sub["median_ttf_ms"], marker="o", color="#1f77b4")
    axes[1].set_ylabel("Median TTF (ms)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(sub["run"], sub["median_dwell_ms"], marker="o", color="#ff7f0e")
    axes[2].set_ylabel("Median dwell (ms)")
    axes[2].set_xlabel("DOTS run")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"{subject} DOTS runs: trial-level summary")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metric_distributions(metrics: pd.DataFrame, out_dir: Path, subject: str) -> None:
    sub = metrics[metrics["subject"] == subject].copy()
    if sub.empty:
        return

    # TTF only defined when a hit occurred; keep NaNs out of distributions.
    ttf = sub.dropna(subset=["TTF_ms"]).copy()
    dwell = sub.dropna(subset=["dwell_ms"]).copy()

    sns.set_style("whitegrid")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        data=ttf,
        x="TTF_ms",
        hue="run",
        bins=30,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.set_title(f"{subject}: Time-to-first-hit (TTF) distribution")
    ax.set_xlabel("TTF (ms)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject.lower()}_ttf_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        data=dwell,
        x="dwell_ms",
        hue="run",
        bins=30,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.set_title(f"{subject}: Dwell-time distribution")
    ax.set_xlabel("Dwell (ms)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject.lower()}_dwell_distribution.png", dpi=150)
    plt.close(fig)


def plot_gaze_density(
    gaze_csv: Path,
    out_path: Path,
    title: str,
    x_col: str = "L-GAZE-X",
    y_col: str = "L-GAZE-Y",
) -> None:
    gaze = pd.read_csv(gaze_csv)
    if "is_valid" in gaze.columns:
        gaze["is_valid"] = _coerce_bool_series(gaze["is_valid"])
        gaze = gaze[gaze["is_valid"]].copy()

    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(
        gaze[x_col].to_numpy(),
        gaze[y_col].to_numpy(),
        gridsize=55,
        cmap="viridis",
        mincnt=1,
    )
    fig.colorbar(hb, ax=ax, label="Sample count")

    pos = np.array(list(get_dot_positions().values()), dtype=float)
    ax.scatter(pos[:, 0], pos[:, 1], s=30, marker="x", color="red", label="Dot positions")

    ax.invert_yaxis()
    ax.set_xlim(0, 1000)
    ax.set_ylim(800, 0)
    ax.set_xlabel(f"{x_col} (scaled)")
    ax.set_ylabel(f"{y_col} (scaled)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trial_example(
    gaze_csv: Path,
    metrics_csv: Path,
    out_path: Path,
    subject: str,
    run: int,
    half_size_px: float = 50.0,
) -> None:
    gaze = pd.read_csv(gaze_csv)
    gaze["is_valid"] = _coerce_bool_series(
        gaze.get("is_valid", pd.Series(False, index=gaze.index))
    )
    gaze["t_sec"] = pd.to_numeric(gaze["t_sec"], errors="coerce")

    metrics = pd.read_csv(metrics_csv)
    metrics["trial_id"] = pd.to_numeric(metrics["trial_id"], errors="coerce").fillna(-1).astype(int)
    metrics = metrics[metrics["trial_id"] >= 0].copy()
    metrics["hit"] = pd.to_numeric(metrics["hit"], errors="coerce").fillna(0).astype(int)
    metrics["event_label"] = pd.to_numeric(metrics["event_label"], errors="coerce").astype("Int64")

    hit_trials = metrics[metrics["hit"] == 1].copy()
    if hit_trials.empty:
        return

    # Choose a representative "hit" trial near the median TTF (if present).
    if "TTF_ms" in hit_trials.columns:
        hit_trials["TTF_ms"] = pd.to_numeric(hit_trials["TTF_ms"], errors="coerce")
        target_ttf = float(hit_trials["TTF_ms"].median(skipna=True))
        idx = (hit_trials["TTF_ms"] - target_ttf).abs().idxmin()
        trial = hit_trials.loc[idx]
    else:
        trial = hit_trials.iloc[0]

    t_start = float(trial["t_start"])
    t_end = float(trial["t_end"])
    if pd.isna(trial["event_label"]):
        return
    label = str(int(trial["event_label"]))
    pos = get_dot_positions()[label]
    x0, y0 = float(pos[0]), float(pos[1])

    df_trial = gaze[(gaze["t_sec"] >= t_start) & (gaze["t_sec"] < t_end)].copy()

    fig, ax = plt.subplots(figsize=(6, 6))
    invalid = df_trial[~df_trial["is_valid"]]
    valid = df_trial[df_trial["is_valid"]]

    ax.scatter(invalid["L-GAZE-X"], invalid["L-GAZE-Y"], s=8, alpha=0.25, label="invalid")
    ax.scatter(valid["L-GAZE-X"], valid["L-GAZE-Y"], s=8, alpha=0.8, label="valid")

    rect = plt.Rectangle(
        (x0 - half_size_px, y0 - half_size_px),
        2 * half_size_px,
        2 * half_size_px,
        fill=False,
        linewidth=2,
        edgecolor="red",
        label="Target AOI",
    )
    ax.add_patch(rect)

    ax.invert_yaxis()
    ax.set_xlim(0, 1000)
    ax.set_ylim(800, 0)
    ax.set_xlabel("L-GAZE-X (scaled)")
    ax.set_ylabel("L-GAZE-Y (scaled)")
    ax.set_title(f"{subject} DOTS{run}: example trial {int(trial['trial_id'])}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate report figures from processed CSVs.")
    p.add_argument("--subject", default="EP10", help="Subject id (default: EP10)")
    p.add_argument(
        "--gaze-run",
        type=int,
        default=1,
        help="DOTS run number to use for gaze-based plots (default: 1)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(__file__).resolve().parents[1]
    processed_dir = root / "data" / "processed"
    out_dir = root / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics(processed_dir)
    metrics = filter_valid_trials(metrics)

    summary = compute_run_summary(metrics)
    summary.to_csv(root / "reports" / "run_summary.csv", index=False)

    plot_run_summary(summary, out_dir / f"{args.subject.lower()}_run_summary.png", args.subject)
    plot_metric_distributions(metrics, out_dir, args.subject)

    gaze_csv = processed_dir / f"gaze_{args.subject}_DOTS{args.gaze_run}.csv"
    if gaze_csv.exists():
        plot_gaze_density(
            gaze_csv,
            out_dir / f"{args.subject.lower()}_dots{args.gaze_run}_gaze_density.png",
            title=f"Gaze density ({args.subject} DOTS{args.gaze_run}; all valid samples)",
        )

        metrics_csv = processed_dir / f"metrics_{args.subject}_DOTS{args.gaze_run}.csv"
        if metrics_csv.exists():
            plot_trial_example(
                gaze_csv,
                metrics_csv,
                out_dir / f"{args.subject.lower()}_dots{args.gaze_run}_trial_example.png",
                subject=args.subject,
                run=args.gaze_run,
            )

    print(f"Wrote figures to: {out_dir}")
    print(f"Wrote run summary CSV to: {root / 'reports' / 'run_summary.csv'}")


if __name__ == "__main__":
    main()
