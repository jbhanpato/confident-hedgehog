from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import random
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

"""
- Identifies three phases based on smoothed vertical rate (ft/min).

Outputs
- Prints phase segments with start/end times and durations.
- Optional parquet with per‑point labels via --save_traj_with_phase and --out_dir.
- Optional PNG plot via --plot and --plot_out_dir.
"""

@dataclass
class PhaseConfig:
    # Vertical rate thresholds (ft/min)
    roc_climb_min: float = 300.0
    roc_descent_max: float = -300.0

    # Smoothing window (samples)
    smooth_window_small: int = 5


def datetime_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def rolling_median(x: pd.Series, win: int) -> pd.Series:
    w = max(1, int(win))
    if w <= 1:
        return x
    return x.rolling(w, center=True, min_periods=max(1, w // 2)).median()


def load_flight_trajectory(dataset_root: str, flight_id: str) -> pd.DataFrame:
    p = f"{dataset_root}/flights_train/{flight_id}.parquet"
    return pd.read_parquet(p)


def rate_of_climb(df: pd.DataFrame) -> pd.Series:
    """Vertical rate in ft/min, else derive from altitude/time."""

    if "vertical_rate" in df.columns and df["vertical_rate"].notna().any():
        vr = df["vertical_rate"].astype(float).copy()
        
        if vr.isna().any():
            alt = df["altitude"].astype(float)
            ts = df["timestamp"].astype("int64") / 1e9
            dalt = alt.diff()
            dt = pd.Series(ts).diff()
            est = (dalt / dt) * 60.0
            vr = vr.fillna(est)
        return vr

    alt = df["altitude"].astype(float)
    ts = df["timestamp"].astype("int64") / 1e9
    dalt = alt.diff()
    dt = pd.Series(ts).diff()
    vr = (dalt / dt) * 60.0
    if len(vr) > 1:
        vr.iloc[0] = vr.iloc[1]
    return vr


def continuous_time_ranges(
    ts: pd.Series,
    valid_mask: pd.Series,
    start_idx: int,
    end_idx: int,
    gap_seconds: int,
):
    """identify_phases labels each continuous chunk separately (so gaps don’t merge phases) for gaps > gap_seconds."""
    n = len(ts)
    if n == 0 or start_idx >= n or end_idx < 0:
        return
    s0 = max(0, int(start_idx))
    e0 = min(n - 1, int(end_idx))
    if s0 > e0:
        return

    cur_start = None
    prev_i = None
    for i in range(s0, e0 + 1):
        if not bool(valid_mask.iloc[i]):
            if cur_start is not None and prev_i is not None and prev_i >= cur_start:
                yield (cur_start, prev_i)
            cur_start = None
            prev_i = None
            continue

        if cur_start is None:
            cur_start = i
            prev_i = i
            continue

        dt = (ts.iloc[i] - ts.iloc[prev_i]).total_seconds() if prev_i is not None else 0.0
        if dt > gap_seconds:
            if prev_i >= cur_start:
                yield (cur_start, prev_i)
            cur_start = i
        prev_i = i

    if cur_start is not None and prev_i is not None and prev_i >= cur_start:
        yield (cur_start, prev_i)

def preprocess_trajectory(
    df: pd.DataFrame,
    config: PhaseConfig = PhaseConfig(),
) -> pd.DataFrame:
    keep_cols = [
        c
        for c in df.columns
        if c
        in {
            "flight_id",
            "timestamp",
            "longitude",
            "latitude",
            "altitude",
            "vertical_rate",
            "source",
        }
    ]
    df = df[keep_cols].copy()
    df["timestamp"] = datetime_utc(df["timestamp"])
    subset_cols = ["timestamp"] + (["source"] if "source" in df.columns else [])
    df = df.sort_values("timestamp").drop_duplicates(subset=subset_cols, keep="first").reset_index(drop=True)

    # Smooth altitude and vertical rate
    df["altitude"] = df["altitude"].astype(float)
    df["roc_fpm_raw"] = rate_of_climb(df)
    df["alt_smooth"] = rolling_median(df["altitude"], config.smooth_window_small)
    df["roc_fpm"] = rolling_median(df["roc_fpm_raw"], config.smooth_window_small)
    return df


def identify_phases(
    traj: pd.DataFrame,
    config: PhaseConfig = PhaseConfig(),
    gap_seconds: int = 600,
):
    """
    Identify three phases: CLIMB, LEVEL, DESCENT - Labels each time range separately (gaps > gap_seconds form new segments)
    """
    df = preprocess_trajectory(traj, config)

    ts = df["timestamp"]
    roc = df["roc_fpm"]
    valid = ts.notna() & roc.notna()

    labels = pd.Series(index=df.index, dtype=object)
    seg_rows = []

    def phase_from_roc(v: float) -> str:
        if v >= config.roc_climb_min:
            return "CLIMB"
        if v <= config.roc_descent_max:
            return "DESCENT"
        return "LEVEL"

    for s, e in continuous_time_ranges(ts, valid, 0, len(df) - 1, gap_seconds):
        ph_vals = [phase_from_roc(float(roc.iloc[i])) for i in range(s, e + 1)]
        labels.iloc[s : e + 1] = ph_vals

        cur_phase = None
        cur_start = s
        for i in range(s, e + 1):
            p = labels.iloc[i]
            if cur_phase is None:
                cur_phase = p
                cur_start = i
                continue
            if p != cur_phase:
                t0 = df["timestamp"].iloc[cur_start]
                t1 = df["timestamp"].iloc[i - 1]
                seg_rows.append([cur_phase, cur_start, i - 1, t0, t1, (t1 - t0).total_seconds()])
                cur_phase = p
                cur_start = i
        if cur_phase is not None:
            t0 = df["timestamp"].iloc[cur_start]
            t1 = df["timestamp"].iloc[e]
            seg_rows.append([cur_phase, cur_start, e, t0, t1, (t1 - t0).total_seconds()])

    segs = pd.DataFrame(
        seg_rows,
        columns=["phase", "start_idx", "end_idx", "start_time", "end_time", "duration_s"],
    )
    return labels, segs.reset_index(drop=True), df


PHASE_COLORS = {
    "CLIMB": "#1f77b4",
    "LEVEL": "#2ca02c",
    "DESCENT": "#17becf",
}


def plot_phases(
    df_proc: pd.DataFrame,
    segments: pd.DataFrame,
    flight_id: str,
    out_path: Optional[str] = None,
    show: bool = False,
    gap_seconds: int = 600,
):
    has_xy = {"latitude", "longitude"}.issubset(df_proc.columns) and df_proc["latitude"].notna().any()
    times = df_proc["timestamp"] if "timestamp" in df_proc.columns else None

    if not has_xy and times is None:
        print("Plot skipped: no position or time data available.")
        return

    ncols = 2 if has_xy else 1
    fig, axes = plt.subplots(1, ncols, figsize=(14, 6), constrained_layout=True)
    if ncols == 1:
        axes = [axes]

    if has_xy:
        ax = axes[0]
        valid_xy = df_proc["latitude"].notna() & df_proc["longitude"].notna()
        for s, e in continuous_time_ranges(times, valid_xy, 0, len(df_proc) - 1, gap_seconds):
            if e - s >= 1:
                ax.plot(
                    df_proc["longitude"].iloc[s : e + 1],
                    df_proc["latitude"].iloc[s : e + 1],
                    color="#dddddd",
                    lw=1,
                    zorder=1,
                )
        for _, seg in segments.iterrows():
            s, e, ph = int(seg["start_idx"]), int(seg["end_idx"]), seg["phase"]
            col = PHASE_COLORS.get(ph, "#555555")
            for ss, ee in continuous_time_ranges(times, valid_xy, s, e, gap_seconds):
                if ee - ss >= 1:
                    ax.plot(
                        df_proc["longitude"].iloc[ss : ee + 1],
                        df_proc["latitude"].iloc[ss : ee + 1],
                        color=col,
                        lw=2.0,
                        zorder=2,
                    )

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Ground Track: {flight_id}")
        try:
            ax.set_aspect("equal", adjustable="datalim")
        except Exception:
            pass

    ax_alt = axes[-1] if has_xy else axes[0]
    if times is not None and "altitude" in df_proc.columns:
        valid_alt = df_proc["altitude"].notna()
        for s, e in continuous_time_ranges(times, valid_alt, 0, len(df_proc) - 1, gap_seconds):
            if e - s >= 1:
                ax_alt.plot(times.iloc[s : e + 1], df_proc["altitude"].iloc[s : e + 1], color="#dddddd", lw=1)
        for _, seg in segments.iterrows():
            s, e, ph = int(seg["start_idx"]), int(seg["end_idx"]), seg["phase"]
            col = PHASE_COLORS.get(ph, "#555555")
            for ss, ee in continuous_time_ranges(times, valid_alt, s, e, gap_seconds):
                if ee - ss >= 1:
                    ax_alt.plot(times.iloc[ss : ee + 1], df_proc["altitude"].iloc[ss : ee + 1], color=col, lw=2.0)
        ax_alt.set_xlabel("Time (UTC)")
        ax_alt.set_ylabel("Altitude [ft]")
        ax_alt.set_title("Altitude Profile by Phase")

    uniq_ph = list(segments["phase"].unique())
    if len(uniq_ph) > 0:
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], color=PHASE_COLORS.get(ph, "#555555"), lw=3, label=ph) for ph in uniq_ph]
        axes[-1].legend(handles=handles, loc="best", fontsize=8, ncol=2)

    fig.suptitle(f"Flight {flight_id} — Phases")

    if out_path:
        out_path_abs = os.path.abspath(out_path)
        os.makedirs(os.path.dirname(out_path_abs), exist_ok=True)
        fig.savefig(out_path_abs, dpi=150, bbox_inches="tight")
        print(f"Saved plot to: {out_path_abs}")
    plt.close(fig)


def run_for_flight(
    dataset_root: str,
    flight_id: str,
    save_traj_with_phase: bool = False,
    out_dir: Optional[str] = None,
    plot: bool = False,
    plot_out_dir: Optional[str] = None,
    plot_show: bool = False,
    gap_seconds: int = 600,
):
    traj = load_flight_trajectory(dataset_root, flight_id)
    labels, segments, df_proc = identify_phases(traj, gap_seconds=gap_seconds)

    traj_out = df_proc.copy()
    traj_out["phase"] = labels.values

    if save_traj_with_phase and out_dir:
        out_path = os.path.join(out_dir, f"{flight_id}.parquet")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        traj_out.to_parquet(out_path, index=False)

    if plot:
        if plot_out_dir is None:
            plot_out_dir = os.path.join("Results", "figures")
        out_png = os.path.join(plot_out_dir, f"phase_plot_{flight_id}.png")
        plot_phases(
            traj_out,
            segments,
            flight_id,
            out_path=out_png,
            show=plot_show,
            gap_seconds=gap_seconds,
        )

    return traj_out, segments

root = "C:/Users/nitya/Box/PRC-data-2025"
out_root = "Results"
gap_s = 600

out_fig = os.path.join(out_root, "figures")
out_phase = os.path.join(out_root, "phases_train")
os.makedirs(out_fig, exist_ok=True)
os.makedirs(out_phase, exist_ok=True)

fl_path = os.path.join(root, "flightlist_train.parquet")
fl = pd.read_parquet(fl_path)
ids = fl["flight_id"].dropna().astype(str).unique().tolist()
if len(ids) == 0:
    raise RuntimeError("No flight_id entries found in flightlist_train.parquet")
k = min(5, len(ids))
sample_ids = random.sample(ids, k)
print(f"Selected {k} flights: {sample_ids}")

for fid in sample_ids:
    try:
        traj, segs = run_for_flight(
            root,
            fid,
            save_traj_with_phase=True,
            out_dir=out_phase,
            plot=True,
            plot_out_dir=out_fig,
            plot_show=False,
            gap_seconds=gap_s,
        )
        print(f"- Completed {fid}: {len(segs)} segments; plot saved to {os.path.join(out_fig, f'phase_plot_{fid}.png')}")
    except Exception as e:
        print(f"- Skipped {fid} due to error: {e}")
