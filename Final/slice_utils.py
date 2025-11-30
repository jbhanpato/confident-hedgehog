from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ALT_SLICE_BOUNDS = [(-500 + i * 1000, -500 + (i + 1) * 1000) for i in range(48)]
TIME_SLICE_PCTS = [(i * 5, (i + 1) * 5) for i in range(20)]


def _build_slice_features(
    base_df: pd.DataFrame,
    slice_bounds: List[Tuple[float, float]],
    value_cols: Dict[str, str],
    prefix_template: str,
) -> pd.DataFrame:
    def _stat_array(series: pd.Series, reducer) -> float:
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return np.nan
        return float(reducer(values))

    def _count_array(series: pd.Series) -> float:
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        return float(values.size)

    agg_frames: List[pd.DataFrame] = []
    for idx, (low, high) in enumerate(slice_bounds):
        mask = (base_df["slice_key"] >= low) & (base_df["slice_key"] < high)
        subset = base_df.loc[mask]
        if subset.empty:
            continue
        valid_cols = {src: name for src, name in value_cols.items() if subset[src].notna().any()}
        if not valid_cols:
            continue
        grouped = subset.groupby("flight_id")
        stat_frames: List[pd.DataFrame] = []
        for src, feature_name in valid_cols.items():
            g = grouped[src]
            stats_df = pd.DataFrame(
                {
                    f"{prefix_template.format(idx=idx, low=int(low), high=int(high), feature=feature_name)}_median": g.apply(
                        lambda s: _stat_array(s, np.median)
                    ),
                    f"{prefix_template.format(idx=idx, low=int(low), high=int(high), feature=feature_name)}_mean": g.apply(
                        lambda s: _stat_array(s, np.mean)
                    ),
                    f"{prefix_template.format(idx=idx, low=int(low), high=int(high), feature=feature_name)}_max": g.apply(
                        lambda s: _stat_array(s, np.max)
                    ),
                    f"{prefix_template.format(idx=idx, low=int(low), high=int(high), feature=feature_name)}_min": g.apply(
                        lambda s: _stat_array(s, np.min)
                    ),
                    f"{prefix_template.format(idx=idx, low=int(low), high=int(high), feature=feature_name)}_count": g.apply(
                        _count_array
                    ),
                }
            )
            stat_frames.append(stats_df)
        if stat_frames:
            agg = pd.concat(stat_frames, axis=1)
            agg_frames.append(agg)
    if not agg_frames:
        return pd.DataFrame(index=base_df["flight_id"].unique())
    out = pd.concat(agg_frames, axis=1)
    out.sort_index(inplace=True)
    return out


def add_altitude_slice_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "mid_altitude" not in df or "flight_id" not in df:
        return df
    base = pd.DataFrame(
        {
            "flight_id": df["flight_id"],
            "slice_key": pd.to_numeric(df["mid_altitude"], errors="coerce"),
            "vr": pd.to_numeric(
                df.get("mid_vertical_rate", df.get("start_vertical_rate", np.nan)), errors="coerce"
            ),
            "tas": pd.to_numeric(df.get("mid_TAS"), errors="coerce"),
            "duration": pd.to_numeric(df.get("duration_min"), errors="coerce"),
        }
    )
    base["energy_rate"] = pd.to_numeric(df.get("physics_flow_kg_min"), errors="coerce")
    value_cols = {"vr": "vr", "tas": "tas", "duration": "duration", "energy_rate": "energy_rate"}
    agg = _build_slice_features(
        base,
        ALT_SLICE_BOUNDS,
        value_cols,
        prefix_template="alt_slice_{low}_{high}_{feature}",
    )
    if not agg.empty:
        df = df.merge(agg, on="flight_id", how="left")
    return df


def add_temporal_slice_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "flight_id" not in df or "start_proportion" not in df:
        return df
    progress = pd.to_numeric(df["start_proportion"], errors="coerce")
    if "end_proportion" in df.columns:
        end_prog = pd.to_numeric(df["end_proportion"], errors="coerce")
        progress = (progress + end_prog) / 2.0
    base = pd.DataFrame(
        {
            "flight_id": df["flight_id"],
            "slice_key": progress * 100.0,
            "altitude": pd.to_numeric(df.get("mid_altitude"), errors="coerce"),
            "mach": pd.to_numeric(df.get("mid_mach"), errors="coerce"),
            "tas": pd.to_numeric(df.get("mid_TAS"), errors="coerce"),
            "fuel": pd.to_numeric(df.get("physics_fuel_est"), errors="coerce"),
        }
    )
    agg = _build_slice_features(
        base,
        TIME_SLICE_PCTS,
        {"altitude": "altitude", "mach": "mach", "tas": "tas", "fuel": "fuel"},
        prefix_template="time_slice_{low}_{high}_{feature}",
    )
    if not agg.empty:
        df = df.merge(agg, on="flight_id", how="left")
    return df
