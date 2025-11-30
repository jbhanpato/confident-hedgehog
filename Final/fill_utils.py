from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

MIN_DURATION_MIN = 0.1

def _interpolate_groupwise(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if not {"flight_id", "start"}.issubset(df.columns):
        return df
    sorted_df = df.sort_values(["flight_id", "start"]).copy()
    for col in cols:
        if col not in sorted_df.columns:
            continue
        series = pd.to_numeric(sorted_df[col], errors="coerce")
        filled = series.groupby(sorted_df["flight_id"]).transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        sorted_df[col] = filled
    return sorted_df.sort_index()


def fill_feature_defaults(df: pd.DataFrame) -> pd.DataFrame:
    if "phase" in df.columns and {"flight_id", "start"}.issubset(df.columns):
        order = df.sort_values(["flight_id", "start"])
        phase_series = order["phase"].replace("UNKNOWN", np.nan)
        phase_filled = phase_series.groupby(order["flight_id"]).apply(lambda s: s.ffill().bfill())
        phase_filled.index = phase_filled.index.get_level_values(-1)
        df.loc[phase_filled.index, "phase"] = phase_filled
        df["phase"] = df["phase"].fillna("LEVEL")

    numeric_interp_cols = [
        "duration_min",
        "mid_altitude",
        "mid_groundspeed",
        "mid_vertical_rate",
        "mid_mach",
        "mid_TAS",
        "mid_CAS",
        "mid_temperature",
        "mid_u_component",
        "mid_v_component",
        "physics_fuel_est",
        "physics_flow_kg_min",
    ]
    df = _interpolate_groupwise(df, numeric_interp_cols)

    if "duration_min" in df.columns and {"start", "end"}.issubset(df.columns):
        duration = pd.to_numeric(df["duration_min"], errors="coerce")
        fallback = (pd.to_datetime(df["end"]) - pd.to_datetime(df["start"])).dt.total_seconds() / 60.0
        df["duration_min"] = duration.fillna(fallback)
        df["duration_min"] = df["duration_min"].clip(lower=MIN_DURATION_MIN)

    key_cols = [
        "mid_altitude",
        "mid_groundspeed",
        "mid_vertical_rate",
        "mid_mach",
        "mid_TAS",
        "mid_CAS",
        "mid_temperature",
        "mid_u_component",
        "mid_v_component",
    ]
    for col in key_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any():
            df[col] = series.fillna(series.median())

    if "tow_pred_kg" in df.columns:
        mtow_col = pd.to_numeric(df.get("ac_mtow_kg"), errors="coerce")
        mtow_filled = mtow_col.fillna(mtow_col.median() if mtow_col.notna().any() else 78000.0)
        tow = pd.to_numeric(df["tow_pred_kg"], errors="coerce")
        df["tow_pred_kg"] = tow.fillna(0.9 * mtow_filled)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    for col in numeric_cols:
        series = df[col]
        if series.isna().any():
            df[col] = series.fillna(series.median())

    object_cols = df.select_dtypes(include=["object"]).columns
    if len(object_cols) > 0:
        df[object_cols] = df[object_cols].ffill().bfill().fillna("LEVEL")
    return df
