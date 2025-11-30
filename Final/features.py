# %% Imports
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
from pyproj import Geod
from sklearn.preprocessing import PolynomialFeatures

from fill_utils import fill_feature_defaults
from helpers_numeric import to_float as _to_float
from mass_utils import (
    approximate_takeoff_weight,
    load_aircraft_engine_table,
    load_mass_lookup,
)
from phase_utils import classify_phase
from slice_utils import add_temporal_slice_features
from traj_utils import (
    compute_esad_nm,
    interval_features,
    load_airports,
    load_flightlist,
    load_traj,
    stage_length_nm,
)

G0 = 9.80665  # m/s^2
R_AIR = 287.05287
T0_K = 288.15
P0_PA = 101325.0
LAPSE = -0.0065
ISA_BOUNDARY_M = 11000.0
KTS_TO_MS = 0.514444
FT_TO_M = 0.3048
FPM_TO_MS = 0.00508
SKIPPED_TRAJS: List[Tuple[str, str]] = []
TIME_SLICE_PCTS = [(i * 5, (i + 1) * 5) for i in range(20)]
META_DROP_COLUMNS = [
    "takeoff",
    "landed",
    "origin_icao",
    "destination_icao",
    "flight_time_s",
    "start_proportion",
    "end_proportion",
    # keep stage_length_nm for downstream physics baseline
]
MIN_DURATION_MIN = 0.1
MASS_LOOKUP: Dict[str, Dict[str, float]] = {}
MODEL_CAT_COLS = ["phase", "aircraft_type", "eng_name", "tow_est_source"]
MODEL_POLY_BASE_COLS = [
    "duration_min",
    "esad_interval_nm",
    "stage_length_nm",
    "tow_pred_kg",
    "tow_frac_mtow",
    "mid_altitude",
    "physics_fuel_est",
    "physics_flow_kg_min",
]
MODEL_POLY_DEGREE = 2
MODEL_FEATURE_SUFFIX = "_normal"
FEATURE_META_FILENAME = "features_meta.json"
PROTECTED_RAW_COLUMNS = {
    "physics_fuel_est",
    "physics_flow_kg_min",
    "physics_fuel_per_nm",
    "duration_min",
    "stage_length_nm",
    "phase",
    "fuel_kg",
    "flight_id",
    "start",
    "end",
    "idx",
    "tow_pred_kg",
    "tow_frac_mtow",
    "tow_est_source",
    "aircraft_type",
    "eng_name",
    "esad_interval_nm",
    "interval_gcd_nm",
    "gtd_minus_stage_nm",
}


def heuristic_phase(delta_alt_ft: float) -> str:
    delta = _to_float(delta_alt_ft)
    if not math.isfinite(delta):
        return "LEVEL"
    if delta > 500.0:
        return "CLIMB"
    if delta < -500.0:
        return "DESCENT"
    return "LEVEL"


def isa_atmosphere(alt_ft: float) -> Dict[str, float]:
    """Return temperature[K], pressure[Pa], density[kg/m^3] under ISA."""
    alt_ft = _to_float(alt_ft)
    if not math.isfinite(alt_ft):
        return {"temp_k": float("nan"), "pressure_pa": float("nan"), "density": float("nan")}
    alt_m = max(0.0, alt_ft * FT_TO_M)
    if alt_m <= ISA_BOUNDARY_M:
        temp = T0_K + LAPSE * alt_m
        pressure = P0_PA * (temp / T0_K) ** (-G0 / (LAPSE * R_AIR))
    else:
        temp = T0_K + LAPSE * ISA_BOUNDARY_M
        pressure = (
            P0_PA
            * (temp / T0_K) ** (-G0 / (LAPSE * R_AIR))
            * math.exp(-G0 * (alt_m - ISA_BOUNDARY_M) / (R_AIR * temp))
        )
    density = pressure / (R_AIR * temp)
    return {"temp_k": float(temp), "pressure_pa": float(pressure), "density": float(density)}


def convert_sfc(value: float) -> float:
    """Normalize SFC to kg/(N*s). Handles inputs in kg/(N*s) or lb/lbf/hr."""
    value = _to_float(value)
    if not math.isfinite(value) or value <= 0:
        return 6.8e-07
    if value > 1e-3:  # assume lb/(lbf*hr)
        kg_per_sec = value * 0.45359237 / 3600.0
        newtons = 4.4482216
        return kg_per_sec / newtons
    return value


def knots_to_ms(speed_kts: float) -> float:
    speed_kts = _to_float(speed_kts)
    if not math.isfinite(speed_kts):
        return float("nan")
    return float(speed_kts * KTS_TO_MS)


def physics_feature_block(feat: Dict[str, float], phase: str) -> Dict[str, float]:
    sr = pd.Series(feat)
    duration_min = sr.get("duration_min", float("nan"))
    if not math.isfinite(duration_min) or duration_min <= 0:
        return {
            "physics_fuel_est": float("nan"),
            "physics_flow_kg_min": float("nan"),
            "physics_density_kg_m3": float("nan"),
            "physics_dyn_pressure_pa": float("nan"),
            "physics_weight_kg": float("nan"),
            "physics_drag_n": float("nan"),
            "physics_thrust_n": float("nan"),
        }
    mid_alt = sr.get("mid_altitude", sr.get("start_altitude", np.nan))
    atmos = isa_atmosphere(mid_alt)
    density = atmos["density"]
    tas_kts = _to_float(sr.get("mid_TAS", sr.get("mid_groundspeed", np.nan)))
    tas_ms = knots_to_ms(tas_kts)
    if not math.isfinite(tas_ms) or tas_ms <= 10:
        tas_ms = knots_to_ms(_to_float(sr.get("mid_groundspeed", 250.0)))
    dyn_press = 0.5 * density * tas_ms * tas_ms if math.isfinite(density) else float("nan")
    wing_area = _to_float(sr.get("ac_wing_area_m2", np.nan))
    if not math.isfinite(wing_area) or wing_area <= 0:
        wing_area = 122.0
    weight = _to_float(sr.get("tow_pred_kg", np.nan))
    if not math.isfinite(weight):
        weight = approximate_takeoff_weight(sr, MASS_LOOKUP)
    cd0 = _to_float(sr.get("ac_drag_cd0", np.nan))
    drag_k = _to_float(sr.get("ac_drag_k", np.nan))
    if not math.isfinite(cd0):
        cd0 = 0.024
    if not math.isfinite(drag_k):
        drag_k = 0.045
    lift_coeff = weight * G0 / max(dyn_press * wing_area, 1.0)
    drag_coeff = cd0 + drag_k * lift_coeff * lift_coeff
    drag = dyn_press * wing_area * drag_coeff
    vert_rate = _to_float(sr.get("mid_vertical_rate", sr.get("start_vertical_rate", np.nan)))
    gamma = 0.0
    if math.isfinite(vert_rate):
        vert_mps = vert_rate * FPM_TO_MS
        gamma = math.atan2(vert_mps, max(tas_ms, 30.0))
    climb_thrust = max(weight * G0 * math.sin(gamma), 0.0)
    thrust_required = drag + climb_thrust
    thrust_limit = _to_float(sr.get("eng_max_thrust", np.nan))
    if math.isfinite(thrust_limit) and thrust_limit > 0:
        thrust_required = min(thrust_required, thrust_limit)
    phase_bias = {"CLIMB": 1.05, "DESCENT": 0.7, "LEVEL": 0.95}.get(phase, 1.0)
    thrust_required *= phase_bias
    thrust_required = max(thrust_required, 0.0)
    sfc = convert_sfc(sr.get("eng_cruise_sfc", np.nan))
    fuel_flow_kg_s = thrust_required * sfc
    fuel_flow_kg_min = fuel_flow_kg_s * 60.0
    fuel_est = fuel_flow_kg_min * duration_min
    distance_nm = _to_float(sr.get("interval_gcd_nm", np.nan))
    fuel_per_nm = fuel_est / distance_nm if math.isfinite(distance_nm) and distance_nm > 1e-3 else float("nan")
    return {
        "physics_fuel_est": float(fuel_est),
        "physics_flow_kg_min": float(fuel_flow_kg_min),
        "physics_density_kg_m3": float(density),
        "physics_dyn_pressure_pa": float(dyn_press),
        "physics_weight_kg": float(weight),
        "physics_drag_n": float(drag),
        "physics_thrust_n": float(thrust_required),
        "physics_fuel_per_nm": float(fuel_per_nm),
        "physics_tas_ms": float(tas_ms),
        "physics_lift_coeff": float(lift_coeff),
    }


def build_interval_rows(
    root: str,
    flight_id: str,
    intervals: pl.DataFrame,
    fl_row: Optional[Dict[str, object]],
    airports: pd.DataFrame,
) -> List[Dict[str, object]]:
    traj = load_traj(root, flight_id, SKIPPED_TRAJS)
    rows: List[Dict[str, object]] = []
    if traj is None or traj.height == 0:
        return rows

    fl_series = pd.Series(fl_row) if fl_row is not None else None
    stage = stage_length_nm(fl_series, airports) if fl_series is not None else float("nan")

    for interval in intervals.iter_rows(named=True):
        start = interval["start"]
        end = interval["end"]
        if not isinstance(start, pd.Timestamp):
            start = pd.Timestamp(start)
        if not isinstance(end, pd.Timestamp):
            end = pd.Timestamp(end)
        duration_min = (end - start).total_seconds() / 60.0
        if duration_min <= 0:
            continue

        feat = interval_features(traj, start, end)
        feat["duration_min"] = duration_min
        feat["start"] = start
        feat["end"] = end
        feat["idx"] = interval.get("idx")
        feat["flight_id"] = flight_id
        feat["stage_length_nm"] = stage
        feat["gtd_minus_stage_nm"] = (
            feat["interval_gcd_nm"] - stage
            if math.isfinite(feat["interval_gcd_nm"]) and math.isfinite(stage)
            else float("nan")
        )
        feat["duration_hr"] = duration_min / 60.0
        feat["phase"] = heuristic_phase(feat["delta_alt_ft"])
        feat["duration_per_nm"] = (
            feat["duration_min"] / feat["interval_gcd_nm"]
            if math.isfinite(feat["interval_gcd_nm"]) and feat["interval_gcd_nm"] > 0
            else float("nan")
        )
        for ph in ("CLIMB", "LEVEL", "DESCENT"):
            feat[f"is_phase_{ph.lower()}"] = 1 if feat["phase"] == ph else 0

        if fl_row is not None:
            feat.update(fl_row)

        physics_dict = physics_feature_block(feat, feat["phase"])
        feat.update(physics_dict)

        seg = traj.filter((pl.col("timestamp") >= pl.lit(start)) & (pl.col("timestamp") <= pl.lit(end)))
        if seg.height > 0:
            seg_sorted = seg.sort("timestamp")
            first = seg_sorted.head(1).to_dicts()[0]
            last = seg_sorted.tail(1).to_dicts()[0]

            def _fetch(row_dict: Dict[str, object], keys: List[str]) -> float:
                for key in keys:
                    if key in row_dict and row_dict[key] is not None:
                        try:
                            return float(row_dict[key])
                        except Exception:
                            continue
                return float("nan")

            def _avg_pair(a: float, b: float) -> float:
                vals = [v for v in (a, b) if math.isfinite(v)]
                return float(sum(vals) / len(vals)) if vals else float("nan")

            component_sources = {
                "u_component": ["u_component_of_wind", "u_component"],
                "v_component": ["v_component_of_wind", "v_component"],
            }
            for base, keys in component_sources.items():
                start_key = f"start_{base}"
                end_key = f"end_{base}"
                mid_key = f"mid_{base}"
                if not math.isfinite(feat.get(start_key, float("nan"))):
                    feat[start_key] = _fetch(first, keys)
                if not math.isfinite(feat.get(end_key, float("nan"))):
                    feat[end_key] = _fetch(last, keys)
                if not math.isfinite(feat.get(mid_key, float("nan"))):
                    feat[mid_key] = _avg_pair(feat.get(start_key, float("nan")), feat.get(end_key, float("nan")))

            u_val = feat.get("mid_u_component", float("nan"))
            v_val = feat.get("mid_v_component", float("nan"))
            if not math.isfinite(feat.get("mid_wind_speed_ms", float("nan"))) and math.isfinite(u_val) and math.isfinite(
                v_val
            ):
                feat["mid_wind_speed_ms"] = float(math.hypot(u_val, v_val))

            track_vals: List[float] = []
            for key in ("track", "true_heading", "course"):
                if key in seg.columns:
                    series = seg.select(pl.col(key).drop_nulls()).to_series(0)
                    track_vals.extend([float(v) for v in series if v is not None])
            if track_vals and math.isfinite(u_val) and math.isfinite(v_val):
                track_mean = sum(track_vals) / len(track_vals)
                rad = math.radians(track_mean)
                feat["mid_wind_along_ms"] = float(u_val * math.sin(rad) + v_val * math.cos(rad))

        feat["esad_interval_nm"] = compute_esad_nm(seg)
        if seg.height > 0 and "TAS" in seg.columns:
            mean_val = seg.select(pl.col("TAS").mean()).to_series(0).item()
            std_val = seg.select(pl.col("TAS").std()).to_series(0).item()
            feat["tas_interval_mean_kts"] = float(mean_val) if mean_val is not None else float("nan")
            feat["tas_interval_std_kts"] = float(std_val) if std_val is not None else float("nan")
        else:
            feat["tas_interval_mean_kts"] = float("nan")
            feat["tas_interval_std_kts"] = float("nan")

        fuel_val = interval.get("fuel_kg", np.nan)
        if pd.notna(fuel_val):
            feat["fuel_kg"] = float(fuel_val)
        rows.append(feat)
    return rows


def build_features(
    root: str,
    table: pl.DataFrame,
    flightlist: pl.DataFrame,
    airports: pl.DataFrame,
    workers: Optional[int] = None,
    batch_rows: Optional[int] = 5000,
) -> pd.DataFrame:
    table = table.with_columns(
        [
            pl.col("flight_id").cast(pl.Utf8),
            pl.col("start").cast(pl.Datetime("ns")),
            pl.col("end").cast(pl.Datetime("ns")),
            pl.arange(0, table.height).alias("idx"),
        ]
    )
    airports_pd = airports.to_pandas()
    flight_meta = {row["flight_id"]: row for row in flightlist.to_dicts()}
    groups = table.partition_by("flight_id", maintain_order=True)
    total = len(groups)

    buffer_rows: List[Dict[str, object]] = []
    chunks: List[pd.DataFrame] = []

    def flush_buffer() -> None:
        nonlocal buffer_rows
        if not buffer_rows:
            return
        chunks.append(pd.DataFrame(buffer_rows))
        buffer_rows = []

    def _task(group_df: pl.DataFrame) -> List[Dict[str, object]]:
        fid = group_df["flight_id"][0]
        fl_row = flight_meta.get(fid)
        return build_interval_rows(root, fid, group_df, fl_row, airports_pd)

    if workers and workers > 1:
        max_workers = min(workers, os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_task, grp): idx for idx, grp in enumerate(groups, start=1)}
            for idx, fut in enumerate(as_completed(futures), start=1):
                buffer_rows.extend(fut.result())
                if batch_rows and len(buffer_rows) >= batch_rows:
                    flush_buffer()
                if idx % 100 == 0:
                    print(f"Processed {idx}/{total} flights")
    else:
        for idx, grp in enumerate(groups, start=1):
            buffer_rows.extend(_task(grp))
            if batch_rows and len(buffer_rows) >= batch_rows:
                flush_buffer()
            if idx % 100 == 0:
                print(f"Processed {idx}/{total} flights")

    flush_buffer()
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def recompute_physics_with_tow(df: pd.DataFrame) -> pd.DataFrame:
    if "tow_pred_kg" not in df.columns:
        return df

    def _num_series(col: str, default: float = np.nan) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        return pd.Series(default, index=df.index, dtype=float)

    weight = pd.to_numeric(df["tow_pred_kg"], errors="coerce")
    fallback = _num_series("physics_weight_kg")
    weight = weight.fillna(fallback)

    density = _num_series("physics_density_kg_m3")
    tas_ms = _num_series("physics_tas_ms")
    wing_area = _num_series("ac_wing_area_m2", 122.0).fillna(122.0)
    dyn = 0.5 * density * (tas_ms ** 2)

    cd0 = _num_series("ac_drag_cd0", 0.024).fillna(0.024)
    drag_k = _num_series("ac_drag_k", 0.045).fillna(0.045)

    lift_coeff = np.where(
        np.isfinite(dyn) & np.isfinite(wing_area) & (dyn * wing_area > 1.0),
        weight * G0 / (dyn * wing_area),
        np.nan,
    )
    drag_coeff = cd0 + drag_k * (lift_coeff ** 2)
    drag = dyn * wing_area * drag_coeff

    if "mid_vertical_rate" in df.columns:
        vert_rate = pd.to_numeric(df["mid_vertical_rate"], errors="coerce")
    elif "start_vertical_rate" in df.columns:
        vert_rate = pd.to_numeric(df["start_vertical_rate"], errors="coerce")
    else:
        vert_rate = pd.Series(np.nan, index=df.index, dtype=float)
    gamma = np.arctan2(vert_rate * FPM_TO_MS, np.maximum(tas_ms, 30.0))
    climb_thrust = np.maximum(weight * G0 * np.sin(gamma), 0.0)
    thrust_required = np.maximum(drag + climb_thrust, 0.0)

    phase_bias = df.get("phase", pd.Series(dtype=str)).map(
        {"CLIMB": 1.05, "DESCENT": 0.7, "LEVEL": 0.95}
    ).fillna(1.0)
    thrust_required *= phase_bias.to_numpy(dtype=float, copy=False)

    thrust_limit = _num_series("eng_max_thrust")
    thrust_required = np.where(
        np.isfinite(thrust_limit) & (thrust_limit > 0),
        np.minimum(thrust_required, thrust_limit),
        thrust_required,
    )

    sfc_series = _num_series("eng_cruise_sfc")
    sfc = sfc_series.apply(convert_sfc)
    fuel_flow_kg_min = thrust_required * sfc.to_numpy(dtype=float, copy=False) * 60.0

    duration_min = _num_series("duration_min")
    fuel_est = fuel_flow_kg_min * duration_min.to_numpy(dtype=float, copy=False)

    distance_nm = _num_series("esad_interval_nm")
    fallback_dist = _num_series("interval_gcd_nm")
    distance_nm = distance_nm.fillna(fallback_dist)
    distance_arr = distance_nm.to_numpy(dtype=float, copy=False)
    valid_dist = np.isfinite(distance_arr) & (distance_arr > 1e-3)
    fuel_per_nm = np.full_like(fuel_est, np.nan, dtype=float)
    np.divide(fuel_est, distance_arr, out=fuel_per_nm, where=valid_dist)

    df.loc[:, "physics_weight_kg"] = weight
    df.loc[:, "physics_drag_n"] = drag
    df.loc[:, "physics_thrust_n"] = thrust_required
    df.loc[:, "physics_flow_kg_min"] = fuel_flow_kg_min
    df.loc[:, "physics_fuel_est"] = fuel_est
    df.loc[:, "physics_fuel_per_nm"] = fuel_per_nm
    return df


def _num(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def add_model_feature_columns(feats: pd.DataFrame) -> pd.DataFrame:
    feats = feats.copy()
    if "duration_min" not in feats.columns:
        feats["duration_min"] = 0.0
    feats["duration_min"] = _num(feats, "duration_min", 0.0).fillna(0.0)
    feats["duration_min_log"] = np.log1p(feats["duration_min"])
    feats["duration_over_stage"] = np.nan
    stage_length = _num(feats, "stage_length_nm", np.nan)
    stage_safe = stage_length.clip(lower=0.0)
    if "stage_length_nm" in feats.columns:
        feats["stage_length_log"] = np.log1p(stage_safe)
        feats["duration_over_stage"] = feats["duration_min"] / stage_safe.replace(0.0, np.nan)
    esad = _num(feats, "esad_interval_nm", np.nan).clip(lower=0.0)
    feats["esad_interval_nm"] = esad
    feats["esad_per_min"] = esad / feats["duration_min"].replace(0.0, np.nan)
    feats["esad_log"] = np.log1p(esad)
    if "stage_length_nm" in feats.columns:
        feats["esad_to_stage"] = esad / stage_safe.replace(0.0, np.nan)

    tow = _num(feats, "tow_pred_kg", np.nan) if "tow_pred_kg" in feats.columns else pd.Series(
        np.nan, index=feats.index, dtype=float
    )
    if "ac_mtow_kg" in feats.columns:
        mtow = _num(feats, "ac_mtow_kg")
        feats["tow_frac_mtow"] = tow / mtow.replace(0.0, np.nan)
    feats["tow_pred_kg"] = tow
    feats["tow_esad_nm"] = tow * esad
    feats["esad_per_tow"] = esad / tow.replace(0.0, np.nan)
    feats["tow_per_min"] = tow / feats["duration_min"].replace(0.0, np.nan)
    if "stage_length_nm" in feats.columns:
        feats["tow_per_stage"] = tow / stage_safe.replace(0.0, np.nan)
    if "physics_weight_kg" in feats.columns and "tow_pred_kg" in feats.columns:
        feats["tow_minus_physics_weight"] = tow - _num(feats, "physics_weight_kg")
    if "mid_TAS" in feats.columns:
        feats["mid_TAS_sq"] = _num(feats, "mid_TAS").pow(2)
    if "mid_groundspeed" in feats.columns and "mid_altitude" in feats.columns:
        feats["altitude_groundspeed"] = _num(feats, "mid_groundspeed") * _num(feats, "mid_altitude")
    if "physics_flow_kg_min" in feats.columns:
        flow = _num(feats, "physics_flow_kg_min")
        feats["physics_flow_log"] = np.log1p(flow.clip(lower=0.0))
        feats["physics_flow_per_nm"] = flow / stage_length.replace(0.0, np.nan)
        feats["physics_flow_per_tow_min"] = flow / tow.replace(0.0, np.nan)
    if "physics_fuel_per_nm" in feats.columns:
        feats["physics_fuel_per_nm_log"] = np.log1p(
            _num(feats, "physics_fuel_per_nm").clip(lower=0.0)
        )
    if "physics_fuel_est" in feats.columns and "tow_pred_kg" in feats.columns:
        feats["physics_fuel_per_tow"] = _num(feats, "physics_fuel_est") / tow.replace(0.0, np.nan)
    return feats


def _one_hot(df: pd.DataFrame, cat_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    X = df.copy()
    if cat_cols:
        cat_cols = list(dict.fromkeys(cat_cols))
        X = pd.get_dummies(X, columns=cat_cols, dummy_na=True)
    if X.columns.duplicated().any():
        X = X.loc[:, ~X.columns.duplicated()]
    return X, list(X.columns)


def build_model_matrix(
    feats: pd.DataFrame,
    mode: str,
    meta: Optional[Dict[str, object]] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    feats_aug = add_model_feature_columns(feats)
    drop_cols = ["fuel_kg", "idx", "flight_id", "start", "end"]
    cat_cols = [c for c in MODEL_CAT_COLS if c in feats_aug.columns]
    numeric_cols = [
        c for c in feats_aug.columns if pd.api.types.is_numeric_dtype(feats_aug[c]) and c not in drop_cols
    ]
    X_base = feats_aug[numeric_cols + cat_cols].copy()
    X_enc, _ = _one_hot(X_base, cat_cols)

    if mode == "train":
        medians = X_enc.median().to_dict()
    else:
        medians = meta.get("medians", {}) if meta else {}
    if medians:
        X_enc = X_enc.fillna(medians)
    else:
        X_enc = X_enc.fillna(0.0)

    poly_base = [c for c in MODEL_POLY_BASE_COLS if c in X_enc.columns]
    poly_feature_names: List[str] = []
    if poly_base:
        transformer = PolynomialFeatures(degree=MODEL_POLY_DEGREE, include_bias=False)
        mat = transformer.fit_transform(X_enc[poly_base])
        names_all = transformer.get_feature_names_out(poly_base)
        new_names = [name for name in names_all if name not in X_enc.columns]
        if new_names:
            poly_df = pd.DataFrame(mat, columns=names_all, index=X_enc.index)
            X_enc = pd.concat([X_enc, poly_df[new_names]], axis=1)
            poly_feature_names = new_names

    feat_names_base = list(X_enc.columns)

    if mode == "train":
        mean = X_enc.mean()
        std = X_enc.std(ddof=0).replace(0.0, 1.0)
        scaler_mean = mean.to_dict()
        scaler_std = std.to_dict()
    else:
        scaler_mean = meta.get("scaler_mean", {}) if meta else {}
        scaler_std = meta.get("scaler_std", {}) if meta else {}
        for col in feat_names_base:
            if col not in scaler_mean:
                scaler_mean[col] = 0.0
            if col not in scaler_std or scaler_std[col] == 0.0:
                scaler_std[col] = 1.0
        mean = pd.Series(scaler_mean)
        std = pd.Series(scaler_std)
        train_feats = meta.get("feat_names_base", feat_names_base) if meta else feat_names_base
        for col in train_feats:
            if col not in X_enc.columns:
                X_enc[col] = 0.0
        extra = [c for c in X_enc.columns if c not in train_feats]
        if extra:
            X_enc = X_enc.drop(columns=extra)
        feat_names_base = list(train_feats)
        X_enc = X_enc[feat_names_base]

    X_scaled = (X_enc - mean) / std
    X_scaled.columns = [f"{c}{MODEL_FEATURE_SUFFIX}" for c in X_scaled.columns]
    feat_names = list(X_scaled.columns)

    meta_out = {
        "feat_names": feat_names,
        "feat_names_base": feat_names_base,
        "medians": medians,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "poly_base_cols": poly_base,
        "poly_degree": MODEL_POLY_DEGREE,
        "poly_feature_names": poly_feature_names,
        "cat_cols": cat_cols,
    }
    feats_out = pd.concat([feats_aug.reset_index(drop=True), X_scaled.reset_index(drop=True)], axis=1)
    return feats_out, meta_out


def finalize_model_features(
    feats: pd.DataFrame,
    mode: str,
    meta_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    meta_in: Optional[Dict[str, object]] = None
    if mode != "train" and meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta_in = json.load(fh)
    feats_out, meta_out = build_model_matrix(feats, mode=mode, meta=meta_in)
    if mode == "train":
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta_out, fh, indent=2)
    drop_cols: List[str] = []
    normalized_cols = meta_out.get("feat_names", [])
    for col in feats_out.columns:
        if col.startswith("m_"):
            drop_cols.append(col)
        if col.startswith("alt_slice_"):
            drop_cols.append(col)
    for norm_col in normalized_cols:
        if norm_col.endswith(MODEL_FEATURE_SUFFIX):
            base = norm_col[: -len(MODEL_FEATURE_SUFFIX)]
            if base in feats_out.columns and base not in PROTECTED_RAW_COLUMNS:
                drop_cols.append(base)
    if drop_cols:
        feats_out = feats_out.drop(columns=list(dict.fromkeys(drop_cols)))
    return feats_out, meta_out


def run_feature_pipeline(
    root: str,
    mode: str,
    outdir: str,
    workers: Optional[int] = None,
    batch_rows: Optional[int] = 5000,
) -> pd.DataFrame:
    global SKIPPED_TRAJS
    SKIPPED_TRAJS = []
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)
    if mode not in {"train", "rank"}:
        raise ValueError("mode must be 'train' or 'rank'")
    if mode == "train":
        table_path = os.path.join(root, "fuel_train.parquet")
        table = pl.read_parquet(table_path)
    else:
        rank_path = os.path.join(root, "fuel_rank_submission.parquet")
        table = pl.read_parquet(rank_path)
        final_path = os.path.join(root, "fuel_final_submission.parquet")
        if os.path.exists(final_path):
            table_final = pl.read_parquet(final_path)
            table = pl.concat([table, table_final], how="vertical")
            print(f"Loaded rank ({rank_path}) and final ({final_path}) intervals: {table.height} rows")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    global MASS_LOOKUP
    mass_lookup = load_mass_lookup(script_dir)
    MASS_LOOKUP = mass_lookup
    ac_table = load_aircraft_engine_table(script_dir, mass_lookup)
    flightlist_path = os.path.join(root, "flightlist_train.parquet")
    if mode == "rank":
        flists: List[pl.DataFrame] = []
        rank_path = os.path.join(root, "flightlist_rank.parquet")
        final_path = os.path.join(root, "flightlist_final.parquet")
        if os.path.exists(rank_path):
            flists.append(load_flightlist(rank_path, ac_table))
        if os.path.exists(final_path):
            flists.append(load_flightlist(final_path, ac_table))
        if flists:
            flightlist = pl.concat(flists, how="vertical").unique(subset=["flight_id"], keep="first")
        else:
            flightlist = load_flightlist(flightlist_path, ac_table)
    else:
        flightlist = load_flightlist(flightlist_path, ac_table)
    airports = load_airports(root)

    feats = build_features(
        root,
        table,
        flightlist,
        airports,
        workers=workers,
        batch_rows=batch_rows,
    )
    if "tow_pred_kg" not in feats.columns:
        feats["tow_pred_kg"] = feats.apply(
            lambda row: approximate_takeoff_weight(row, mass_lookup), axis=1
        )
        feats["tow_est_source"] = "heuristic"
    else:
        miss = feats["tow_pred_kg"].isna()
        if miss.any():
            feats.loc[miss, "tow_pred_kg"] = feats.loc[miss].apply(
                lambda row: approximate_takeoff_weight(row, mass_lookup), axis=1
            )
            feats.loc[miss, "tow_est_source"] = feats.loc[miss, "tow_est_source"].fillna(
                "heuristic"
            )
    feats = recompute_physics_with_tow(feats)
    feats = add_temporal_slice_features(feats)
    feats = fill_feature_defaults(feats)
    meta_path = outdir_path / FEATURE_META_FILENAME
    feats, _ = finalize_model_features(feats, mode=mode, meta_path=meta_path)

    if SKIPPED_TRAJS:
        skipped_path = outdir_path / f"skipped_trajs_{mode}.txt"
        with open(skipped_path, "w", encoding="utf-8") as fh:
            for fid, traj_path in SKIPPED_TRAJS:
                fh.write(f"{fid}\t{traj_path}\n")
        print(f"Skipped {len(SKIPPED_TRAJS)} trajectories; see {skipped_path}")

    drop_cols = [c for c in META_DROP_COLUMNS if c in feats.columns]
    if drop_cols:
        feats = feats.drop(columns=drop_cols)

    suffix = "train" if mode == "train" else "final"
    out_path = outdir_path / f"features_{suffix}.parquet"
    feats.to_parquet(out_path, index=False)
    print(f"Saved {mode} features to {out_path} ({len(feats)} rows)")
    return feats

# # Usage 
from pathlib import Path
ROOT = Path(r"C:\Users\nitya\Box\PRC-data-2025")
run_feature_pipeline(
    root=str(ROOT),
    mode="rank",  # or "train"
    outdir="Results",
    workers=4,
    batch_rows=1000,
)


# %%
