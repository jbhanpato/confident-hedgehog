from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
from pyproj import Geod

from phase_utils import classify_phase

GEOD = Geod(ellps="WGS84")


def pick(row: Dict[str, float], key: str) -> float:
    """Safely fetch a numeric value from a row dict."""
    try:
        val = row.get(key, np.nan)
        return float(val)
    except Exception:
        return float("nan")


def load_flightlist(path: str, ac_table: pl.DataFrame) -> pl.DataFrame:
    """Load unique flights and attach aircraft metadata."""
    fl = (
        pl.read_parquet(
            path,
            columns=[
                "flight_id",
                "aircraft_type",
                "takeoff",
                "landed",
                "origin_icao",
                "destination_icao",
            ],
        )
        .with_columns(
            [
                pl.col("flight_id").cast(pl.Utf8),
                pl.col("takeoff").cast(pl.Datetime("ns")),
                pl.col("landed").cast(pl.Datetime("ns")),
            ]
        )
        .unique(subset=["flight_id"], keep="first")
    )
    return fl.join(ac_table, on="aircraft_type", how="left", validate="m:1")


def load_airports(root: str) -> pl.DataFrame:
    """Return airport coordinates/elevations."""
    return pl.read_parquet(
        os.path.join(root, "apt.parquet"),
        columns=["icao", "longitude", "latitude", "elevation"],
    )


def geodesic_nm(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Distance in nautical miles between coordinates."""
    _, _, dist_m = GEOD.inv(lon1, lat1, lon2, lat2)
    return float(dist_m) / 1852.0


def stage_length_nm(flight_row: Optional[pd.Series], airports: pd.DataFrame) -> float:
    """Great-circle origin→destination distance for a flight."""
    if flight_row is None:
        return float("nan")
    orig = flight_row.get("origin_icao")
    dest = flight_row.get("destination_icao")
    if pd.isna(orig) or pd.isna(dest):
        return float("nan")
    a = airports.loc[airports["icao"] == orig]
    b = airports.loc[airports["icao"] == dest]
    if a.empty or b.empty:
        return float("nan")
    return geodesic_nm(
        float(a["longitude"].iloc[0]),
        float(a["latitude"].iloc[0]),
        float(b["longitude"].iloc[0]),
        float(b["latitude"].iloc[0]),
    )


def find_traj_parquet(root: str, flight_id: str) -> Optional[str]:
    """Return the first path that contains a trajectory for ``flight_id``."""
    base = f"{flight_id}.parquet"
    base_weather = f"{flight_id}_weather.parquet"
    folders = [
        "flights_train_weather",
        "flights_train",
        "flights_rank_weather",
        "flights_rank",
        "flights_final_weather",
        "flights_final",
    ]
    for folder in folders:
        for candidate in (base_weather, base):
            path = os.path.join(root, folder, candidate)
            if os.path.exists(path):
                return path
    for candidate in (base_weather, base):
        path = os.path.join(root, candidate)
        if os.path.exists(path):
            return path
    return None


def add_tas_columns(traj: pl.DataFrame) -> pl.DataFrame:
    """Compute TAS and true heading from groundspeed + wind components."""
    required = {"groundspeed", "track", "u_component", "v_component"}
    if not required.issubset(set(traj.columns)):
        return traj
    track_rad = pl.col("track") * (math.pi / 180.0)
    traj = traj.with_columns(
        [
            (pl.col("groundspeed") * track_rad.sin() - pl.col("u_component")).alias("tas_x"),
            (pl.col("groundspeed") * track_rad.cos() - pl.col("v_component")).alias("tas_y"),
        ]
    )
    tas_calc = (pl.col("tas_x") ** 2 + pl.col("tas_y") ** 2).sqrt()
    traj = traj.with_columns(
        pl.coalesce([pl.col("TAS"), tas_calc]).alias("TAS") if "TAS" in traj.columns else tas_calc.alias("TAS")
    )
    heading_expr = pl.struct(["tas_y", "tas_x"]).map_elements(
        lambda s: math.atan2(s["tas_y"], s["tas_x"]), return_dtype=pl.Float64
    )
    return traj.with_columns(((90.0 - heading_expr * 180.0 / math.pi) % 360.0).alias("true_heading")).drop(
        ["tas_x", "tas_y"]
    )


def load_traj(
    root: str,
    flight_id: str,
    skipped: Optional[List[Tuple[str, str]]] = None,
) -> Optional[pl.DataFrame]:
    """Load trajectory parquet (weather first) and add TAS."""
    path = find_traj_parquet(root, flight_id)
    if path is None:
        return None
    candidates = [path]
    if "_weather" in path:
        candidates.append(path.replace("_weather", ""))
    traj = None
    for cand in candidates:
        if not os.path.exists(cand):
            continue
        try:
            traj = pl.read_parquet(cand)
            break
        except Exception as exc:
            print(f"Warning: unable to read trajectory {cand} with Polars: {exc}")
            try:
                pdf = pd.read_parquet(cand)
                traj = pl.from_pandas(pdf)
                print(f"Read trajectory {cand} via pandas fallback.")
                break
            except Exception as exc2:
                print(f"Warning: pandas fallback failed for {cand}: {exc2}")
                continue
    if traj is None:
        if skipped is not None:
            skipped.append((flight_id, path))
        return None
    if "timestamp" not in traj.columns:
        return None
    traj = traj.with_columns(pl.col("timestamp").cast(pl.Datetime("ns"))).sort("timestamp")
    return add_tas_columns(traj)


def compute_esad_nm(seg: pl.DataFrame) -> float:
    """Equivalent still-air distance for a trajectory slice."""
    if seg is None or seg.height < 2:
        return float("nan")
    seg = (
        seg.select(["timestamp", "TAS"])
        .drop_nulls("TAS")
        .sort("timestamp")
        .with_columns(
            [
                (pl.col("timestamp").diff().cast(pl.Duration("ns")).cast(pl.Float64) / 1_000_000_000.0).alias("dt_s"),
                ((pl.col("TAS") + pl.col("TAS").shift(1)) / 2.0).alias("tas_avg"),
            ]
        )
    )
    if seg.height < 2:
        return float("nan")
    esad = (
        seg.select(
            (pl.col("dt_s").fill_null(0.0) * pl.col("tas_avg").fill_null(pl.col("TAS")) / 3600.0).sum()
        )
        .to_numpy()
        .item()
    )
    return float(esad)


def nearest_row(traj: pl.DataFrame, ts: pd.Timestamp) -> Dict[str, float]:
    """Return dict of the sample closest to timestamp ``ts``."""
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    ts_ns = np.int64(ts.value)
    row = (
        traj.with_columns((pl.col("timestamp").cast(pl.Int64) - pl.lit(ts_ns)).abs().alias("diff_ns"))
        .sort("diff_ns")
        .drop("diff_ns")
        .limit(1)
    )
    return row.to_dicts()[0] if row.height else {}


ALT_SOURCES: Dict[str, List[str]] = {
    "u_component": ["u_component", "u_component_of_wind"],
    "v_component": ["v_component", "v_component_of_wind"],
}


def _pick_value(row: Dict[str, float], columns: List[str]) -> float:
    for col in columns:
        if col in row:
            val = row.get(col, np.nan)
            try:
                return float(val)
            except Exception:
                return float("nan")
    return float("nan")


def _avg_or_nan(values: List[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if finite:
        return float(sum(finite) / len(finite))
    return float("nan")


def interval_features(
    traj: pl.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Dict[str, float]:
    """Extract start/mid/end state for a given interval."""
    srow = nearest_row(traj, start)
    erow = nearest_row(traj, end)
    u_columns = ["u_component", "u_component_of_wind"]
    v_columns = ["v_component", "v_component_of_wind"]

    out: Dict[str, float] = {}
    stats_columns = [
        "altitude",
        "groundspeed",
        "vertical_rate",
        "mach",
        "TAS",
        "CAS",
        "temperature",
        "u_component",
        "v_component",
    ]
    for col in stats_columns:
        sources = ALT_SOURCES.get(col, [col])
        start_val = _pick_value(srow, sources)
        end_val = _pick_value(erow, sources)
        out[f"start_{col}"] = start_val
        out[f"end_{col}"] = end_val
        out[f"mid_{col}"] = _avg_or_nan([start_val, end_val])

    out["delta_alt_ft"] = out["end_altitude"] - out["start_altitude"]
    out["delta_gs_kt"] = out["end_groundspeed"] - out["start_groundspeed"]

    lon1 = pick(srow, "longitude")
    lat1 = pick(srow, "latitude")
    lon2 = pick(erow, "longitude")
    lat2 = pick(erow, "latitude")
    out["interval_gcd_nm"] = geodesic_nm(lon1, lat1, lon2, lat2) if all(math.isfinite(v) for v in [lon1, lat1, lon2, lat2]) else float("nan")

    u = out["mid_u_component"]
    v = out["mid_v_component"]
    track = _pick_value(srow, ["track", "true_heading", "course"])
    out["mid_wind_speed_ms"] = math.hypot(u, v) if all(math.isfinite(val) for val in [u, v]) else float("nan")
    if all(math.isfinite(val) for val in [u, v, track]):
        rad = math.radians(track)
        out["mid_wind_along_ms"] = u * math.sin(rad) + v * math.cos(rad)
    else:
        out["mid_wind_along_ms"] = float("nan")

    out["phase"] = classify_phase(out)
    return out
