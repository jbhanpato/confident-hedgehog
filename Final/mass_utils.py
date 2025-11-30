from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import polars as pl

from helpers_numeric import to_float as _to_float

G0 = 9.80665
KTS_TO_MS = 0.514444

ICAO_TO_AIRCRAFT_NAME: Dict[str, str] = {
    "A19N": "Airbus A319neo",
    "A20N": "Airbus A320neo",
    "A21N": "Airbus A321neo",
    "A318": "Airbus A318",
    "A319": "Airbus A319",
    "A320": "Airbus A320",
    "A321": "Airbus A321",
    "A332": "Airbus A330-200",
    "A333": "Airbus A330-300",
    "A343": "Airbus A340-300",
}


def load_mass_lookup(script_dir: str) -> Dict[str, Dict[str, float]]:
    path = Path(script_dir) / "aircraft_type_masses.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    lookup: Dict[str, Dict[str, float]] = {}
    for _, row in df.iterrows():
        icao = str(row.get("aircraft_type") or "").strip()
        if not icao:
            continue
        lookup[icao] = {
            "mtow": _to_float(row.get("mtow")),
            "mlw": _to_float(row.get("mlw")),
            "oew": _to_float(row.get("oew")),
            "mfc": _to_float(row.get("mfc")),
        }
    return lookup


def load_aircraft_engine_table(
    script_dir: str,
    mass_lookup: Optional[Dict[str, Dict[str, float]]] = None,
) -> pl.DataFrame:
    ac_path = os.path.join(script_dir, "aircraft_data.csv")
    eng_path = os.path.join(script_dir, "engine_data.csv")
    ac = pl.read_csv(ac_path)
    ac = ac.rename({col: col.strip() for col in ac.columns})
    eng = pl.read_csv(eng_path)
    eng = eng.rename({col: col.strip() for col in eng.columns})
    rows: List[Dict[str, object]] = []
    ac_pd = ac.to_pandas()
    eng_pd = eng.to_pandas()
    lookup = mass_lookup or {}

    for icao, ac_name in ICAO_TO_AIRCRAFT_NAME.items():
        match = ac_pd.loc[ac_pd["aircraft"] == ac_name]
        if match.empty:
            continue
        row = match.iloc[0]
        engine_name = str(row.get("engine.default", "")).strip()
        eng_row = eng_pd.loc[eng_pd["name"] == engine_name]
        eng_row = eng_row.iloc[0] if not eng_row.empty else None
        ref = lookup.get(icao, {})

        def fallback(value: float, key: str) -> float:
            if math.isfinite(value):
                return float(value)
            ref_val = ref.get(key)
            return float(ref_val) if ref_val is not None and math.isfinite(ref_val) else float("nan")

        out = {
            "aircraft_type": icao,
            "ac_mtow_kg": fallback(row.get("mtow", np.nan), "mtow"),
            "ac_mlw_kg": fallback(row.get("mlw", np.nan), "mlw"),
            "ac_oew_kg": fallback(row.get("oew", np.nan), "oew"),
            "ac_mfc_kg": fallback(row.get("mfc", np.nan), "mfc"),
            "ac_wing_area_m2": float(row.get("wing.area", np.nan)),
            "ac_wing_span_m": float(row.get("wing.span", np.nan)),
            "ac_drag_cd0": float(row.get("drag.cd0", np.nan)),
            "ac_drag_k": float(row.get("drag.k", np.nan)),
            "ac_drag_e": float(row.get("drag.e", np.nan)),
            "ac_cruise_mach": float(row.get("cruise.mach", np.nan)),
            "ac_cruise_height_ft": float(row.get("cruise.height", np.nan)),
            "ac_cruise_range_nm": float(row.get("cruise.range", np.nan)),
            "ac_fuel_coef": float(row.get("fuel.fuel_coef", np.nan)),
        }
        if eng_row is not None:
            out.update(
                {
                    "eng_name": engine_name,
                    "eng_max_thrust": float(eng_row.get("max_thrust", np.nan)),
                    "eng_cruise_sfc": float(eng_row.get("cruise_sfc", np.nan)),
                    "eng_cruise_mach": float(eng_row.get("cruise_mach", np.nan)),
                    "eng_cruise_alt_ft": float(eng_row.get("cruise_alt", np.nan)),
                }
            )
        rows.append(out)
    if not rows:
        raise ValueError("No aircraft-engine mappings built")
    return pl.DataFrame(rows)


def _estimate_mtow_from_touchdown(row: pd.Series) -> float:
    """Estimate MTOW from touchdown/landing speed and wing area when reference data is missing."""
    speed_keys = ["touchdown_speed", "landing_speed", "end_groundspeed", "mid_groundspeed", "start_groundspeed"]
    speed_kts = float("nan")
    for key in speed_keys:
        val = _to_float(row.get(key, np.nan))
        if math.isfinite(val) and val > 30.0:
            speed_kts = val
            break
    if not math.isfinite(speed_kts):
        return float("nan")
    wing_area = _to_float(row.get("ac_wing_area_m2", np.nan))
    if not math.isfinite(wing_area) or wing_area <= 0:
        wing_area = 122.0
    cl_max = 2.3  # typical landing configuration
    rho = 1.225  # sea level density
    speed_ms = speed_kts * KTS_TO_MS
    lift_n = 0.5 * rho * speed_ms * speed_ms * wing_area * cl_max
    return float(lift_n / G0)


def _estimate_mtow_from_stage(stage_nm: float) -> float:
    """Use stage length / great circle distance as a proxy for MTOW."""
    stage_nm = _to_float(stage_nm)
    if not math.isfinite(stage_nm) or stage_nm <= 0:
        return float("nan")
    capped_stage = min(stage_nm, 2400.0)
    guess = 42000.0 + 45.0 * math.pow(capped_stage, 0.95)
    return float(np.clip(guess, 42000.0, 185000.0))


def approximate_takeoff_weight(row: pd.Series, mass_lookup: Dict[str, Dict[str, float]]) -> float:
    icao = str(row.get("aircraft_type") or row.get("typecode") or "").strip()
    ref = mass_lookup.get(icao, {})
    mtow = _to_float(row.get("ac_mtow_kg", ref.get("mtow", np.nan)))
    mlw = _to_float(row.get("ac_mlw_kg", ref.get("mlw", np.nan)))
    mfc = _to_float(row.get("ac_mfc_kg", ref.get("mfc", np.nan)))
    oew = _to_float(row.get("ac_oew_kg", ref.get("oew", np.nan)))
    stage_nm = _to_float(row.get("stage_length_nm", row.get("interval_gcd_nm", np.nan)))
    if not math.isfinite(stage_nm):
        gtd = _to_float(row.get("gtd_minus_stage_nm", np.nan))
        base_stage = _to_float(row.get("stage_length_nm", np.nan))
        if math.isfinite(gtd) and math.isfinite(base_stage):
            stage_nm = gtd + base_stage
    if not math.isfinite(mtow):
        mtow = _estimate_mtow_from_touchdown(row)
    if not math.isfinite(mtow):
        mtow = _estimate_mtow_from_stage(stage_nm)
    if not math.isfinite(mtow):
        mtow = 78000.0
    if not math.isfinite(mlw):
        mlw = 0.9 * mtow
    if not math.isfinite(oew):
        oew = 0.55 * mtow
    if not math.isfinite(mfc):
        mfc = 0.3 * mtow
    range_nm = _to_float(row.get("ac_cruise_range_nm", np.nan))
    stage_nm_for_mission = stage_nm
    if not math.isfinite(stage_nm_for_mission):
        stage_nm_for_mission = 800.0
    if not math.isfinite(range_nm) or range_nm <= 0:
        range_nm = 2000.0
    mission_frac = min(max(stage_nm_for_mission / range_nm, 0.1), 1.2)
    fuel_frac = 0.35 + 0.25 * mission_frac
    payload = 0.18 * mtow
    guess = oew + payload + fuel_frac * mfc
    guess = min(max(guess, mlw * 0.95), mtow)
    return float(guess)
