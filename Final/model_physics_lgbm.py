# %% Imports
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd  
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, GroupKFold
import lightgbm as lgb  
from sklearn.preprocessing import PolynomialFeatures
import warnings

warnings.filterwarnings("ignore")

MIN_DURATION_MIN = 0.1
BLEND_WEIGHT_MIN = 0.2
BLEND_WEIGHT_MAX = 0.95
BLEND_WEIGHT_MISSING = 0.3
WEIGHT_DURATION_CAP = 180.0
FEATURE_META_FILENAME = "features_meta.json"
POLY_BASE_COLS = [
    "duration_min",
    "esad_interval_nm",
    "stage_length_nm",
    "tow_pred_kg",
    "tow_frac_mtow",
    "mid_altitude",
    "physics_fuel_est",
    "physics_flow_kg_min",
]
POLY_DEGREE = 2
LGBM_TUNING_GRID: List[Dict[str, float]] = [
    {
        "num_leaves": 80,
        "feature_fraction": 0.55,
        "bagging_fraction": 0.70,
        "min_child_samples": 240,
        "lambda_l1": 3.0,
        "lambda_l2": 25.0,
        "min_split_gain": 0.02,
    },
    {
        "num_leaves": 64,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.65,
        "min_child_samples": 320,
        "reg_lambda": 40.0,
        "lambda_l1": 5.0,
        "min_split_gain": 0.05,
    },
    {
        "learning_rate": 0.015,
        "n_estimators": 5200,
        "min_child_samples": 300,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.7,
    },
    {
        "num_leaves": 120,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.8,
        "min_child_samples": 200,
        "lambda_l1": 5.0,
        "lambda_l2": 35.0,
    },
]


def enforce_phase_floor(
    pred: np.ndarray,
    fallback: np.ndarray,
    physics_valid_mask: Optional[np.ndarray] = None,
    threshold: float = 0.1,
) -> np.ndarray:
    if len(pred) == 0:
        return pred
    mask = pred < (fallback * threshold)
    if physics_valid_mask is not None:
        mask &= (~physics_valid_mask) | (pred < 0.0)
    else:
        mask &= pred < 0.0
    if np.any(mask):
        pred = pred.copy()
        pred[mask] = fallback[mask]
    return np.maximum(pred, 1e-3)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, min_denom: float = 200.0) -> float:
    denom = np.maximum(np.abs(y_true), min_denom)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def one_hot(df: pd.DataFrame, cat_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    X = df.copy()
    if cat_cols:
        cat_cols = list(dict.fromkeys(cat_cols))
        X = pd.get_dummies(X, columns=cat_cols, dummy_na=True)
    if X.columns.duplicated().any():
        X = X.loc[:, ~X.columns.duplicated()]
    return X, list(X.columns)


def make_matrix(df: pd.DataFrame, feat_names: List[str]) -> pd.DataFrame:
    for col in feat_names:
        if col not in df.columns:
            df[col] = 0.0
    extra = [c for c in df.columns if c not in feat_names]
    if extra:
        df = df.drop(columns=extra)
    return df[feat_names]


def build_design_matrix(
    feats: pd.DataFrame,
    drop_cols: List[str],
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, List[str], Dict[str, float]]:
    numeric_cols = [
        c
        for c in feats.columns
        if pd.api.types.is_numeric_dtype(feats[c]) and c not in drop_cols
    ]
    X = feats[numeric_cols + cat_cols].copy()
    X_enc, feat_names = one_hot(X, cat_cols)
    medians = X_enc.median().to_dict()
    X_enc = X_enc.fillna({col: medians[col] for col in X_enc.columns})
    return X_enc, feat_names, medians


def build_poly_features(
    X: pd.DataFrame,
    columns: List[str],
    transformer: Optional[PolynomialFeatures] = None,
    degree: int = 2,
    fit: bool = True,
) -> Tuple[pd.DataFrame, Optional[PolynomialFeatures], List[str]]:
    cols = [c for c in columns if c in X.columns]
    if not cols:
        return X, transformer, []
    poly = transformer if transformer is not None else PolynomialFeatures(degree=degree, include_bias=False)
    if fit:
        mat = poly.fit_transform(X[cols])
    else:
        mat = poly.transform(X[cols])
    names_all = poly.get_feature_names_out(cols)
    new_names = [name for name in names_all if name not in cols]
    if not new_names:
        return X, poly, []
    poly_df = pd.DataFrame(mat, columns=names_all, index=X.index)
    poly_df = poly_df[new_names]
    X = pd.concat([X, poly_df], axis=1)
    return X, poly, new_names


def scale_features(
    X: pd.DataFrame,
    stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    if stats is None:
        mean = X.mean()
        std = X.std(ddof=0).replace(0.0, 1.0)
    else:
        mean = pd.Series(stats.get("mean", {}))
        std = pd.Series(stats.get("std", {})).replace(0.0, 1.0)
        for col in mean.index:
            if col not in X.columns:
                X[col] = 0.0
        X = X[mean.index]
    scaled = (X - mean) / std
    return scaled, {"mean": mean.to_dict(), "std": std.to_dict()}


def phase_lookup_array(
    phase_series: pd.Series,
    values: Dict[str, float],
    default: float,
) -> np.ndarray:
    phases = phase_series.to_numpy(dtype=str)
    arr = np.full(len(phases), default, dtype=float)
    for phase, val in values.items():
        mask = phases == phase
        if mask.any():
            arr[mask] = val
    return arr


def phase_rate_array(
    phase_series: pd.Series,
    phase_avg_rate: Dict[str, float],
    global_avg_rate: float,
) -> np.ndarray:
    return phase_lookup_array(phase_series, phase_avg_rate, global_avg_rate)


def blended_physics_baseline(
    physics_raw: np.ndarray,
    physics_valid: np.ndarray,
    duration_arr: np.ndarray,
    phase_series: pd.Series,
    phase_avg_rate: Dict[str, float],
    global_avg_rate: float,
    slope: float,
    intercept: float,
    phase_blend_weight: Dict[str, float],
    global_blend_weight: float,
    phase_calibration: Optional[Dict[str, Tuple[float, float]]] = None,
    phase_min_rate: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    phase_array = phase_series.to_numpy(dtype=str)
    if phase_calibration:
        slopes = np.full(len(physics_raw), slope, dtype=float)
        intercepts = np.full(len(physics_raw), intercept, dtype=float)
        for phase, (ph_slope, ph_int) in phase_calibration.items():
            mask = phase_array == phase
            if mask.any():
                slopes[mask] = ph_slope
                intercepts[mask] = ph_int
    else:
        slopes = np.full(len(physics_raw), slope, dtype=float)
        intercepts = np.full(len(physics_raw), intercept, dtype=float)

    base_phys = intercepts.copy()
    valid_mask = physics_valid & np.isfinite(physics_raw)
    if valid_mask.any():
        base_phys[valid_mask] = slopes[valid_mask] * physics_raw[valid_mask] + intercepts[valid_mask]

    duration_safe = np.maximum(duration_arr.astype(float), MIN_DURATION_MIN)
    rates = phase_rate_array(phase_series, phase_avg_rate, global_avg_rate)
    min_rate_arr = phase_lookup_array(
        phase_series,
        phase_min_rate or {},
        0.5 * global_avg_rate,
    )
    effective_rate = np.maximum(rates, min_rate_arr)
    fallback = duration_safe * effective_rate
    blend_arr = phase_lookup_array(phase_series, phase_blend_weight, global_blend_weight)
    weights = np.where(valid_mask, blend_arr, BLEND_WEIGHT_MISSING)
    return weights * base_phys + (1.0 - weights) * fallback


def select_phase_mask(phase_series: pd.Series, phase: str) -> np.ndarray:
    return phase_series == phase


def train_phase_models(
    X: pd.DataFrame,
    residual: np.ndarray,
    phase_series: pd.Series,
    model_type: str,
    model_params: Dict[str, float],
    sample_weight: np.ndarray,
    X_val: Optional[pd.DataFrame] = None,
    residual_val: Optional[np.ndarray] = None,
    phases_val: Optional[pd.Series] = None,
    sample_weight_val: Optional[np.ndarray] = None,
    min_rows: int = 300,
) -> Tuple[Dict[str, object], object]:
    def _fit_model(
        model,
        X_tr: pd.DataFrame,
        y_tr: np.ndarray,
        w_tr: np.ndarray,
        X_eval: Optional[pd.DataFrame],
        y_eval: Optional[np.ndarray],
        w_eval: Optional[np.ndarray],
    ):
        fit_kwargs: Dict[str, object] = {}
        if model_type == "lgbm":
            callbacks = [lgb.early_stopping(stopping_rounds=200, verbose=False)]
            fit_kwargs["callbacks"] = callbacks
            if X_eval is not None and y_eval is not None and len(X_eval) > 0:
                fit_kwargs["eval_set"] = [(X_eval, y_eval)]
                if w_eval is not None:
                    fit_kwargs["eval_sample_weight"] = [w_eval]
            else:
                fit_kwargs["eval_set"] = [(X_tr, y_tr)]
                if w_tr is not None:
                    fit_kwargs["eval_sample_weight"] = [w_tr]
        if w_tr is not None:
            model.fit(X_tr, y_tr, sample_weight=w_tr, **fit_kwargs)
        else:
            model.fit(X_tr, y_tr, **fit_kwargs)

    if model_type == "lgbm":
        global_model = lgb.LGBMRegressor(**model_params)
    else:
        global_model = GradientBoostingRegressor(**model_params)
    _fit_model(
        global_model,
        X.reset_index(drop=True),
        residual,
        sample_weight,
        None if X_val is None else X_val.reset_index(drop=True),
        residual_val,
        sample_weight_val,
    )

    models: Dict[str, object] = {}
    unique_phases = sorted(pd.Series(phase_series).dropna().unique())
    for phase in unique_phases:
        mask_arr = (phase_series == phase).to_numpy(dtype=bool)
        if not mask_arr.any() or int(mask_arr.sum()) < min_rows:
            continue
        if model_type == "lgbm":
            model = lgb.LGBMRegressor(**model_params)
        else:
            model = GradientBoostingRegressor(**model_params)
        X_phase = X.iloc[mask_arr].reset_index(drop=True)
        residual_phase = residual[mask_arr]
        weight_phase = sample_weight[mask_arr] if sample_weight is not None else None
        X_eval = None
        residual_eval = None
        weight_eval = None
        if (
            X_val is not None
            and residual_val is not None
            and phases_val is not None
            and sample_weight_val is not None
        ):
            mask_val = (phases_val == phase).to_numpy(dtype=bool)
            if mask_val.any():
                X_eval = X_val.iloc[mask_val].reset_index(drop=True)
                residual_eval = residual_val[mask_val]
                weight_eval = sample_weight_val[mask_val]
        _fit_model(
            model,
            X_phase,
            residual_phase,
            weight_phase,
            X_eval,
            residual_eval,
            weight_eval,
        )
        models[phase] = model
    return models, global_model


def predict_with_phase_models(
    X: pd.DataFrame,
    physics_base: np.ndarray,
    phase_series: pd.Series,
    phase_models: Dict[str, object],
    global_model: object,
    duration_arr: np.ndarray,
    stage_arr: np.ndarray,
    phase_avg_rate: Dict[str, float],
    global_avg_rate: float,
    phase_min_rate: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    n = len(X)
    residual_pred = np.zeros(n, dtype=float)
    assigned = np.zeros(n, dtype=bool)
    phase_array = phase_series.to_numpy(dtype=str)
    duration_safe = np.maximum(duration_arr.astype(float), MIN_DURATION_MIN)
    duration_scale = np.sqrt(np.clip(duration_safe, 1.0, WEIGHT_DURATION_CAP))
    route_scale = np.ones_like(duration_scale)
    combined_scale = duration_scale.copy()
    phase_rate_arr = phase_rate_array(phase_series, phase_avg_rate, global_avg_rate)
    min_rate_arr = phase_lookup_array(
        phase_series,
        phase_min_rate or {},
        0.5 * global_avg_rate,
    )
    effective_rate = np.maximum(phase_rate_arr, min_rate_arr)

    for phase, model in phase_models.items():
        mask_arr = phase_array == phase
        if not mask_arr.any():
            continue
        residual_pred[mask_arr] = model.predict(X.iloc[mask_arr])
        assigned[mask_arr] = True
    if (~assigned).any():
        residual_pred[~assigned] = global_model.predict(X.iloc[~assigned])

    fallback_base = np.maximum(duration_safe * effective_rate, 1.0)
    residual_pred = residual_pred * combined_scale
    pred = physics_base + residual_pred

    neg_mask = pred <= 0.0
    if np.any(neg_mask):
        pred[neg_mask] = fallback_base[neg_mask]

    return np.maximum(pred, fallback_base)


def save_actual_vs_pred_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str,
    title: str,
) -> None:
    plt.figure(figsize=(6, 5))
    plt.scatter(y_pred, y_true, s=6, alpha=0.4)
    lim = max(1.0, float(np.nanmax([np.nanmax(y_pred), np.nanmax(y_true)])))
    plt.plot([0, lim], [0, lim], "r--", lw=1)
    plt.xlabel("Predicted fuel [kg]")
    plt.ylabel("Actual fuel [kg]")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_diagnostic_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    outdir: str,
    tag: str,
    y_val_true: Optional[np.ndarray] = None,
    y_val_pred: Optional[np.ndarray] = None,
) -> None:
    os.makedirs(outdir, exist_ok=True)

    plt.figure(figsize=(6, 5))
    plt.scatter(y_pred, y_true, s=6, alpha=0.4, label="train")
    if y_val_true is not None and y_val_pred is not None:
        plt.scatter(y_val_pred, y_val_true, s=6, alpha=0.4, label="valid")
    lim = max(
        1.0,
        float(
            np.nanmax(
                [
                    np.nanmax(y_pred),
                    np.nanmax(y_true),
                    np.nanmax(y_val_pred) if y_val_pred is not None else 0.0,
                    np.nanmax(y_val_true) if y_val_true is not None else 0.0,
                ]
            )
        ),
    )
    plt.plot([0, lim], [0, lim], "r--", lw=1)
    plt.xlabel("Predicted fuel [kg]")
    plt.ylabel("Actual fuel [kg]")
    plt.title(f"{tag} – Actual vs Predicted")
    if y_val_true is not None and y_val_pred is not None:
        plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{tag}_actual_vs_pred.png"), dpi=150)
    plt.close()

    def _make_residual_plot(title: str, values_fn) -> None:
        plt.figure(figsize=(6, 4))
        plt.scatter(y_pred, values_fn(y_true, y_pred), s=6, alpha=0.4, label="train")
        if y_val_true is not None and y_val_pred is not None:
            plt.scatter(
                y_val_pred,
                values_fn(y_val_true, y_val_pred),
                s=6,
                alpha=0.4,
                label="valid",
            )
        plt.axhline(0.0, color="r", lw=1)
        plt.xlabel("Predicted fuel [kg]")
        plt.ylabel(title)
        plt.title(f"{tag} – {title}")
        if y_val_true is not None and y_val_pred is not None:
            plt.legend(loc="best")
        plt.tight_layout()
        suffix = title.lower().replace(" ", "_").replace("/", "_per_")
        plt.savefig(os.path.join(outdir, f"{tag}_{suffix}.png"), dpi=150)
        plt.close()

    residual_fn = lambda actual, pred: actual - pred
    pct_error_fn = lambda actual, pred: 100.0 * (actual - pred) / np.maximum(
        np.abs(actual), 200.0
    )
    _make_residual_plot("Residual (Actual - Pred)", residual_fn)
    _make_residual_plot("Percent error [%]", pct_error_fn)


def prepare_features(
    feats: pd.DataFrame,
    mode: str,
) -> Tuple[
    pd.DataFrame,
    np.ndarray,
    pd.Series,
    List[str],
    Dict[str, float],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    feats = feats.copy()

    def _num(col: str, default: float = np.nan) -> pd.Series:
        if col not in feats.columns:
            return pd.Series(default, index=feats.index, dtype=float)
        return pd.to_numeric(feats[col], errors="coerce")
    if "duration_min" not in feats.columns:
        feats["duration_min"] = 0.0
    feats["duration_min"] = _num("duration_min", 0.0).fillna(0.0)
    feats["duration_min_log"] = np.log1p(feats["duration_min"])
    feats["duration_over_stage"] = np.nan
    stage_length = _num("stage_length_nm", np.nan)
    stage_safe = stage_length.clip(lower=0.0)
    if "stage_length_nm" in feats.columns:
        feats["stage_length_log"] = np.log1p(stage_safe)
        feats["duration_over_stage"] = feats["duration_min"] / stage_safe.replace(0.0, np.nan)
    if "esad_interval_nm" in feats.columns:
        esad = _num("esad_interval_nm", np.nan).clip(lower=0.0)
        feats["esad_interval_nm"] = esad
    else:
        esad = pd.Series(np.nan, index=feats.index, dtype=float)
    feats["esad_per_min"] = esad / feats["duration_min"].replace(0.0, np.nan)
    feats["esad_log"] = np.log1p(esad)
    if "stage_length_nm" in feats.columns:
        feats["esad_to_stage"] = esad / stage_safe.replace(0.0, np.nan)

    tow = (
        _num("tow_pred_kg", np.nan)
        if "tow_pred_kg" in feats.columns
        else pd.Series(np.nan, index=feats.index, dtype=float)
    )
    if "ac_mtow_kg" in feats.columns:
        mtow = _num("ac_mtow_kg")
        feats["tow_frac_mtow"] = tow / mtow.replace(0.0, np.nan)
    if "tow_pred_kg" in feats.columns:
        feats["tow_pred_kg"] = tow
    feats["tow_esad_nm"] = tow * esad
    feats["esad_per_tow"] = esad / tow.replace(0.0, np.nan)
    feats["tow_per_min"] = tow / feats["duration_min"].replace(0.0, np.nan)
    if "stage_length_nm" in feats.columns:
        feats["tow_per_stage"] = tow / stage_safe.replace(0.0, np.nan)
    if "physics_weight_kg" in feats.columns and "tow_pred_kg" in feats.columns:
        feats["tow_minus_physics_weight"] = (
            tow - _num("physics_weight_kg")
        )
    if "mid_TAS" in feats.columns:
        feats["mid_TAS_sq"] = _num("mid_TAS").pow(2)
    if "mid_groundspeed" in feats.columns and "mid_altitude" in feats.columns:
        feats["altitude_groundspeed"] = _num("mid_groundspeed") * _num("mid_altitude")
    if "physics_flow_kg_min" in feats.columns:
        flow = _num("physics_flow_kg_min")
        feats["physics_flow_log"] = np.log1p(flow.clip(lower=0.0))
        feats["physics_flow_per_nm"] = flow / stage_length.replace(0.0, np.nan)
        feats["physics_flow_per_tow_min"] = flow / tow.replace(0.0, np.nan)
    if "physics_fuel_per_nm" in feats.columns:
        feats["physics_fuel_per_nm_log"] = np.log1p(
            _num("physics_fuel_per_nm").clip(lower=0.0)
        )
    if "physics_fuel_est" in feats.columns and "tow_pred_kg" in feats.columns:
        feats["physics_fuel_per_tow"] = _num("physics_fuel_est") / tow.replace(0.0, np.nan)

    if "physics_fuel_est" not in feats.columns:
        raise ValueError("Missing physics_fuel_est in features")
    physics_est_raw = pd.to_numeric(feats["physics_fuel_est"], errors="coerce").to_numpy()
    physics_valid = np.isfinite(physics_est_raw) & (physics_est_raw > 0.0)
    physics_est = np.where(physics_valid, physics_est_raw, 0.0)

    phase_series = feats.get("phase", pd.Series(["UNKNOWN"] * len(feats)))
    phase_series = phase_series.fillna("UNKNOWN").astype(str)

    drop_cols = ["fuel_kg", "idx", "flight_id", "start", "end"]
    cat_cols = [
        c
        for c in ["phase", "aircraft_type", "eng_name", "tow_est_source"]
        if c in feats.columns
    ]
    if mode == "rank" and "fuel_kg" in feats.columns:
        drop_cols.remove("fuel_kg")
    drop_cols = [c for c in drop_cols if c in feats.columns]
    X_enc, feat_names, medians = build_design_matrix(feats, drop_cols, cat_cols)
    medians_full = {col: medians[col] if col in medians else 0.0 for col in feat_names}
    X_enc = X_enc.fillna(medians_full)

    duration_arr = feats["duration_min"].to_numpy()
    if "stage_length_nm" in feats.columns:
        stage_arr = _num("stage_length_nm").to_numpy()
    else:
        stage_arr = np.full(len(feats), np.nan)
    return (
        X_enc,
        physics_est,
        phase_series,
        feat_names,
        medians_full,
        physics_valid,
        duration_arr,
        stage_arr,
    )


def metrics_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


def default_model_params(model_type: str) -> Dict[str, float]:
    if model_type == "lgbm":
        return dict(
            objective="regression",
            metric="rmse",
            learning_rate=0.02,
            num_leaves=96,
            feature_fraction=0.55,
            bagging_fraction=0.70,
            bagging_freq=1,
            min_child_samples=260,
            reg_lambda=32.0,
            reg_alpha=3.0,
            min_split_gain=0.02,
            n_estimators=4200,
            force_col_wise=True,
            random_state=42,
        )
    return dict(
        loss="squared_error",
        learning_rate=0.03,
        n_estimators=1800,
        max_depth=3,
        subsample=0.8,
        random_state=42,
    )


def tune_lgbm_hyperparams(
    base_params: Dict[str, float],
    candidate_overrides: List[Dict[str, float]],
    X: pd.DataFrame,
    residual_scaled: np.ndarray,
    phases: pd.Series,
    duration_weights: np.ndarray,
    physics_base: np.ndarray,
    duration_arr: np.ndarray,
    stage_arr: np.ndarray,
    phase_avg_rate: Dict[str, float],
    global_avg_rate: float,
    fold_indices: List[Tuple[np.ndarray, np.ndarray]],
    phase_min_rate: Dict[str, float],
    y: np.ndarray,
    physics_valid: np.ndarray,
) -> Dict[str, float]:
    if not candidate_overrides or not fold_indices:
        return base_params
    best_params = base_params.copy()
    best_score = float("inf")
    max_folds = min(3, len(fold_indices))
    for override in candidate_overrides:
        params = base_params.copy()
        params.update(override)
        fold_scores: List[float] = []
        for fold, (tr_idx, va_idx) in enumerate(fold_indices[:max_folds], start=1):
            phase_models_cv, global_model_cv = train_phase_models(
                X.iloc[tr_idx].reset_index(drop=True),
                residual_scaled[tr_idx],
                phases.iloc[tr_idx].reset_index(drop=True),
                "lgbm",
                params,
                duration_weights[tr_idx],
            )
            fold_pred = predict_with_phase_models(
                X.iloc[va_idx].reset_index(drop=True),
                physics_base[va_idx],
                phases.iloc[va_idx].reset_index(drop=True),
                phase_models_cv,
                global_model_cv,
                duration_arr[va_idx],
                stage_arr[va_idx],
                phase_avg_rate,
                global_avg_rate,
                phase_min_rate,
            )
            phase_rate_va = phase_rate_array(
                phases.iloc[va_idx].reset_index(drop=True),
                phase_avg_rate,
                global_avg_rate,
            )
            min_rate_va = phase_lookup_array(
                phases.iloc[va_idx].reset_index(drop=True),
                phase_min_rate,
                0.5 * global_avg_rate,
            )
            fold_fallback = np.maximum(
                duration_arr[va_idx]
                * np.maximum(phase_rate_va, min_rate_va),
                1.0,
            )
            fold_pred = enforce_phase_floor(
                fold_pred, fold_fallback, physics_valid[va_idx]
            )
            fold_scores.append(rmse(y[va_idx], fold_pred))
            print(
                f"[TUNE] Override {override} Fold {fold} RMSE={fold_scores[-1]:.2f}"
            )
        if fold_scores:
            score = float(np.mean(fold_scores))
            print(f"[TUNE] Override {override} -> mean RMSE {score:.2f}")
            if score < best_score:
                best_score = score
                best_params = params
    if best_params is not base_params:
        print(f"[TUNE] Selected params: {best_params} (RMSE={best_score:.2f})")
    return best_params


def extract_physics_arrays(
    feats: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, pd.Series, np.ndarray, np.ndarray]:
    physics_est_raw = pd.to_numeric(feats.get("physics_fuel_est"), errors="coerce")
    physics_valid = np.isfinite(physics_est_raw) & (physics_est_raw > 0.0)
    physics_est = np.where(physics_valid, physics_est_raw, 0.0)
    phase_series = feats.get("phase", pd.Series(["UNKNOWN"] * len(feats)))
    phase_series = phase_series.fillna("UNKNOWN").astype(str)
    duration_arr = pd.to_numeric(
        feats.get("duration_min", pd.Series(np.zeros(len(feats)))),
        errors="coerce",
    ).fillna(0.0).to_numpy()
    if "stage_length_nm" in feats.columns:
        stage_arr = pd.to_numeric(feats["stage_length_nm"], errors="coerce").to_numpy()
    else:
        stage_arr = np.full(len(feats), np.nan)
    return physics_est, physics_valid, phase_series, duration_arr, stage_arr


def train_mode(
    features_path: str,
    outdir: str,
    model_type: str,
) -> Dict[str, object]:
    feats = pd.read_parquet(features_path)
    if "fuel_kg" not in feats.columns:
        raise ValueError("Training features must contain fuel_kg")
    meta_path = Path(outdir) / FEATURE_META_FILENAME
    if not meta_path.exists():
        raise ValueError(f"Feature metadata not found at {meta_path}; run feature pipeline in train mode first.")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    feat_names: List[str] = meta.get("feat_names", [])
    medians = meta.get("medians", {})
    poly_cols = meta.get("poly_base_cols", [])
    poly_feature_names = meta.get("poly_feature_names", [])
    poly_transformer = None
    if not feat_names:
        raise ValueError("Feature metadata missing feat_names")
    X = feats.reindex(columns=feat_names, fill_value=0.0).copy()
    y = feats["fuel_kg"].astype(float).to_numpy()
    physics_est, physics_valid, phases, duration_arr, stage_arr = extract_physics_arrays(feats)
    mask = np.isfinite(y) & np.isfinite(physics_est)
    if not np.any(mask):
        raise ValueError("No valid rows after filtering NaNs in fuel or physics estimate")
    X = X.iloc[mask].reset_index(drop=True)
    physics_est = physics_est[mask]
    y = y[mask]
    phases = phases.iloc[mask].reset_index(drop=True)
    physics_valid = physics_valid[mask]
    duration_arr = duration_arr[mask]
    stage_arr = stage_arr[mask]
    if "flight_id" in feats.columns:
        groups = feats.loc[mask, "flight_id"].astype(str).reset_index(drop=True)
        if groups.nunique() < 5:
            groups = None
    else:
        groups = None
    duration_safe_all = np.maximum(duration_arr, MIN_DURATION_MIN)
    phase_array_all = phases.to_numpy(dtype=str)
    phase_avg_rate: Dict[str, float] = {}
    duration_total = float(np.sum(duration_safe_all))
    global_avg_rate = float(np.sum(y)) / duration_total if duration_total > 0 else 1.0
    for phase in pd.unique(phase_array_all):
        mask_phase = phase_array_all == phase
        dur_sum = float(np.sum(duration_safe_all[mask_phase]))
        if dur_sum <= 0.0:
            continue
        phase_avg_rate[str(phase)] = float(np.sum(y[mask_phase]) / dur_sum)

    stage_safe_all = np.where(np.isfinite(stage_arr), np.maximum(stage_arr, 60.0), 800.0)

    valid_phys_mask = physics_valid & np.isfinite(physics_est)
    if valid_phys_mask.any():
        A = np.vstack([physics_est[valid_phys_mask], np.ones(np.sum(valid_phys_mask))]).T
        slope, intercept = np.linalg.lstsq(A, y[valid_phys_mask], rcond=None)[0]
    else:
        slope, intercept = 0.0, float(np.mean(y))
    slope = float(np.clip(slope, 0.05, 2.5))
    intercept = float(np.clip(intercept, 0.0, 1.2 * np.mean(y)))

    phase_calibration: Dict[str, Tuple[float, float]] = {}
    if valid_phys_mask.any():
        for phase in pd.unique(phase_array_all):
            mask_phase = (phase_array_all == phase) & valid_phys_mask
            if mask_phase.sum() < 50:
                continue
            A_phase = np.vstack([physics_est[mask_phase], np.ones(mask_phase.sum())]).T
            ph_slope, ph_int = np.linalg.lstsq(A_phase, y[mask_phase], rcond=None)[0]
            ph_slope = float(np.clip(ph_slope, 0.05, 2.5))
            ph_int = float(np.clip(ph_int, 0.0, 1.2 * np.mean(y[mask_phase])))
            phase_calibration[str(phase)] = (ph_slope, ph_int)

    phase_min_rate: Dict[str, float] = {}
    per_min = np.divide(
        y,
        duration_safe_all,
        out=np.full_like(y, np.nan, dtype=float),
        where=duration_safe_all > 0,
    )
    for phase in pd.unique(phase_array_all):
        mask_phase = phase_array_all == phase
        vals = per_min[mask_phase]
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size > 10:
            raw = float(np.percentile(vals, 2))
            upper = phase_avg_rate.get(str(phase), global_avg_rate)
            lower_bound = 0.2 * upper
            upper_bound = 1.1 * upper
            phase_min_rate[str(phase)] = float(np.clip(raw, lower_bound, upper_bound))
        else:
            fallback = phase_avg_rate.get(str(phase), global_avg_rate)
            phase_min_rate[str(phase)] = float(0.5 * fallback)

    phase_blend_weight: Dict[str, float] = {}
    if valid_phys_mask.any():
        base_valid = slope * physics_est[valid_phys_mask] + intercept
        resid_valid = np.abs(y[valid_phys_mask] - base_valid)
        mean_target_valid = np.maximum(np.mean(np.abs(y[valid_phys_mask])), 1e-3)
        global_blend_weight = float(
            np.clip(
                1.0 - np.minimum(np.mean(resid_valid) / mean_target_valid, 0.8),
                BLEND_WEIGHT_MIN,
                BLEND_WEIGHT_MAX,
            )
        )
        for phase in pd.unique(phase_array_all):
            mask_phase = (phase_array_all == phase) & valid_phys_mask
            if not mask_phase.any():
                continue
            mean_target_phase = np.maximum(np.mean(np.abs(y[mask_phase])), 1e-3)
            resid_phase = np.abs(
                y[mask_phase] - (slope * physics_est[mask_phase] + intercept)
            )
            rel = 1.0 - np.minimum(np.mean(resid_phase) / mean_target_phase, 0.8)
            phase_blend_weight[str(phase)] = float(
                np.clip(rel, BLEND_WEIGHT_MIN, BLEND_WEIGHT_MAX)
            )
    else:
        global_blend_weight = 0.5

    physics_base = blended_physics_baseline(
        physics_est,
        physics_valid,
        duration_arr,
        phases,
        phase_avg_rate,
        global_avg_rate,
        slope,
        intercept,
        phase_blend_weight,
        global_blend_weight,
        phase_calibration=phase_calibration,
        phase_min_rate=phase_min_rate,
    )
    residual = y - physics_base
    blend_arr_full = phase_lookup_array(phases, phase_blend_weight, global_blend_weight)
    phase_rate_arr_full = phase_rate_array(phases, phase_avg_rate, global_avg_rate)
    duration_safe_all = np.maximum(duration_arr, MIN_DURATION_MIN)
    min_rate_arr_full = phase_lookup_array(
        phases,
        phase_min_rate,
        0.5 * global_avg_rate,
    )
    effective_rate_full = np.maximum(phase_rate_arr_full, min_rate_arr_full)
    fallback_base_full = np.maximum(duration_safe_all * effective_rate_full, 1.0)
    duration_scale = np.sqrt(np.clip(duration_safe_all, 1.0, WEIGHT_DURATION_CAP))
    route_scale = np.ones_like(duration_scale)
    combined_scale = duration_scale.copy()
    residual_scaled = residual / np.maximum(combined_scale, 1e-6)
    medians = meta.get("medians", {})
    poly_transformer: Optional[PolynomialFeatures] = None
    poly_feature_names: List[str] = meta.get("poly_feature_names", [])
    scaler_mean = meta.get("scaler_mean", {})
    scaler_std = meta.get("scaler_std", {})
    feat_names = list(X.columns)

    model_params = default_model_params(model_type)
    if model_type == "lgbm":
        model_params.setdefault("force_col_wise", True)

    duration_weights = combined_scale.copy()

    if groups is not None:
        splitter = GroupKFold(n_splits=5)
        fold_indices = list(splitter.split(X, y, groups))
        print("Using GroupKFold on flight_id for CV.")
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_indices = list(splitter.split(X, phases))
        print("Using StratifiedKFold on phase for CV (flight_id unavailable).")
    if model_type == "lgbm":
        model_params = tune_lgbm_hyperparams(
            model_params,
            LGBM_TUNING_GRID,
            X,
            residual_scaled,
            phases,
            duration_weights,
            physics_base,
            duration_arr,
            stage_arr,
            phase_avg_rate,
            global_avg_rate,
            fold_indices,
            phase_min_rate,
            y,
            physics_valid,
        )
        print(f"[TUNE] Using params: {model_params}")
    oof_pred = np.zeros(len(y))
    for fold, (tr_idx, va_idx) in enumerate(fold_indices, start=1):
        phase_models_cv, global_model_cv = train_phase_models(
            X.iloc[tr_idx].reset_index(drop=True),
            residual_scaled[tr_idx],
            phases.iloc[tr_idx].reset_index(drop=True),
            model_type,
            model_params,
            duration_weights[tr_idx],
            X.iloc[va_idx].reset_index(drop=True),
            residual_scaled[va_idx],
            phases.iloc[va_idx].reset_index(drop=True),
            duration_weights[va_idx],
        )
        fold_pred = predict_with_phase_models(
            X.iloc[va_idx].reset_index(drop=True),
            physics_base[va_idx],
            phases.iloc[va_idx].reset_index(drop=True),
            phase_models_cv,
            global_model_cv,
            duration_arr[va_idx],
            stage_arr[va_idx],
            phase_avg_rate,
            global_avg_rate,
            phase_min_rate,
        )
        fold_pred = enforce_phase_floor(
            fold_pred,
            fallback_base_full[va_idx],
            physics_valid[va_idx],
        )
        oof_pred[va_idx] = fold_pred
        print(f"[CV] Fold {fold} done")

    phase_models, global_model = train_phase_models(
        X,
        residual_scaled,
        phases,
        model_type,
        model_params,
        duration_weights,
    )

    pred_train_full = predict_with_phase_models(
        X,
        physics_base,
        phases,
        phase_models,
        global_model,
        duration_arr,
        stage_arr,
        phase_avg_rate,
        global_avg_rate,
        phase_min_rate,
    )
    pred_train_full = enforce_phase_floor(
        pred_train_full, fallback_base_full, physics_valid
    )

    correction_target_oof = y - oof_pred
    correction_oof = np.zeros(len(y))
    correction_models: List[object] = []
    for fold, (tr_idx, va_idx) in enumerate(fold_indices, start=1):
        corr_seed = 137 + fold * 17
        if model_type == "lgbm":
            corr_model = lgb.LGBMRegressor(
                objective="regression",
                metric="rmse",
                learning_rate=0.03,
                num_leaves=31,
                max_depth=-1,
                n_estimators=1400,
                min_child_samples=180,
                feature_fraction=0.6,
                bagging_fraction=0.6,
                bagging_freq=1,
                reg_lambda=15.0,
                n_jobs=-1,
                random_state=corr_seed,
            )
        else:
            corr_model = GradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.03,
                n_estimators=800,
                max_depth=2,
                subsample=0.9,
                random_state=corr_seed,
            )
        fit_kwargs: Dict[str, object] = {}
        if model_type == "lgbm":
            fit_kwargs["eval_set"] = [
                (X.iloc[va_idx], correction_target_oof[va_idx])
            ]
            fit_kwargs["eval_sample_weight"] = [duration_weights[va_idx]]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=200, verbose=False)
            ]
        corr_model.fit(
            X.iloc[tr_idx],
            correction_target_oof[tr_idx],
            sample_weight=duration_weights[tr_idx],
            **fit_kwargs,
        )
        correction_oof[va_idx] = corr_model.predict(X.iloc[va_idx])
        correction_models.append(corr_model)
    corr_seed_full = 137 + 999
    if model_type == "lgbm":
        correction_model = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            n_estimators=1400,
            min_child_samples=180,
            feature_fraction=0.6,
            bagging_fraction=0.6,
            bagging_freq=1,
            reg_lambda=15.0,
            n_jobs=-1,
            random_state=corr_seed_full,
        )
    else:
        correction_model = GradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.03,
            n_estimators=800,
            max_depth=2,
            subsample=0.9,
            random_state=corr_seed_full,
        )
    correction_target_full = y - pred_train_full
    fit_kwargs_full: Dict[str, object] = {}
    if model_type == "lgbm":
        fit_kwargs_full["eval_set"] = [(X, correction_target_full)]
        fit_kwargs_full["eval_sample_weight"] = [duration_weights]
        fit_kwargs_full["callbacks"] = [
            lgb.early_stopping(stopping_rounds=200, verbose=False)
        ]
    correction_model.fit(
        X,
        correction_target_full,
        sample_weight=duration_weights,
        **fit_kwargs_full,
    )
    pred_train_full_corr = pred_train_full + correction_model.predict(X)
    pred_train_full_corr = enforce_phase_floor(
        pred_train_full_corr, fallback_base_full, physics_valid
    )
    oof_pred_corr = oof_pred + correction_oof
    oof_pred_corr = enforce_phase_floor(
        oof_pred_corr, fallback_base_full, physics_valid
    )

    metrics_train = metrics_report(y, pred_train_full)
    metrics_val = metrics_report(y, oof_pred)
    print(
        f"Training metrics: MAE={metrics_train['mae']:.1f}, RMSE={metrics_train['rmse']:.1f}, "
        f"MAPE={metrics_train['mape']:.1f}%"
    )
    print(
        f"Validation (OOF) metrics: MAE={metrics_val['mae']:.1f}, RMSE={metrics_val['rmse']:.1f}, "
        f"MAPE={metrics_val['mape']:.1f}%"
    )

    diagnostics_dir = os.path.join(outdir, "diagnostics_train")
    save_diagnostic_plots(
        y_true=y,
        y_pred=pred_train_full,
        outdir=diagnostics_dir,
        tag="Train",
        y_val_true=y,
        y_val_pred=oof_pred,
    )

    metrics_corr = {
        "train": metrics_report(y, pred_train_full_corr),
        "valid": metrics_report(y, oof_pred_corr),
    }
    quantile_alpha = 0.7
    quantile_oof = np.zeros(len(y))
    quantile_models: List[object] = []
    for fold, (tr_idx, va_idx) in enumerate(fold_indices, start=1):
        q_seed = 222 + fold * 23
        if model_type == "lgbm":
            q_model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=quantile_alpha,
                learning_rate=0.03,
                num_leaves=63,
                max_depth=-1,
                n_estimators=1800,
                min_child_samples=200,
                feature_fraction=0.65,
                bagging_fraction=0.65,
                bagging_freq=1,
                reg_lambda=25.0,
                n_jobs=-1,
                random_state=q_seed,
            )
        else:
            q_model = GradientBoostingRegressor(
                loss="quantile",
                alpha=quantile_alpha,
                learning_rate=0.03,
                n_estimators=900,
                max_depth=3,
                random_state=q_seed,
            )
        fit_kwargs_q: Dict[str, object] = {}
        if model_type == "lgbm":
            fit_kwargs_q["eval_set"] = [(X.iloc[va_idx], y[va_idx])]
            fit_kwargs_q["eval_sample_weight"] = [duration_weights[va_idx]]
            fit_kwargs_q["callbacks"] = [
                lgb.early_stopping(stopping_rounds=200, verbose=False)
            ]
        q_model.fit(
            X.iloc[tr_idx],
            y[tr_idx],
            sample_weight=duration_weights[tr_idx],
            **fit_kwargs_q,
        )
        quantile_oof[va_idx] = q_model.predict(X.iloc[va_idx])
        quantile_models.append(q_model)
    q_seed_full = 222 + 1234
    if model_type == "lgbm":
        quantile_model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile_alpha,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=-1,
            n_estimators=1800,
            min_child_samples=200,
            feature_fraction=0.65,
            bagging_fraction=0.65,
            bagging_freq=1,
            reg_lambda=25.0,
            n_jobs=-1,
            random_state=q_seed_full,
        )
    else:
        quantile_model = GradientBoostingRegressor(
            loss="quantile",
            alpha=quantile_alpha,
            learning_rate=0.03,
            n_estimators=900,
            max_depth=3,
            random_state=q_seed_full,
        )
    fit_kwargs_qf: Dict[str, object] = {}
    if model_type == "lgbm":
        fit_kwargs_qf["eval_set"] = [(X, y)]
        fit_kwargs_qf["eval_sample_weight"] = [duration_weights]
        fit_kwargs_qf["callbacks"] = [
            lgb.early_stopping(stopping_rounds=200, verbose=False)
        ]
    quantile_model.fit(X, y, sample_weight=duration_weights, **fit_kwargs_qf)
    quantile_pred_full = quantile_model.predict(X)
    quantile_pred_full = enforce_phase_floor(
        quantile_pred_full, fallback_base_full, physics_valid
    )
    quantile_oof = enforce_phase_floor(
        quantile_oof, fallback_base_full, physics_valid
    )
    combined_train = enforce_phase_floor(
        0.5 * (pred_train_full_corr + quantile_pred_full),
        fallback_base_full,
        physics_valid,
    )
    combined_oof = enforce_phase_floor(
        0.5 * (oof_pred_corr + quantile_oof),
        fallback_base_full,
        physics_valid,
    )

    metrics_quantile = {
        "train": metrics_report(y, quantile_pred_full),
        "valid": metrics_report(y, quantile_oof),
    }
    metrics_combined = {
        "train": metrics_report(y, combined_train),
        "valid": metrics_report(y, combined_oof),
    }

    direct_oof = np.zeros(len(y))
    direct_models: List[object] = []
    for fold, (tr_idx, va_idx) in enumerate(fold_indices, start=1):
        dir_seed = 500 + fold * 13
        direct_model = lgb.LGBMRegressor(**model_params)
        fit_kwargs_dir: Dict[str, object] = {
            "eval_set": [(X.iloc[va_idx], y[va_idx])],
            "eval_sample_weight": [duration_weights[va_idx]],
            "callbacks": [lgb.early_stopping(stopping_rounds=200, verbose=False)],
        }
        direct_model.fit(
            X.iloc[tr_idx],
            y[tr_idx],
            sample_weight=duration_weights[tr_idx],
            **fit_kwargs_dir,
        )
        direct_oof[va_idx] = direct_model.predict(X.iloc[va_idx])
        direct_models.append(direct_model)
    direct_model_full = lgb.LGBMRegressor(**model_params)
    direct_model_full.fit(X, y, sample_weight=duration_weights)
    direct_train_pred = direct_model_full.predict(X)
    metrics_direct = {
        "train": metrics_report(y, direct_train_pred),
        "valid": metrics_report(y, direct_oof),
    }

    # Use direct head only to avoid dilution
    best_w = 0.0
    blend_train = enforce_phase_floor(
        direct_train_pred,
        fallback_base_full,
        physics_valid,
    )
    blend_oof = enforce_phase_floor(
        direct_oof,
        fallback_base_full,
        physics_valid,
    )
    metrics_ensemble = {
        "train": metrics_report(y, blend_train),
        "valid": metrics_report(y, blend_oof),
        "weight": best_w,
    }

    metrics = {
        "train": metrics_train,
        "valid": metrics_val,
        "corrected": metrics_corr,
        "quantile": metrics_quantile,
        "combined": metrics_combined,
        "direct": metrics_direct,
        "ensemble": metrics_ensemble,
    }
    metrics["tuned_params"] = model_params

    bundle = {
        "feat_names": feat_names,
        "medians": medians,
        "phase_models": phase_models,
        "global_model": global_model,
        "correction_model": correction_model,
        "correction_models": correction_models,
        "quantile_model": quantile_model,
        "quantile_models": quantile_models,
        "quantile_alpha": quantile_alpha,
        "calibration": {"slope": float(slope), "intercept": float(intercept)},
        "metrics": metrics,
        "model_type": model_type,
        "model_params": model_params,
        "phase_avg_rate": phase_avg_rate,
        "global_avg_rate": global_avg_rate,
        "phase_blend_weight": phase_blend_weight,
        "global_blend_weight": global_blend_weight,
        "phase_calibration": phase_calibration,
        "phase_min_rate": phase_min_rate,
        "direct_models": direct_models,
        "direct_model": direct_model_full,
        "ensemble_weight": best_w,
        "poly_feature_names": poly_feature_names,
        "poly_base_cols": poly_cols,
        "poly_degree": POLY_DEGREE,
        "poly_transformer": poly_transformer,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
    }
    bundle_path = os.path.join(outdir, "model_physics.joblib")
    joblib.dump(bundle, bundle_path)
    print(f"Saved model bundle to {bundle_path}")
    metrics_path = os.path.join(outdir, "model_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return bundle


def predict_mode(
    bundle_path: str,
    features_path: str,
    outdir: str,
) -> None:
    feats = pd.read_parquet(features_path)
    bundle = joblib.load(bundle_path)
    feat_names: List[str] = bundle["feat_names"]
    phase_models: Dict[str, object] = bundle["phase_models"]
    global_model: object = bundle["global_model"]
    calibration = bundle.get("calibration", {"slope": 1.0, "intercept": 0.0})
    poly_feature_names: List[str] = bundle.get("poly_feature_names", [])
    poly_base_cols: List[str] = bundle.get("poly_base_cols", POLY_BASE_COLS)
    poly_degree: int = int(bundle.get("poly_degree", POLY_DEGREE))
    poly_transformer: Optional[PolynomialFeatures] = bundle.get("poly_transformer")
    scaler_mean = bundle.get("scaler_mean", {})
    scaler_std = bundle.get("scaler_std", {})
    phase_calibration_bundle: Dict[str, Tuple[float, float]] = bundle.get(
        "phase_calibration", {}
    )
    phase_avg_rate: Dict[str, float] = bundle.get("phase_avg_rate", {})
    global_avg_rate: float = bundle.get("global_avg_rate", 1.0)
    phase_blend_weight: Dict[str, float] = bundle.get("phase_blend_weight", {})
    global_blend_weight: float = bundle.get("global_blend_weight", 0.7)
    phase_min_rate: Dict[str, float] = bundle.get("phase_min_rate", {})
    direct_models: List[object] = bundle.get("direct_models", [])
    direct_model = bundle.get("direct_model")
    ensemble_weight: float = 0.0  # force direct-only at inference

    meta_path = Path(outdir) / FEATURE_META_FILENAME
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        feat_names = meta.get("feat_names", feat_names)
    physics_est, physics_valid, phases, duration_arr, stage_arr = extract_physics_arrays(feats)
    X = feats.reindex(columns=feat_names, fill_value=0.0).copy()
    physics_base = blended_physics_baseline(
        physics_est,
        physics_valid,
        duration_arr,
        phases,
        phase_avg_rate,
        global_avg_rate,
        calibration.get("slope", 0.0),
        calibration.get("intercept", 0.0),
        phase_blend_weight,
        global_blend_weight,
        phase_calibration=phase_calibration_bundle,
        phase_min_rate=phase_min_rate,
    )
    blend_arr = phase_lookup_array(phases, phase_blend_weight, global_blend_weight)
    phase_rate_arr = phase_rate_array(phases, phase_avg_rate, global_avg_rate)
    duration_safe = np.maximum(duration_arr, MIN_DURATION_MIN)
    min_rate_rank = phase_lookup_array(phases, phase_min_rate, 0.5 * global_avg_rate)
    effective_rate_rank = np.maximum(phase_rate_arr, min_rate_rank)
    duration_scale = np.sqrt(np.clip(duration_safe, 1.0, WEIGHT_DURATION_CAP))
    fallback_rank = np.maximum(duration_safe * effective_rate_rank, 1.0)
    X = X.fillna(0.0)
    pred = predict_with_phase_models(
        X,
        physics_base,
        phases,
        phase_models,
        global_model,
        duration_arr,
        stage_arr,
        phase_avg_rate,
        global_avg_rate,
        phase_min_rate,
    )
    corr_models = bundle.get("correction_models", [])
    if corr_models:
        corr_preds = np.column_stack([m.predict(X) for m in corr_models])
        pred += np.mean(corr_preds, axis=1)
    else:
        correction_model = bundle.get("correction_model")
        if correction_model is not None:
            pred += correction_model.predict(X)
    quantile_models = bundle.get("quantile_models", [])
    if quantile_models:
        q_preds = np.column_stack([m.predict(X) for m in quantile_models])
        quantile_pred = np.mean(q_preds, axis=1)
    else:
        quantile_model = bundle.get("quantile_model")
        quantile_pred = (
            quantile_model.predict(X) if quantile_model is not None else np.zeros(len(X))
        )
    quantile_pred = enforce_phase_floor(
        quantile_pred, fallback_rank, physics_valid
    )
    pred = enforce_phase_floor(
        0.5 * (pred + quantile_pred), fallback_rank, physics_valid
    )

    if direct_models:
        dir_preds = np.column_stack([m.predict(X) for m in direct_models])
        direct_pred = np.mean(dir_preds, axis=1)
    elif direct_model is not None:
        direct_pred = direct_model.predict(X)
    else:
        direct_pred = pred.copy()
    direct_pred = enforce_phase_floor(
        direct_pred, fallback_rank, physics_valid
    )
    pred = enforce_phase_floor(
        ensemble_weight * pred + (1.0 - ensemble_weight) * direct_pred,
        fallback_rank,
        physics_valid,
    )
    submission = feats[["idx", "flight_id", "start", "end"]].copy()
    submission["fuel_kg"] = pred
    out_path = os.path.join(outdir, "fuel_final_submission.parquet")
    submission.to_parquet(out_path, index=False)
    print(f"Saved rank predictions to {out_path}")


# %% Interactive configuration
DEFAULT_RESULTS = Path("Results")
FEATURES_TRAIN_PATH = DEFAULT_RESULTS / "features_train.parquet"
FEATURES_RANK_PATH = DEFAULT_RESULTS / "features_final.parquet"
BUNDLE_PATH = DEFAULT_RESULTS / "model_physics.joblib"
MODEL_OUTDIR = DEFAULT_RESULTS
MODEL_TYPE = "lgbm" 


# %% Run training 
os.makedirs(MODEL_OUTDIR, exist_ok=True)
train_mode(
    features_path=str(FEATURES_TRAIN_PATH),
    outdir=str(MODEL_OUTDIR),
    model_type=MODEL_TYPE,
)


# %% Run ranking 
predict_mode(
    bundle_path=str(BUNDLE_PATH),
    features_path=str(FEATURES_RANK_PATH),
    outdir=str(MODEL_OUTDIR),
)


# %%
