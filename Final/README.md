# Fuel Burn Prediction Pipeline

Build features from flight trajectories, train a physics-guided LightGBM model, and produce fuel burn predictions for train, rank, and final intervals.

## Key Files
- **features.py**: Feature pipeline. Reads train or combined rank+final interval parquet files, joins flight metadata, computes physics-derived features, engineered ratios/logs, polynomial interactions, and standardized `_normal` columns. Saves `features_train.parquet` / `features_final.parquet` plus `features_meta.json`.
- **traj_utils.py**: Loads trajectory parquet files (train/rank/final), computes interval kinematics (start/mid/end), ESAD, wind features, and stage lengths.
- **mass_utils.py**: Loads aircraft/engine reference tables and estimates takeoff weight when missing.
- **model_physics_lgbm.py**: Trains and predicts fuel burn. Blends physics and a linear ESAD × (TOW/MTOW) baseline, fits phase-specific LightGBM regressors, and outputs predictions.
- **Supporting helpers**: `fill_utils.py` (fill defaults), `helpers_numeric.py` (robust numeric parsing), `slice_utils.py` (temporal slice features), `traj_utils.py` (trajectory loading/ESAD/stage lengths), `mass_utils.py` (aircraft/engine tables, takeoff weight estimation).

## Data Inputs (expected under `data/`)
- Train intervals: `fuel_train.parquet`, `flightlist_train.parquet`
- Rank intervals: `fuel_rank_submission.parquet`, `flightlist_rank.parquet`
- Final intervals: `fuel_final_submission.parquet`, `flightlist_final.parquet`
- Trajectories: `flights_train(_weather)/`, `flights_rank(_weather)/`, `flights_final(_weather)/`
- Airports: `apt.parquet`
- Reference tables: `aircraft_type_masses.csv`, `aircraft_data.csv`, `engine_data.csv` (obtained using OpenAI)

## How to Reproduce
1) **Generate features**: Run `features.py` with `mode="train"` to build training features, and with `mode="rank"` to build combined rank+final features. Point `root` to your `data/` directory and `outdir` to `Results/`. Outputs are `features_train.parquet`, `features_final.parquet`, and `features_meta.json`.
2) **Train model**: Execute `model_physics_lgbm.py` (or call `train_mode`) using the training features in `Results/`. This produces the model bundle (`model_physics.joblib`), metrics, and diagnostics under `Results/`.
3) **Predict on rank+final**: Call `predict_mode` in `model_physics_lgbm.py` with the saved bundle and `features_final.parquet`. The submission parquet is written as `fuel_final_submission.parquet` in `Results/`.

## Features (what’s generated)
- Interval kinematics: start/mid/end altitude, groundspeed, vertical rate, Mach/TAS/CAS, winds, great-circle distance, ESAD.
- Phase segmentation: per-interval phase (CLIMB/LEVEL/DESCENT) from altitude deltas, plus one-hot flags.
- Physics estimates: thrust/drag/fuel flow/fuel burn per interval from aircraft/engine parameters and kinematics.
- Engineered ratios/logs: ESAD/stage/TOW ratios, duration ratios, logs, and selected polynomial interactions; all standardized into `_normal` columns.
- Metadata: `features_meta.json` stores medians, scaler stats, and the exact column list for inference.

## Model Summary
- Baseline: Blended physics fuel estimate + linear ESAD × (TOW/MTOW). The physics part computes thrust/drag/fuel flow from kinematics and aircraft/engine parameters; the linear part enforces the cruise-like relation fuel ∝ distance × weight. They are averaged to form a robust starting point before learning residuals.
- Features: Normalized `_normal` columns from `features_meta.json`, including the physics block, ESAD/stage/TOW ratios, phase/aircraft/engine one-hot, and polynomial interactions on core continuous features. Medians and scalers are stored so inference uses the exact same normalization.
- Training: Phase-specific and global LightGBM regressors fit residuals on top of the baseline using robust objectives (L1/Huber), duration-based weights, and phase minimum burn floors to avoid tiny predictions. Hyperparameters (leaves, min_child_samples, feature/bagging fractions, estimators) are tuned via small CV grids (3–5 folds on phase/flight splits) to pick the best RMSE. Inference uses the direct head (no ensemble dilution) to better match rank behavior; the baseline acts as a safety net for sparse or noisy segments.
- Outputs: The model bundle (`joblib`) contains the trained models, feature names, medians, scaler stats, and blend settings so you can load it and run `predict_mode` on the saved features without re-fitting.

## Notes
- Rank mode automatically appends `fuel_final_submission.parquet` and combines `flightlist_rank.parquet` + `flightlist_final.parquet`.
- Trajectory lookup searches `flights_*` and `flights_*_weather` across train/rank/final folders, with root fallbacks.
