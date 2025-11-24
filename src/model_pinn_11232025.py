from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import polars as pl

try:
    import torch  
    from torch import nn  
    from torch.utils.data import DataLoader, Dataset  
except Exception as exc: 
    raise RuntimeError("PyTorch is required for model_pinn_11232025.py") from exc


ICAO_TO_AIRCRAFT_NAME = {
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

G0 = 9.80665
R_AIR = 287.05287
T0_K = 288.15
P0_PA = 101325.0
LAPSE = -0.0065
ISA_BOUNDARY_M = 11000.0


def load_specs(script_dir: Path) -> pd.DataFrame:
    ac_path = script_dir / "aircraft_data.csv"
    eng_path = script_dir / "engine_data.csv"
    if not ac_path.exists() or not eng_path.exists():
        raise FileNotFoundError("aircraft_data.csv or engine_data.csv not found")
    ac = pd.read_csv(ac_path)
    eng = pd.read_csv(eng_path)
    rows = []
    for icao, ac_name in ICAO_TO_AIRCRAFT_NAME.items():
        match = ac.loc[ac["aircraft"] == ac_name]
        if match.empty:
            continue
        row = match.iloc[0]
        engine_name = str(row.get("engine.default", "")).strip()
        eng_row = eng.loc[eng["name"] == engine_name]
        eng_dict = eng_row.iloc[0] if not eng_row.empty else {}

        def to_float(val):
            try:
                return float(val)
            except (TypeError, ValueError):
                return float("nan")

        rows.append(
            {
                "aircraft_type": icao,
                "eng_name": engine_name,
                "ac_mtow_kg": to_float(row.get("mtow")),
                "ac_mlw_kg": to_float(row.get("mlw")),
                "ac_oew_kg": to_float(row.get("oew")),
                "ac_mfc_kg": to_float(row.get("mfc")),
                "ac_wing_area_m2": to_float(row.get("wing.area")),
                "ac_drag_cd0": to_float(row.get("drag.cd0")),
                "ac_drag_k": to_float(row.get("drag.k")),
                "eng_max_thrust": to_float(eng_dict.get("max_thrust")),
                "eng_cruise_sfc": to_float(eng_dict.get("cruise_sfc")),
            }
        )
    return pd.DataFrame(rows)


def physics_baseline(df: pd.DataFrame, specs: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    merged = df.copy()
    merged["aircraft_type"] = merged["aircraft_type"].fillna(merged["typecode"])
    merged = merged.merge(specs, on="aircraft_type", how="left")

    duration_min = (merged["end"] - merged["start"]).dt.total_seconds() / 60.0
    duration_min = duration_min.fillna(0.0)

    alt_ft = merged["altitude"].fillna(merged["start_proportion"] * 0.0)
    alt_m = np.maximum(0.0, alt_ft.to_numpy(dtype=float) * 0.3048)
    temp = np.where(
        alt_m <= ISA_BOUNDARY_M,
        T0_K + LAPSE * alt_m,
        T0_K + LAPSE * ISA_BOUNDARY_M,
    )
    exp_term = -G0 / (LAPSE * R_AIR)
    const_pressure = P0_PA * ((T0_K + LAPSE * ISA_BOUNDARY_M) / T0_K) ** exp_term
    pressure = np.where(
        alt_m <= ISA_BOUNDARY_M,
        P0_PA * np.power(temp / T0_K, exp_term),
        const_pressure * np.exp(-G0 * (alt_m - ISA_BOUNDARY_M) / (R_AIR * temp)),
    )
    density = pressure / (R_AIR * temp)

    tas_knots = merged["TAS"].fillna(merged["groundspeed"]).fillna(250.0).to_numpy(dtype=float)
    tas_ms = np.maximum(30.0, tas_knots * 0.514444)

    wing_area = merged["ac_wing_area_m2"].fillna(122.0).to_numpy(dtype=float)
    weight = merged["ac_mtow_kg"].fillna(78000.0).to_numpy(dtype=float) * 0.88
    dyn_pressure = 0.5 * density * tas_ms**2
    lift_coeff = np.where(
        dyn_pressure * wing_area > 0,
        weight * G0 / (dyn_pressure * wing_area),
        0.0,
    )
    cd0 = merged["ac_drag_cd0"].fillna(0.02).to_numpy(dtype=float)
    drag_k = merged["ac_drag_k"].fillna(0.045).to_numpy(dtype=float)
    drag = dyn_pressure * wing_area * (cd0 + drag_k * lift_coeff**2)

    sfc = merged["eng_cruise_sfc"].fillna(6.8e-07).to_numpy(dtype=float)
    large = sfc > 1e-3
    sfc[large] = (sfc[large] * 0.45359237 / 3600.0) / 4.4482216

    thrust_limit = merged["eng_max_thrust"].fillna(150000.0).to_numpy(dtype=float)
    thrust = np.minimum(np.maximum(drag, 0.0), thrust_limit)
    fuel_flow = thrust * sfc * 60.0
    fuel_est = np.maximum(0.0, fuel_flow * duration_min.to_numpy(dtype=float))

    return fuel_est.astype(float), fuel_flow.astype(float)


class FuelDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, physics: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.physics = torch.tensor(physics, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return self.X.size(0)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx], self.physics[idx]


class PINNRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Artifact:
    feature_names: List[str]
    mean: List[float]
    std: List[float]
    phase_cols: List[str]
    model_state: dict

    def save(self, path: Path) -> None:
        payload = {
            "feature_names": self.feature_names,
            "mean": self.mean,
            "std": self.std,
            "phase_cols": self.phase_cols,
        }
        (path.with_suffix(".json")).write_text(json.dumps(payload, indent=2))
        torch.save(self.model_state, path)

    @staticmethod
    def load(path: Path) -> "Artifact":
        meta = json.loads(path.with_suffix(".json").read_text())
        state = torch.load(path, map_location="cpu")
        return Artifact(
            feature_names=meta["feature_names"],
            mean=meta["mean"],
            std=meta["std"],
            phase_cols=meta["phase_cols"],
            model_state=state,
        )


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    drop_cols = [
        "fuel_kg",
        "flight_time_s",
        "start_proportion",
        "end_proportion",
        "esad_interval",
    ]
    numeric_cols = [c for c in numeric_cols if c not in drop_cols]
    base = df[numeric_cols].copy()
    phase_dummies = pd.get_dummies(df["phase"].fillna("UNKNOWN"), prefix="phase")
    full = pd.concat([base, phase_dummies], axis=1)
    full = full.replace([np.inf, -np.inf], np.nan).fillna(full.median())
    feature_names = full.columns.tolist()
    return full, feature_names


def split_by_flight(df: pd.DataFrame, train_ratio: float = 0.8, seed: int = 42):
    flights = df["flight_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(flights)
    split = int(len(flights) * train_ratio)
    train_flights = set(flights[:split])
    mask = df["flight_id"].isin(train_flights)
    return mask


def train_mode(args: argparse.Namespace) -> None:
    specs = load_specs(Path(__file__).parent)
    intervals = pl.read_parquet(args.intervals)
    df = intervals.to_pandas()
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df["end"] = pd.to_datetime(df["end"], utc=True)
    df = df.dropna(subset=["fuel_kg"])

    physics, flow = physics_baseline(df, specs)
    df["physics_fuel"] = physics
    df["physics_flow"] = flow

    feature_frame, feature_names = prepare_features(df)
    mean = feature_frame.mean()
    std = feature_frame.std().replace(0, 1.0)
    X = ((feature_frame - mean) / std).to_numpy(dtype=np.float32)
    y = df["fuel_kg"].to_numpy(dtype=np.float32)
    phys = df["physics_fuel"].fillna(np.nanmedian(df["physics_fuel"])).to_numpy(dtype=np.float32)

    train_mask = split_by_flight(df, seed=args.seed)
    X_tr, X_val = X[train_mask], X[~train_mask]
    y_tr, y_val = y[train_mask], y[~train_mask]
    p_tr, p_val = phys[train_mask], phys[~train_mask]

    train_ds = FuelDataset(X_tr, y_tr, p_tr)
    val_ds = FuelDataset(X_val, y_val, p_val)

    model = PINNRegressor(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for xb, yb, pb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            data_loss = criterion(pred, yb)
            phys_loss = criterion(pred, pb)
            loss = data_loss + args.lambda_phys * phys_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        total_loss /= len(train_ds)
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                preds = []
                targets = []
                for xb, yb, _ in val_loader:
                    preds.append(model(xb).numpy())
                    targets.append(yb.numpy())
            preds = np.concatenate(preds)
            targets = np.concatenate(targets)
            mae = np.mean(np.abs(preds - targets))
            rmse = np.sqrt(np.mean((preds - targets) ** 2))
            print(f"Epoch {epoch+1:03d} TrainLoss={total_loss:.2f} ValMAE={mae:.1f} ValRMSE={rmse:.1f}")

    artifact = Artifact(
        feature_names=feature_names,
        mean=mean.tolist(),
        std=std.tolist(),
        phase_cols=[c for c in feature_frame.columns if c.startswith("phase_")],
        model_state=model.state_dict(),
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    model_path = args.outdir / "pinn_model.pth"
    artifact.save(model_path)
    print(f"Saved PINN model to {model_path}")


def inference_mode(args: argparse.Namespace) -> None:
    specs = load_specs(Path(__file__).parent)
    intervals = pl.read_parquet(args.intervals)
    df = intervals.to_pandas()
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df["end"] = pd.to_datetime(df["end"], utc=True)

    physics, flow = physics_baseline(df, specs)
    df["physics_fuel"] = physics
    df["physics_flow"] = flow
    feature_frame, feature_names = prepare_features(df)
    artifact = Artifact.load(args.model_path)
    mean = np.array(artifact.mean)
    std = np.array(artifact.std)

    selected = feature_frame[artifact.feature_names]
    centered = selected.to_numpy(dtype=np.float32)
    X = (centered - mean) / std
    model = PINNRegressor(input_dim=X.shape[1])
    model.load_state_dict(artifact.model_state)
    model.eval()

    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).numpy().ravel()
    preds = np.clip(preds, 0.0, None)
    output = df[["flight_id", "start", "end"]].copy()
    output["fuel_kg"] = preds
    args.outdir.mkdir(parents=True, exist_ok=True)
    out_path = args.outdir / "fuel_rank_submission.parquet"
    pl.from_pandas(output).write_parquet(out_path)
    print(f"Saved rank predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Physics-informed neural network for fuel burn.")
    parser.add_argument("--mode", choices=["train", "rank"], default="train")
    parser.add_argument("--intervals", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("Results") / "11232025")
    parser.add_argument("--model-path", type=Path, default=Path("Results") / "11232025" / "pinn_model.pth")
    parser.add_argument("--lambda-phys", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train_mode(args)
    else:
        inference_mode(args)


if __name__ == "__main__":
    main()
