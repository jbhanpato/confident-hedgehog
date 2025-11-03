import polars as pl
from pathlib import Path

path_to_train = Path(r"data/flight_train")
files = list(path_to_train.glob("*.parquet"))

lf = pl.scan_parquet(files)

print("Test")
