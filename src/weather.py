from fastmeteo.source import ArcoEra5
import pandas as pd
from pathlib import Path
import os
from tqdm import tqdm

# %% configs
LOCAL = True
DEBUG = True


class WeatherData:
    def __init__(
        self,
        source: str = "ArcoEra5",
        local_store: str = "tmp/era5_zarr",
    ) -> None:
        self.source = source
        self.local_store = local_store

        if self.source == "ArcoEra5":
            self.grid = ArcoEra5(local_store=self.local_store)

    def pull_flight_weather(self, flight):
        return self.grid.interpolate(flight)


def get_parquet_list(path: str | Path) -> list:
    if isinstance(path, str):
        path = Path(path)
    elif isinstance(path, Path):
        pass

    return list(path.glob("*.parquet"))


def save_parquet(df, filepath):
    df.to_parquet(filepath, index=None)


if __name__ == "__main__":
    local_store = "/mnt/prox-hdd/data/tmp/era5_zarr"
    weather = WeatherData(source="ArcoEra5", local_store=local_store)

    path_to_flights = Path("data/flights_train")
    files = get_parquet_list(path_to_flights)

    path_out = Path("data/flights_train_weather")
    path_out.mkdir(parents=True, exist_ok=True)

    existing_files = set(os.listdir(path_out))
    print(f"Number of existing files = {len(existing_files)}") if DEBUG else None

    files_to_interp = [
        f for f in files if f.stem not in [x.split("_")[0] for x in existing_files]
    ]
    (
        print(f"Number of files to pull weather data = {len(files_to_interp)}")
        if DEBUG
        else None
    )

    for f in tqdm(files_to_interp):
        #   print(f)
        name = f.stem
        df = pd.read_parquet(f)
        df = weather.pull_flight_weather(df)
        save_parquet(df, path_out / f"{name}_weather.parquet")
