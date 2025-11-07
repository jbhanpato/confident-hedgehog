import fastmeteo as fm
from fastmeteo.source import ArcoEra5
import polars as pl
from metadata import MetaData
from flights import FlightsData


class WeatherData:
    def __init__(self, meta, flight) -> None:
        pass

    def presync_data(self) -> None:
        return


if __name__ == "__main__":
    train_meta = MetaData(path="data", suffix="_train")
    train_meta.load()

    min_date = train_meta.flightlist_data.select(pl.col("flight_date").min())
    max_date = train_meta.flightlist_data.select(pl.col("flight_date").max())

    print(f"Date Range: {min_date}-{max_date}")
