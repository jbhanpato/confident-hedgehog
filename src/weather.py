import fastmeteo as fm
from fastmeteo.source import ArcoEra5
import polars as pl
from metadata import MetaData
from flights import FlightsData
from pathlib import Path


class WeatherData:
    # TODO: Script to save weather data per flight to local
    def __init__(
        self,
        meta: MetaData,
        flights: FlightsData,
        source: str = "ArcoEra5",
        local_store: str = "tmp/era5_zarr",
    ) -> None:
        self.meta = meta
        self.flights = flights
        self.source = source
        self.local_store = local_store

        if self.source == "ArcoEra5":
            self.grid = ArcoEra5(local_store=self.local_store)

        self.weather_data = None

    def presync_data(self) -> None:
        return

    def pull_flight_weather(self, flight):
        return self.grid.interpolate(flight)


if __name__ == "__main__":
    train_meta = MetaData(path="data", suffix="_train")
    train_meta.load()

    min_date = train_meta.flightlist_data.select(pl.col("flight_date").min()).item()
    max_date = train_meta.flightlist_data.select(pl.col("flight_date").max()).item()

    print(f"Date Range: {min_date} to {max_date}")

    flights = FlightsData(path="data/flights_train", suffix="_train")

    #   n_flights = len(flights)
    #   print(f"Number of flights: {n_flights}")

    flt_id = "prc793748507"
    flight = flights[flt_id]
    print(flight)

    # pull weather for a flight
    weather = WeatherData(meta=train_meta, flights=flights)
    print(weather.pull_flight_weather(flight.to_pandas()))
