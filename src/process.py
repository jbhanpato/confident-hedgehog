# %% imports
import polars as pl
import pandas as pd
import numpy as np
from pathlib import Path
from pyproj import Geod
from dataclasses import dataclass

# type hints
from typing import List

# modules
from shapely import LineString, to_wkb
from metadata import MetaData
from flights import FlightsData
import utils


@dataclass
class ProcessFlights:
    """
    ProcessFlights encapsulates operations for processing flight trajectory data.

    Attributes:
        flights: Source flights dataset wrapper containing flight observations.
        metadata: Metadata helper object with schema and configuration.
        flight_col: Column name identifying a unique flight.
        lat_col: Column name for latitude values in decimal degrees.
        lon_col: Column name for longitude values in decimal degrees.
        geod: Geodesic parameter for computing geodesic distances between two points.

        track_length_df: dataframe of flight_id with track_nm column.
        meta_df: dataframe of flightlist_data with airport coordiates and gcd_nm columns added.
    """

    flights: FlightsData
    metadata: MetaData
    geod: Geod
    flight_col: str = "flight_id"
    time_col: str = "timestamp"
    lat_col: str = "latitude"
    lon_col: str = "longitude"
    lon_col: str = "longitude"

    TAS_computed = False
    track_length_df = None
    meta_df = None
    esad_df = None

    @utils.timeit(label="GCD compute", unit="ms")
    def get_flight_meta(self) -> pl.DataFrame:
        if self.meta_df is not None:
            return self.meta_df
        else:
            self.meta_df = self._join_apt_meta()
            self.meta_df = self._add_distance_nm_batch(self.meta_df)
            return self.meta_df

    def get_flight_track_length(self) -> pl.DataFrame:
        """
        Get dataframe of track length by flight, as computed using geodesic distance

        Returns
        -------
        pl.DataFrame
            _description_
        """
        if self.track_length_df is not None:
            return self.track_length_df
        else:
            return self._calc_flight_track_length()

    def get_flight_esad(self) -> pl.DataFrame:
        if self.esad_df is not None:
            return self.esad_df
        else:
            if not self.TAS_computed:
                self.compute_TAS()

            return self._esad_per_flight()

    def _join_apt_meta(self):
        with pl.SQLContext(
            flight_meta=self.metadata.flightlist_data, apt_meta=self.metadata.apt_data
        ) as ctx:
            sql = """
            SELECT m.*,
            d.longitude as dep_lon,
            d.latitude as dep_lat,
            d.elevation as dep_elev,
            a.longitude as arr_lon,
            a.latitude as arr_lat,
            a.elevation as arr_elev
            FROM flight_meta m
            LEFT JOIN apt_meta d on d.icao = m.origin_icao
            LEFT JOIN apt_meta a on a.icao = m.destination_icao
            """

            meta_df = ctx.execute(sql)

        return meta_df.collect()

    def _add_distance_nm_batch(
        self, batch: pl.DataFrame, out_col: str = "gcd_nm"
    ) -> pl.DataFrame:
        lons1 = batch["dep_lon"].to_numpy()
        lats1 = batch["dep_lat"].to_numpy()
        lons2 = batch["arr_lon"].to_numpy()
        lats2 = batch["arr_lat"].to_numpy()

        _, _, dist_m = self.geod.inv(lons1, lats1, lons2, lats2)
        dist_nm = dist_m / 1852.0
        return batch.with_columns(pl.Series(out_col, dist_nm))

    @utils.timeit(label="Track length compute", unit="ms")
    def _calc_flight_track_length(
        self,
        order_by: str | None = None,
        METERS_PER_NM: float = 1852.0,
    ) -> pl.DataFrame:
        sort_keys = [self.flight_col] + ([order_by] if order_by else [])
        lf = self.flights.data.drop_nulls([self.lon_col, self.lat_col]).sort(sort_keys)

        grouped = lf.group_by(self.flight_col, maintain_order=True).agg(
            [
                pl.col(self.lon_col).implode().alias("_lons"),
                pl.col(self.lat_col).implode().alias("_lats"),
                pl.format("{} {}", pl.col(self.lon_col), pl.col(self.lat_col))
                .implode()
                .alias("_coords"),
            ]
        )

        # wkt_expr = (
        #     pl.when(pl.col("_coords").list.len() < 2)
        #       .then(pl.lit("LINESTRING EMPTY"))
        #       .otherwise(pl.concat_str([pl.lit("LINESTRING ("), pl.col("_coords").list.join(", "), pl.lit(")")]))
        #       .alias("geometry_wkt")
        # )

        len_expr = (
            pl.struct(["_lons", "_lats"])
            .map_elements(
                lambda s: (
                    0.0
                    if len(s["_lons"]) < 2
                    else self.geod.line_length(s["_lons"], s["_lats"]) / METERS_PER_NM
                ),
                return_dtype=pl.Float64,
            )
            .alias("track_nm")
        )

        self.track_length_df = grouped.select(self.flight_col, len_expr).collect()

        return self.track_length_df

    @utils.timeit(label="TAS compute", unit="ms")
    def compute_TAS(self) -> pl.DataFrame:
        """Computes the wind triangle for each timestamp.

        This method requires ``groundspeed``, ``track``, ``wind_u`` and
        ``wind_v`` (in knots) to compute true airspeed (``TAS``), and
        ``heading`` features. The groundspeed and the track angle are usually
        available in ADS-B messages; wind information may be included from a
        GRIB file using the :meth:`~traffic.core.Flight.include_grib` method.

        """
        lf = self.flights.data

        required = {
            "groundspeed",
            "track",
            "u_component_of_wind",
            "v_component_of_wind",
        }
        missing = required - set(self.flights.data.collect_schema().names())
        if missing:
            raise RuntimeError(f"Missing columns: {sorted(missing)}.")

        # TODO: Decide on null-filling, especially for groundspeed
        #       The additional TAS from filling null values can change ESAD
        # TODO: Move fill_null to flights.py FlightsData
        # Backward-fill per flight_id, ordered by timestamp
        cols_bfill = ["groundspeed", "track", "wind_u", "wind_v"]
        lf = (
            lf
            # .sort(["flight_id", "timestamp"])
            .with_columns(
                [
                    pl.col(c)
                    .sort_by("timestamp")
                    .backward_fill()
                    .over("flight_id")
                    .alias(c)
                    for c in cols_bfill
                ]
            )
        )

        track_rad = pl.col("track") * (np.pi / 180.0)

        lf = (
            lf.with_columns(
                tas_x=pl.col("groundspeed") * np.sin(track_rad) - pl.col("wind_u"),
                tas_y=pl.col("groundspeed") * np.cos(track_rad) - pl.col("wind_v"),
            )
            .with_columns(
                TAS=(pl.col("tas_x") ** 2 + pl.col("tas_y") ** 2).sqrt(),
                heading_rad=pl.arctan2(pl.col("tas_y"), pl.col("tas_x")),
            )
            .with_columns(
                heading=((90.0 - pl.col("heading_rad") * 180.0 / np.pi) % 360.0),
            )
            .drop(["tas_x", "tas_y", "heading_rad"])
        )

        self.TAS_computed = True

        self.flights.data = lf
        return self.flights.data

    @utils.timeit(label="ESAD compute", unit="ms")
    def _esad_per_flight(self) -> pl.DataFrame:
        lf = self.flights.data

        esad_expr = (
            # Δt in seconds between consecutive samples (within each group)
            (pl.col("timestamp").diff().dt.total_nanoseconds() / 1_000_000_000.0)
            *
            # trapezoid avg of TAS converted to nm/s
            ((pl.col("TAS") / 3600.0 + (pl.col("TAS") / 3600.0).shift(1)) / 2.0)
        ).sum()

        out = (
            lf.select("flight_id", "timestamp", "TAS")
            .filter(pl.col("timestamp").is_not_null() & pl.col("TAS").is_finite())
            # .sort(["flight_id", "timestamp"])
            .group_by("flight_id")
            .agg(esad=esad_expr)
            .collect()
        )

        self.esad_df = out
        return out

    # def _esad_per_flight(self) -> pl.DataFrame:
    #     # .over(flight_id) implementation
    #     lf = self.flights.data

    #     out = (
    #         lf
    #         .select("flight_id", "timestamp", "TAS")
    #         .filter(pl.col("timestamp").is_not_null() & pl.col("TAS").is_finite())
    #         # .sort(["flight_id", "timestamp"])
    #         .with_columns(
    #             TAS_nms=(pl.col("TAS") / 3600.0),
    #             dt_s=(pl.col("timestamp").diff().over("flight_id").dt.total_nanoseconds() / 1_000_000_000.0)
    #         )
    #         .with_columns(
    #             y_avg=((pl.col("TAS_nms") + pl.col("TAS_nms").shift(1).over("flight_id")) / 2.0),
    #         )
    #         .with_columns(
    #             trap=pl.col("dt_s") * pl.col("y_avg"),
    #         )
    #         .with_columns(
    #             # Sum of trapezoids per flight as a window aggregate
    #             esad=pl.col("trap").sum().over("flight_id"),
    #         )
    #         # keep one row per flight_id (last row has the full window sum)
    #         .select("flight_id", "esad")
    #         .unique(subset=["flight_id"], keep="last")
    #         .collect()
    #     )

    #     self.esad_df = out
    #     return out


@utils.timeit(label="Interval agg", unit="ms")
def agg_interval(lf: pl.LazyFrame):
    # TODO: impute
    # TODO: Aggregate as usable features
    agg_exprs = [
        pl.len().alias("n"),
        pl.col("typecode").first(),
        # pl.col("latitude"),
        # pl.col("longitude"),
        pl.col("altitude"),
        pl.col("groundspeed"),  # TODO: Must fill before computing TAS
        pl.col("track"),    
        pl.col("vertical_rate"),# TODO: Smooth or re-calculate from altitude
        pl.col("mach"),
        pl.col("TAS"),
        pl.col("CAS"),
        pl.col("wind_u"),
        pl.col("wind_v"),
        pl.col("temperature"),
        pl.col("specific_humidity"),
        pl.col("fuel_kg").first(),
    ]

    result = (
        lf.join(
            meta_train.fuel_data.lazy(), on="flight_id", how="inner"
        )
        .filter(
            pl.col("timestamp").is_between(
                pl.col("start"), pl.col("end"), closed="both"
            )
        )
        .group_by(["flight_id", "start", "end"])
        .agg(agg_exprs)
        .sort(["flight_id", "start", "end"])
        .collect(engine="streaming")
    )

    return result


if __name__ == "__main__":
    # Load schema
    schema_flights_yaml = utils.load_config("schema/schema_flights.yaml")
    schema_flights = utils.load_polars_schema_from_yaml(schema_flights_yaml)

    flights_train = FlightsData(
        path="data/flights_train_weather", schema=schema_flights
    )
    meta_train = MetaData(path="data")
    # meta_train.load() # loaded by default

    geod = Geod(ellps="WGS84")
    process_train = ProcessFlights(
        flights=flights_train, metadata=meta_train, geod=geod
    )

    # # Enrich flight metadata with airport info and flight gcd
    # process_train.get_flight_meta()

    # # Calculate track length for each flight
    # process_train.get_flight_track_length()

    # # Calculate Equivalent Still Air Distance for each flight
    # process_train.get_flight_esad()

    gcd_nm = (
        process_train.meta_df
        # .select(
        #     pl.col(
        #         [
        #             "flight_id",
        #             "aircraft_type",
        #             "gcd_nm"
        #         ]
        #     )
        # )
    )
    track_nm = process_train.track_length_df
    esad_nm = process_train.esad_df

    # Merge and print
    merged_meta = (
        gcd_nm
        .join(track_nm, on="flight_id", how="left")
        .join(esad_nm, on="flight_id", how="left")
    )
    merged_meta.write_parquet("merged_meta_train.parquet")
    print(merged_meta)

    # %% create per interval sample
    result = agg_interval(flights_train.data)
    

    print(result)
