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

    imputed = False
    TAS_computed = False

    track_length_df = None
    meta_df = None
    esad_df = None

    def __post_init__(self):
        self._prep()

    def _prep(self) -> None:
        self.impute()
        self.compute_TAS()
        return

    @utils.timeit(label="Impute", unit="ms")
    def impute(self) -> pl.LazyFrame:
        # TODO: Decide on null-filling, especially for groundspeed
        #       The additional TAS from filling null values can change ESAD
        cols_bfill = ["groundspeed", "track", "wind_u", "wind_v"]

        self.flights.data = (
            self.flights.data
            # .sort(["flight_id", "timestamp"])
            .with_columns(
                [
                    pl.col(c)
                    .sort_by("timestamp")
                    .backward_fill()
                    .forward_fill()
                    .over("flight_id")
                    .alias(c)
                    for c in cols_bfill
                ]
            )
        )

        self.imputed = True

        return self.flights.data

    @utils.timeit(label="TAS compute", unit="ms")
    def compute_TAS(self) -> pl.LazyFrame:
        """Computes the wind triangle for each timestamp.

        This method requires ``groundspeed``, ``track``, ``wind_u`` and
        ``wind_v`` (in knots) to compute true airspeed (``TAS``), and
        ``heading`` features. The groundspeed and the track angle are usually
        available in ADS-B messages; wind information may be included from a
        GRIB file using the :meth:`~traffic.core.Flight.include_grib` method.

        (function imported from traffic library)

        """
        lf = self.flights.data

        required = {
            "groundspeed",
            "track",
            "wind_u",
            "wind_v",
        }
        missing = required - set(self.flights.data.collect_schema().names())
        if missing:
            raise RuntimeError(f"Missing columns: {sorted(missing)}.")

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

    def _join_apt_meta(
        self,
    ):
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
        return self.esad_df

    @utils.timeit(label="Interval agg", unit="ms")
    def agg_interval(self, segs: pl.LazyFrame | None = None):
        # Aggregate features per fuel interval, optionally further split by phase
        agg_exprs = [
            pl.len().alias("n"),
            pl.col("typecode").first(),
            # pl.col("latitude"),
            # pl.col("longitude"),
            pl.col("altitude"),
            pl.col("groundspeed"),
            pl.col("track"),
            pl.col("vertical_rate"),
            pl.col("mach"),
            pl.col("TAS"),
            pl.col("CAS"),
            pl.col("wind_u"),
            pl.col("wind_v"),
            pl.col("temperature"),
            pl.col("specific_humidity"),
            pl.col("fuel_kg").first(),
        ]
        
        esad_expr = (
            # Δt in seconds between consecutive samples (within each group)
            (pl.col("timestamp").diff().dt.total_nanoseconds() / 1_000_000_000.0)
            *
            # trapezoid avg of TAS converted to nm/s
            ((pl.col("TAS") / 3600.0 + (pl.col("TAS") / 3600.0).shift(1)) / 2.0)
        ).sum()
        
        lf = self.flights.data
        fuel_lf = self.metadata.fuel_data.lazy()

        if segs is not None:
            # Validate segs has the expected columns
            required = {"flight_id", "start_time", "end_time", "phase"}
            missing = required - set(segs.collect_schema().names())
            if missing:
                raise RuntimeError(f"Missing columns in segs: {sorted(missing)}.")

            joined = lf.join(fuel_lf, on="flight_id", how="left").join(
                segs.select(["flight_id", "start_time", "end_time", "phase"]),
                on="flight_id",
                how="left",
            )

            joined = utils.normalize_UTC_datetime(
                joined, joined.collect_schema(), cols=["timestamp", "start", "end"]
            )

            joined = (
                # Keep samples that fall within BOTH the fuel interval [start, end]
                # and the phase interval [start_time, end_time]
                joined.filter(
                    pl.col("timestamp").is_between(
                        pl.col("start"), pl.col("end"), closed="both"
                    )
                    # & pl.col("timestamp").is_between(
                    #     pl.col("start_time"), pl.col("end_time"), closed="both"
                    # )
                )
            )
            group_keys = [
                "flight_id",
                "start",
                "end",
                "phase",
                "start_time",
                "end_time",
            ]
        else:
            joined = lf.join(fuel_lf, on="flight_id", how="left")
            
            joined = utils.normalize_UTC_datetime(
                joined, joined.collect_schema(), cols=["timestamp", "start", "end"]
            )
            
            joined = joined.filter(
                pl.col("timestamp").is_between(
                    pl.col("start"), pl.col("end"), closed="both"
                )
            )
            group_keys = ["flight_id", "start", "end"]

        result = (
            joined.group_by(group_keys)
            .agg(agg_exprs, esad_interval=esad_expr)
            .sort(group_keys)
            .collect(engine="streaming")
        )

        result = self._add_flight_time(result)
        result = result.drop(
            [
                'flight_id',
                'start',
                'end',
                'phase',
                'start_time',
                'end_time',
                'n',
                'typecode',
                'altitude',
                'groundspeed',
                'track',
                'vertical_rate',
                'mach',
                'TAS',
                'CAS',
                'wind_u',
                'wind_v',
                'temperature',
                'specific_humidity',
                'fuel_kg',
                'takeoff',
                'landed',
                'flight_time_s',
                'start_proportion',
                'end_proportion'
            ]
        )

        return result

    @staticmethod
    def _delta_sec(start_col, end_col):
        return (pl.col(end_col) - pl.col(start_col)).dt.total_nanoseconds() / 1e9

    def _add_flight_time(self, df: pl.DataFrame) -> pl.DataFrame:
        required = {
            "flight_id",
            "start",
            "end",
            # "takeoff",
            # "landed"
        }
        missing = required - set(df.collect_schema().names())
        if missing:
            raise RuntimeError(f"Missing columns: {sorted(missing)}.")

        flightlist_data = self.metadata.flightlist_data
        flightlist_data = utils.normalize_UTC_datetime(
            flightlist_data, flightlist_data.collect_schema(), ["takeoff", "landed"]
        )

        df = (
            df
            # self.metadata.fuel_data
            # .select(
            #     pl.col(
            #         [
            #             "flight_id",
            #             "start",
            #             "end"
            #         ]
            #     )
            # )
            .join(
                flightlist_data.select(["flight_id", "takeoff", "landed"]),
                on="flight_id",
            )
            .with_columns(flight_time_s=self._delta_sec("takeoff", "landed"))
            .with_columns(
                start_proportion=self._delta_sec("takeoff", "start")
                / pl.col("flight_time_s"),
                end_proportion=self._delta_sec("takeoff", "end")
                / pl.col("flight_time_s"),
            )
        )

        return df


if __name__ == "__main__":
    suffix = "_train"

    # Load schema
    schema_flights_yaml = utils.load_config("schema/schema_flights.yaml")
    schema_flights = utils.load_polars_schema_from_yaml(schema_flights_yaml)

    # Load flight phase data
    segs = pl.read_parquet(f"Results/11232025/segs_df{suffix}_60.parquet")

    flights = FlightsData(
        path=f"C:/Users/nvenkatram3/Box/PRC-data-2025/flights{suffix}_weather", schema=schema_flights, suffix=suffix
    )
    meta = MetaData(path="C:/Users/nvenkatram3/Box/PRC-data-2025", suffix=suffix)
    # meta_train.load() # loaded by default

    geod = Geod(ellps="WGS84")
    process = ProcessFlights(flights=flights, metadata=meta, geod=geod)

    # Enrich flight metadata with airport info and flight gcd
    process.get_flight_meta()

    # Calculate track length for each flight
    process.get_flight_track_length()

    # Calculate Equivalent Still Air Distance for each flight
    process.get_flight_esad()

    # gcd_nm = ( 
    #     process.meta_df
    #     # .select(
    #     #     pl.col(
    #     #         [
    #     #             "flight_id",
    #     #             "aircraft_type",
    #     #             "gcd_nm"
    #     #         ]
    #     #     )
    #     # )
    # )
    gcd_nm = process.meta_df
    track_nm = process.track_length_df
    esad_nm = process.esad_df

    # Merge and print
    merged_meta = gcd_nm.join(track_nm, on="flight_id", how="left").join(
        esad_nm, on="flight_id", how="left"
    )
    merged_meta.write_parquet(f"merged_meta{suffix}.parquet")
    # print(merged_meta)

    # %% create per interval sample
    result = process.agg_interval(segs.lazy())
    # result = process.agg_interval()

    print(result)
    result.write_parquet(f"interval{suffix}.parquet")
    # result.write_parquet(f"interval{suffix}_nopof.parquet")

    # print(result.select(pl.col("groundspeed")))

# %%
