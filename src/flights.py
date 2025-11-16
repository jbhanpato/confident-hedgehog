"""
Utilities for parsing tabular data with Polars and reporting missing-value statistics.

This module defines a FlightsData class that:
- Lazily scans a Parquet dataset
- Computes total row count
- Computes per-column missing-value counts and ratios
- Exposes cached properties for the above
- Optionally writes the missing-value metrics to CSV files
"""

# %% imports
import polars as pl
import pandas as pd
from pathlib import Path

# type hints
from typing import List


# %% FlightsData class
class FlightsData:
    """
    Parse and summarize a Parquet dataset using Polars' lazy API.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to a Parquet file, a directory of Parquet files, or a glob pattern
        recognized by polars.scan_parquet.
    suffix : str, optional
        Suffix to append to output filenames when saving metrics. Defaults to "_train".

    Attributes
    ----------
    path : str | pathlib.Path
        Original path provided to the parser.
    data : pl.LazyFrame
        Lazily scanned Parquet dataset.
    suffix : str
        Suffix used in exported filenames.
    _row_count : pl.LazyFrame | int
        Lazy expression for total row count, cached to an int upon first collection.
    _na_count : pl.LazyFrame | pl.DataFrame
        Lazy expression for per-column null counts, cached to a DataFrame upon first collection.
    _na_ratio : pl.LazyFrame | pl.DataFrame
        Lazy expression for per-column null ratios, cached to a DataFrame upon first collection.
    """

    def __init__(
            self, 
            path: str | Path, 
            schema: pl.Schema,
            suffix: str = "_train",
        ) -> None:
        """
        Initialize the FlightsData and set up lazy computations.

        This constructor does not trigger any materialization; all computations are
        prepared lazily and collected on-demand via the properties.
        """
        self.path = Path(path) if isinstance(path, str) else path

        # Lazily scan the parquet dataset. This avoids loading data immediately.
        self.data = pl.scan_parquet(
            self.path, 
            schema=schema,
            missing_columns='insert',
            extra_columns='ignore'
        )
        self.data = self.data.rename(
            {
                "u_component_of_wind":"wind_u", 
                "v_component_of_wind":"wind_v"
            }
        )
        self.suffix = suffix

        # Total number of rows (lazy). Will be materialized on first access.
        self._row_count = self.data.select(pl.len())

        # Per-column missing value metrics (lazy). Materialized on first access.
        # _na_count: absolute count of nulls per column.
        self._na_count = self.data.select(pl.all().is_null().sum())

        # _na_ratio: per-column ratio of nulls relative to total row count.
        self._na_ratio = self.data.select(pl.all().is_null().sum() / pl.len())

    def get_keep_cols(self, threshold: float = 0.3) -> List[str]:
        """
        Retrieve columns with missing value ratios below a specified threshold.

        This method identifies columns in the dataset where the ratio of missing values
        is less than the provided threshold (default is 30%). It unpivots the
        `na_ratio` DataFrame to filter for the relevant columns.

        Parameters
        ----------
        threshold : float, optional
            The maximum allowable ratio of missing values for a column to be included.
            Defaults to 0.3.

        Returns
        -------
        List[str]
            A list of column names that have missing value ratios below the specified threshold.
        """
        # Unpivot the na_ratio DataFrame to have columns and their corresponding missing value ratios.
        keep_cols = (
            self.na_ratio.unpivot(variable_name="column", value_name="na_ratio")
            # Filter to retain only columns with missing ratios below or equal to the threshold.
            .filter(pl.col("na_ratio") <= threshold)
            .get_column("column")  # Extract the column names that meet the criteria.
            .to_list()  # Convert the column names to a list.
        )

        # Select only the filtered columns from the original dataset.
        filtered_lf = self.data.select(pl.col(keep_cols))

        return (
            filtered_lf.collect_schema().names()
        )  # Return the names of the kept columns.

    def get_na_count_by_flt(self, collect=False) -> pl.DataFrame | pl.LazyFrame:
        """
        Compute per-flight missing-value ratios for all columns.

        For each flight_id, this method:
        - Computes the group size (n_rows).
        - Computes the ratio of missing values for every column.
        - For float columns: missing = null OR NaN.
        - For non-float columns: missing = null only.

        Parameters
        ----------
        collect : bool, optional
            If True, materialize and return a collected DataFrame.
            If False, return a lazy computation (LazyFrame) without collecting.
            Defaults to False.

        Returns
        -------
        pl.DataFrame | pl.LazyFrame
            If collect is True, a DataFrame with one row per flight_id containing:
            - flight_id
            - n_rows: number of rows in the flight group
            - <col>_r_missing: ratio of missing values for each column
            If collect is False, a LazyFrame representing the same result.
        """
        # Identify float columns so we can treat NaNs as missing in addition to nulls.
        float_cols = [
            c
            for c in self.data.select(pl.selectors.float()).collect_schema().names()
            if c != "flight_id"
        ]

        # All columns except the grouping key.
        all_cols = [c for c in self.data.collect_schema().names() if c != "flight_id"]

        # Start with group size for each flight.
        aggs = [pl.len().alias("n_rows")]

        # Build per-column missing ratio aggregations.
        for c in all_cols:
            if c in float_cols:
                # For float columns, count both nulls and NaNs as missing.
                aggs.append(
                    ((pl.col(c).is_null() | pl.col(c).is_nan()).sum() / pl.len()).alias(
                        f"{c}_r_missing"
                    )
                )
            else:
                # For non-float columns, only nulls are considered missing.
                aggs.append(
                    ((pl.col(c).is_null().sum()) / pl.len()).alias(f"{c}_r_missing")
                )

        # Group by flight_id and apply all aggregations lazily.
        result_lf = self.data.group_by("flight_id").agg(aggs)

        if collect:
            # Materialize the result.
            print("Collecting per flight na_count...")
            result_df = result_lf.collect()

            return result_df
        else:
            return result_lf

    def get_flt_nrows(self, sql_path: str = r"sql/flt_row_cnt.sql") -> pl.DataFrame:
        """
        Execute an SQL query to retrieve row counts for flights.

        Parameters
        ----------
        sql_path : str, optional
            Path to the SQL file containing the query. Defaults to "sql/flt_row_cnt.sql".

        Returns
        -------
        pl.DataFrame
            A DataFrame containing the row counts for flights as per the executed SQL query.
        """
        ssql = self._get_sql(sql_path, "self")

        return self.data.sql(ssql).collect()

    def get_flt_ids(self, sql_path: str = r"sql/flt_ids.sql") -> pl.DataFrame:
        """
        Execute an SQL query to retrieve row counts for flights.

        Parameters
        ----------
        sql_path : str, optional
            Path to the SQL file containing the query. Defaults to "sql/flt_ids.sql".

        Returns
        -------
        pl.DataFrame
            A DataFrame containing the row counts for flights as per the executed SQL query.
        """
        ssql = self._get_sql(sql_path, "self")

        return self.data.sql(ssql).collect()

    @staticmethod
    def _get_sql(file_path: str, table_name: str) -> str:
        """
        Read and prepare an SQL query from a file, replacing the table placeholder with the actual table name.

        Parameters
        ----------
        file_path : str
            Path to the SQL file to read.
        table_name : str
            The name of the table to replace in the SQL query.

        Returns
        -------
        str
            The SQL query with the table name substituted.
        """
        # Read the content of the SQL file
        with open(file_path, "r") as file:
            sql_content = file.read()

        # Replace the template table name with the actual table name
        ssql = sql_content.replace("{TABLE}", table_name)

        return ssql

    @property
    def nrows(self) -> pl.DataFrame:
        """
        Total number of rows in the dataset as an integer.

        Returns
        -------
        int
            The total number of rows. Computed once and cached to avoid recomputation.
        """
        # Cache the collected row count to avoid recomputation
        if isinstance(self._row_count, pl.LazyFrame):
            # collect() yields a 1x1 DataFrame; .item() extracts the scalar value.
            self._row_count = self._row_count.collect().item()

        return self._row_count

    @property
    def na_count(self) -> pl.DataFrame:
        """
        Per-column missing value counts.

        Returns
        -------
        pl.DataFrame
            A single-row DataFrame where each column corresponds to the original dataset
            columns and the value is the count of nulls in that column.
        """
        if isinstance(self._na_count, pl.LazyFrame):
            self._na_count = self._na_count.collect()

        return self._na_count

    @property
    def na_ratio(self) -> pl.DataFrame:
        """
        Per-column missing value ratios.

        Returns
        -------
        pl.DataFrame
            A single-row DataFrame where each column corresponds to the original dataset
            columns and the value is the proportion of nulls in that column (0.0 to 1.0).
        """
        if isinstance(self._na_ratio, pl.LazyFrame):
            self._na_ratio = self._na_ratio.collect()

        return self._na_ratio

    def save_na(self, filepath: str | Path = Path(".")) -> None:
        """
        Save missing-value metrics to CSV files.

        This method writes two files into the provided directory:
        - na_count{suffix}.csv: per-column counts of null values
        - na_ratio{suffix}.csv: per-column ratios of null values

        Parameters
        ----------
        filepath : str | pathlib.Path, optional
            Directory where CSV files will be written. Defaults to current directory.
        """
        filepath = Path(filepath) if isinstance(filepath, str) else filepath

        # Ensure both metrics are materialized before writing.
        if isinstance(self._na_count, pl.LazyFrame):
            self._na_count = self._na_count.collect()

        if isinstance(self._na_ratio, pl.LazyFrame):
            self._na_ratio = self._na_ratio.collect()

        # Write CSV files with the provided suffix.
        self._na_count.write_csv(filepath / f"na_count{self.suffix}.csv")
        self._na_ratio.write_csv(filepath / f"na_ratio{self.suffix}.csv")
        return

    def __len__(self):
        return len(self.get_flt_nrows())

    def __getitem__(self, flight_id: str) -> pl.DataFrame:
        # polars implementation, querying lazyframe of entire folder
        # return self.data.filter(pl.col("flight_id") == flight_id).collect()
        
        # polars implementation, directly loading a single file
        folder = self.path
        
        # Use glob pattern to match files starting with flight_id and ending with .parquet
        pattern = f"{flight_id}_*.parquet"
        
        matched_files = list(folder.glob(pattern))
        
        if not matched_files:
            # also try exact match without suffix in case it's stored like flight_id.parquet
            matched_files = list(folder.glob(f"{flight_id}.parquet"))
            
        if not matched_files:
            raise KeyError(f"No parquet file found for flight_id: {flight_id}")
        
        # Assuming only one file per flight_id
        filepath = matched_files[0]
        
        return pl.read_parquet(filepath)


if __name__ == "__main__":
    import utils
    print("Running flights.py")

    # %% data path
    # Path to the dataset.
    path_to_train = Path(r"data/flights_train")

    # Instantiate the parser with a suffix used in output filenames.
    # Load schema
    schema_flights_yaml = utils.load_config("schema/schema_flights.yaml")
    schema_flights = utils.load_polars_schema_from_yaml(schema_flights_yaml)
    flights_train = FlightsData(path=path_to_train, schema=schema_flights, suffix="_train")

    # %% collect and print
    # print(f"Total number of rows: {flights_train.nrows}")

    # print("Total number of missing values: ")
    # na_count = flights_train.na_count
    # print(na_count)

    # print("Ratio of missing values: ")
    # na_ratio = flights_train.na_ratio
    # print(na_ratio)

    # keep_rows = flights_train.get_keep_cols(threshold=0.3)
    # print(f"Columns with less than 30% missing values globally: {keep_rows}")

    # na_count_by_flt = flights_train.get_na_count_by_flt()
    # print(na_count_by_flt)

    flt_nrows = flights_train.get_flt_nrows()
    print(flt_nrows)

    # # %% save as csv
    # # Persist the missing value metrics to CSV files in the current directory.
    # flights_train.save_na()
