"""
Utilities for parsing tabular data with Polars and reporting missing-value statistics.

This module defines a DataParser class that:
- Lazily scans a Parquet dataset
- Computes total row count
- Computes per-column missing-value counts and ratios
- Exposes cached properties for the above
- Optionally writes the missing-value metrics to CSV files
"""

# %% imports
import polars as pl
from pathlib import Path


class DataParser:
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
    def __init__(self, path, suffix: str = "_train") -> None:
        """
        Initialize the DataParser and set up lazy computations.

        This constructor does not trigger any materialization; all computations are
        prepared lazily and collected on-demand via the properties.
        """
        self.path = path

        # Lazily scan the parquet dataset. This avoids loading data immediately.
        self.data = pl.scan_parquet(self.path)
        self.suffix = suffix

        # Total number of rows (lazy). Will be materialized on first access.
        self._row_count = self.data.select(pl.len())

        # Per-column missing value metrics (lazy). Materialized on first access.
        # _na_count: absolute count of nulls per column.
        self._na_count = self.data.select(pl.all().is_null().sum())

        # _na_ratio: per-column ratio of nulls relative to total row count.
        self._na_ratio = self.data.select(pl.all().is_null().sum() / pl.len())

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
    
    def save_na(self, filepath=Path(".")) -> None:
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
        # Ensure both metrics are materialized before writing.
        if isinstance(self._na_count, pl.LazyFrame):
            self._na_count = self._na_count.collect()
            
        if isinstance(self._na_ratio, pl.LazyFrame):
            self._na_ratio = self._na_ratio.collect()
            
        # Write CSV files with the provided suffix.
        self._na_count.write_csv(filepath / f"na_count{self.suffix}.csv")
        self._na_count.write_csv(filepath / f"na_ratio{self.suffix}.csv")
        return


if __name__ == "__main__":
    print("Running parse...")

    # %% data path
    # Path to the dataset. 
    path_to_train = Path(r"data/flights_train")

    # Instantiate the parser with a suffix used in output filenames.
    train_parser = DataParser(path=path_to_train, suffix="_train")
    # %% collect and print
    print(f"Total number of rows: {train_parser.nrows}")

    print("Total number of missing values: ")
    na_count = train_parser.na_count
    print(na_count)

    print("Ratio of missing values: ")
    na_ratio = train_parser.na_ratio
    print(na_ratio)

    # %% save as csv
    # Persist the missing value metrics to CSV files in the current directory.
    train_parser.save_na()