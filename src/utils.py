from ruamel.yaml import YAML
import polars as pl

import time
import inspect
from functools import wraps
from typing import Callable, Optional, Any


def load_config(path_to_config):
    # # YAML Config
    yaml = YAML()
    with open(path_to_config, "r", encoding="utf8") as f:
        configs = yaml.load(f)
    return configs


def load_polars_schema_from_yaml(schema_data):
    polars_schema_dict = {}
    for col_name, col_type_str in schema_data.items():
        # Convert string representation of type to Polars DataType object
        if "Datetime(" in col_type_str:
            # Extract time unit and timezone from the string
            time_unit = col_type_str.split("'")[1]
            time_zone_str = col_type_str.split("time_zone=")[-1].strip(")")
            time_zone = None if time_zone_str == 'None' else time_zone_str
            polars_schema_dict[col_name] = pl.Datetime(
                time_unit=time_unit, time_zone=time_zone
            )  # Adjust if timezone is present
        elif hasattr(pl, col_type_str):
            polars_schema_dict[col_name] = getattr(pl, col_type_str)()
        else:
            raise ValueError(f"Unknown Polars data type: {col_type_str}")

    return pl.Schema(polars_schema_dict)




def normalize_UTC_datetime(lf, schema, cols):
    """
    Normalize one or more datetime columns to UTC in-place.

    Args:
        lf: Polars LazyFrame or DataFrame
        schema: pl.Schema describing expected dtypes (used to decide conversion path)
        cols: str or list[str] of column names to normalize
    Returns:
        lf with the given columns converted to timezone-aware UTC Datetime and
        rows containing nulls in any of those columns dropped.
    """
    # Accept a single column name or a list of names
    col_list = [cols] if isinstance(cols, str) else list(cols)
    if len(col_list) == 0:
        return lf

    exprs = []
    for c in col_list:
        ts_dtype = schema.get(c)
        if ts_dtype == pl.Utf8:
            ts_expr = pl.col(c).str.strptime(pl.Datetime, strict=False, time_zone="UTC")
        elif isinstance(ts_dtype, pl.datatypes.Datetime):
            # Attach/convert to UTC as needed
            if ts_dtype.time_zone is None:
                ts_expr = pl.col(c).dt.replace_time_zone("UTC")
            else:
                ts_expr = pl.col(c).dt.convert_time_zone("UTC")
        else:
            # Fallback: try cast to Datetime then attach UTC
            ts_expr = pl.col(c).cast(pl.Datetime).dt.replace_time_zone("UTC")
        exprs.append(ts_expr.alias(c))

    lf = lf.with_columns(exprs).drop_nulls(col_list)
    
    return lf



def timeit(
    _func: Optional[Callable] = None,
    *,
    label: Optional[str] = None,
    logger: Optional[Any] = None,
    unit: str = "s",
):
    """
    Decorator to time function execution.

    Usage:
      @timeit
      def f(): ...

      @timeit(label="compute_esad", unit="ms")
      def g(): ...

      @timeit(logger=my_logger)
      async def h(): ...

    Args:
      label: Optional label to include in the log line. Defaults to function name.
      logger: Optional logger with .info(msg). If None, prints to stdout.
      unit: 's' (seconds) or 'ms' (milliseconds). Default 's'.
    """
    factor = 1.0 if unit == "s" else 1000.0
    unit_str = unit

    def _decorate(func: Callable):
        log_name = label or func.__name__

        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    elapsed = (time.perf_counter() - start) * factor
                    msg = f"[timeit] {log_name}: {elapsed:.3f} {unit_str}"
                    if logger:
                        logger.info(msg)
                    else:
                        print(msg)
                    # stash last elapsed for programmatic access
                    setattr(async_wrapper, "last_elapsed", elapsed)

            return async_wrapper

        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = (time.perf_counter() - start) * factor
                msg = f"[timeit] {log_name}: {elapsed:.3f} {unit_str}"
                if logger:
                    logger.info(msg)
                else:
                    print(msg)
                setattr(wrapper, "last_elapsed", elapsed)

        return wrapper

    return _decorate if _func is None else _decorate(_func)
