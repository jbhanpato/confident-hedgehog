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
