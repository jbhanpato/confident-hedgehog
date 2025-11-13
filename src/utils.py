from ruamel.yaml import YAML
import polars as pl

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
            polars_schema_dict[col_name] = pl.Datetime(time_unit=time_unit, time_zone=time_zone)  # Adjust if timezone is present
        elif hasattr(pl, col_type_str):
            polars_schema_dict[col_name] = getattr(pl, col_type_str)()
        else:
            raise ValueError(f"Unknown Polars data type: {col_type_str}")

    return pl.Schema(polars_schema_dict)