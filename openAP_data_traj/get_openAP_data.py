# Script to get performance data from openAP
from openap import prop
from pprint import pprint
import pandas as pd

# pd.set_option('display.max_rows', None)     # Show all rows
# pd.set_option('display.max_columns', None)  # Show all columns


def main():

    # Empty dataframes to store the aircraft data
    aircraft_df = pd.DataFrame()
    engine_df = pd.DataFrame()

    available_aircraft_names = prop.available_aircraft()

    print(f"Supports {len(available_aircraft_names)} aircraft types")
    print(available_aircraft_names)

    for ac_name in available_aircraft_names:
        aircraft = prop.aircraft(ac_name)
        aircraft_data = pd.json_normalize(aircraft, max_level=1)
        aircraft_df = pd.concat([aircraft_df, aircraft_data])

    aircraft_df.to_csv('aircraft_data.csv', index=False)
    # aircraft_df.to_parquet('aircraft_data.parquet', index=False)

    ac_engines_list = list(set(list(aircraft_df['engine.default'])))
    print(ac_engines_list)
    for engine_name in ac_engines_list:
        engine = prop.engine(engine_name)
        engine_data = pd.json_normalize(engine, max_level=1)
        engine_df = pd.concat([engine_df, engine_data])
    
    engine_df.to_csv('engine_data.csv', index=False)


if __name__ == '__main__':
    main()