# This script is experimental and was NOT used as part of the final submission
# Script to generate the missing segments of flight trajectory using openAP

import os
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from openap.gen import FlightGenerator
from openap.phase import FlightPhase
import numpy as np
from geopy.distance import geodesic as GD

# set up the plot styles
matplotlib.rc("font", size=10)
matplotlib.rc("font", family="sans-serif")
matplotlib.rc("grid", color="darkgray", linestyle=":")


def plot_traj(flights: pd.DataFrame | list[pd.DataFrame], lw=2):
    if isinstance(flights, pd.DataFrame):
        flights = [flights]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 8))

    for f in flights:
        ax1.plot(f.timestamp, f.altitude, lw=lw)
        ax2.plot(f.timestamp, f.groundspeed, lw=lw)
        ax3.plot(f.timestamp, f.vertical_rate, lw=lw)
        ax4.plot(f.timestamp, f.cgtd, lw=lw)

        ax1.set_ylabel("altitude (ft)")
        ax2.set_ylabel("groundspeed (kt)")
        ax3.set_ylabel("vertical rate (ft/min)")
        ax4.set_ylabel("distance flown (km)")

        ax1.set_ylim(-1000, 42_000)
        ax2.set_ylim(0, 600)
        ax3.set_ylim(-4000, 4000)

    for ax in (ax1, ax2, ax3, ax4):
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.yaxis.set_label_coords(-0.1, 1.05)
        ax.yaxis.label.set_rotation(0)
        ax.yaxis.label.set_ha("left")
        ax.grid()

    plt.tight_layout()
    plt.show()


def main():
    input_flights_loc = r'C:\Users\abehere6\Development\PRC_data_challenge\data\flights_final_weather'
    output_flights_loc = r'C:\Users\abehere6\Development\PRC_data_challenge\data\flights_final_weather_complete'

    flight_files = os.listdir(input_flights_loc)
    # print(flight_files)
    print(len(flight_files))

    for idx_i, flight_file in enumerate(flight_files):
        print(idx_i, flight_file)
        flight_data = pd.read_parquet(r'.\data\flights_final_weather\\' + flight_file)
        print(flight_data)
        ac_type = flight_data.loc[0, 'typecode']
        # print(ac_type)
        
        # Add in the cumulative ground track distance column
        geopoints = list(zip(flight_data['latitude'].tolist(), flight_data['longitude'].tolist()))
        cum_dist = [0]
        tot_dist = 0
        for idx_j in range(1, len(geopoints)):
            seg_dist = GD(geopoints[idx_j-1], geopoints[idx_j]).kilometers
            tot_dist += seg_dist
            cum_dist.append(tot_dist)
        # cgtd = np.cumsum(gtd)
        flight_data['cgtd'] = cum_dist

        # Identify the gaps in the data
        tot_rows = len(flight_data)
        # print(tot_rows)
        miss_altitude = flight_data['altitude'].isna().sum()
        miss_groundspeed = flight_data['groundspeed'].isna().sum()
        miss_track = flight_data['track'].isna().sum()
        miss_vertical_rate = flight_data['vertical_rate'].isna().sum()
        miss_mach = flight_data['mach'].isna().sum()
        miss_TAS = flight_data['TAS'].isna().sum()
        miss_CAS = flight_data['CAS'].isna().sum()
        miss_source = flight_data['source'].isna().sum()
        # miss_longitude_360 = flight_data['longitude_360'].isna().sum()
        print(f'Percentage of missing altitude data is {miss_altitude*100/tot_rows}')
        print(f'Percentage of missing groundspeed data is {miss_groundspeed*100/tot_rows}')
        print(f'Percentage of missing track data is {miss_track*100/tot_rows}')
        print(f'Percentage of missing vertical rate data is {miss_vertical_rate*100/tot_rows}')
        print(f'Percentage of missing mach data is {miss_mach*100/tot_rows}')
        print(f'Percentage of missing TAS data is {miss_TAS*100/tot_rows}')
        print(f'Percentage of missing CAS data is {miss_CAS*100/tot_rows}')

        # plot_traj(flight_data)

        # Find the first row index where ANY of the given columns has NaN
        mask_list = flight_data[['altitude', 'groundspeed', 'vertical_rate', 'cgtd']].isna().any(axis=1)
        if mask_list.any():
            first_nan_idx = mask_list.idxmin()
            # print(mask_list, first_nan_idx)

            # Fill in the first gap
            first_nan_row = flight_data.iloc[first_nan_idx]
            time_from_start = (first_nan_row.timestamp - flight_data.timestamp.iloc[0]).total_seconds()
            print(time_from_start)
            phase_of_flight = FlightPhase.phaselabel(time_from_start, first_nan_row.altitude, first_nan_row.groundspeed, first_nan_row.vertical_rate)

            # fgen = FlightGenerator(ac="a320")
            fgen = FlightGenerator(ac=ac_type)

            # Generate climb trajectory
            if phase_of_flight == 'CL':
                end_of_gap_idx = first_nan_row + 1
                flight_climb_seg = fgen.climb(dt=1, alt_cr = flight_data[end_of_gap_idx, 'altitude'], random = False)
                
            elif phase_of_flight == 'CR':
                pass


        if idx_i >= 0:
            break


if __name__ == '__main__':
    main()