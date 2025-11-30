# team-confident-hedgehog

PRC Data Challenge 2025

## Getting Started

Create and activate conda environment:

```bash
conda create -n prc2025 python=3.11
conda activate prc2025
```

Install dependencies using [Poetry](https://python-poetry.org/):

```bash
pip install poetry
poetry install
```

## Project Structure

```
team-confident-hedgehog
├── analysis            // output from analysis codes
├── notebooks           // development notebooks
├── src                 // project source code root
├── openAP_data_traj    // Scripts to leverage openAP for model development
└── tests               // test files
```

## Use of openAP
OpenAP is a open-source aircraft performance library developed by Prof. Junzi Sun and Prof. Jacco Hoekstra at the Delft University of Technology (https://openap.dev/). For this data challenge, OpenAP was used to source aircraft performance data (such as aircraft and engine coefficients). The relevant aircraft type coefficient values were used to add information to the prediction model.

Additionally, we had also planned to use OpenAP's trajectory generation capabilities to "fill" in the gaps for certain flights in the provided data. However, this planned feature was not completed in time for the challenge deadline and was abandoned.

All relevant files and scripts related to the use of OpenAP in our submission are included in the folder 'openAP_data_traj'. The script 'get_openAP_data.py' can be run to generate the 'aircraft_data.csv' and 'engine_data.csv' files.

## Authors

| ID | Forename | Surname                 | Affiliation                     |
| -- |  -------- |  ----------------------- |   ------------------------------- |
| 1  | Jirat    | Bhanpato                | Georgia Institute of Technology |
| 2  | Nitya    | Maruthuvakudi Venkatram | Georgia Institute of Technology |
| 3  | Ameya    | Behere                  | Georgia Institute of Technology |
