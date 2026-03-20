"""
Step 8: Add population and climate classification.

Merges LandScan population density and Koppen climate zone code
into each station file by matching on Year.

Input:
  - folder1: step 7 output (cleaned station CSVs)
  - folder2: population/climate folder (one CSV per station, same filenames,
             with columns: Year, LandScan_Population, climate_code_mapped)

Output: CSVs with two additional columns appended.
"""

import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

logger = logging.getLogger(__name__)


def process_file(file, input_folder, population_folder, output_folder):
    """Merge population and climate data into a single station file."""
    input_path = os.path.join(input_folder, file)
    pop_path = os.path.join(population_folder, file)

    df = pd.read_csv(input_path, dtype={"Date": "object"}, encoding="utf-8")
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d %H:%M:%S")

    try:
        df_pop = pd.read_csv(pop_path, encoding="utf-8")
    except pd.errors.EmptyDataError:
        logger.warning("Skipping %s: population file is empty.", file)
        return

    required_cols = {"Year", "LandScan_Population", "climate_code_mapped"}
    if not required_cols.issubset(df_pop.columns):
        logger.warning("Skipping %s: missing required columns in population file.", file)
        return

    df_pop["Year"] = df_pop["Year"].astype(str)
    df["Year"] = df["Date"].dt.year.astype(str)

    df = df.merge(
        df_pop[["Year", "LandScan_Population", "climate_code_mapped"]],
        on="Year",
        how="left",
    )

    # Report years with missing data
    missing = df[df[["LandScan_Population", "climate_code_mapped"]].isnull().any(axis=1)]
    if not missing.empty:
        logger.warning(
            "%s: missing population/climate data for years: %s",
            file, sorted(missing["Year"].unique()),
        )

    df.drop(columns=["Year"], inplace=True)

    output_path = os.path.join(output_folder, file)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Processed: %s", file)


def add_population(input_folder, population_folder, output_folder, max_workers=20):
    """Add population and climate data to all station files."""
    os.makedirs(output_folder, exist_ok=True)

    files_in = {f for f in os.listdir(input_folder) if f.endswith(".csv")}
    files_pop = {f for f in os.listdir(population_folder) if f.endswith(".csv")}
    common_files = files_in & files_pop

    if not common_files:
        logger.warning("No matching files found between input and population folders.")
        return

    logger.info("Found %d matching station files.", len(common_files))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for file in common_files:
            executor.submit(
                process_file, file, input_folder, population_folder, output_folder
            )

    logger.info("Population merge complete.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 8: Add LandScan population and Koppen climate zone."
    )
    parser.add_argument(
        "--input-folder", required=True,
        help="Step 7 output folder (cleaned CSVs).",
    )
    parser.add_argument(
        "--population-folder", required=True,
        help="Folder with per-station population/climate CSVs (Year, LandScan_Population, climate_code_mapped).",
    )
    parser.add_argument(
        "--output-folder", required=True,
        help="Output folder.",
    )
    parser.add_argument(
        "--max-workers", type=int, default=20,
        help="Max parallel threads (default: 20).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    args = parse_args()
    add_population(
        args.input_folder, args.population_folder,
        args.output_folder, args.max_workers,
    )
