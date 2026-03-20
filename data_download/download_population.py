"""
Download LandScan population density data from Google Earth Engine.

Retrieves population estimates for monitoring station locations, with
interpolation for years lacking direct observations.
"""

import sys
import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import initialize_gee, setup_logging, create_square_buffer

logger = logging.getLogger(__name__)


def get_landscan_population(lon, lat, year):
    """
    Retrieve LandScan population data for a point.

    Searches the most recent 5 years for available data.
    If the target year is not directly available, uses linear interpolation.
    """
    # 5km x 5km square buffer
    region = create_square_buffer(lon, lat)

    dataset = ee.ImageCollection(
        "projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL"
    )

    year_values = []
    valid_years = []

    for y in range(year, year - 5, -1):
        filtered = dataset.filterDate(f"{y}-01-01", f"{y}-12-31").mosaic()
        if filtered.bandNames().size().getInfo() > 0:
            population = filtered.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=region,
                scale=1000,
                bestEffort=True,
            )
            result = population.getInfo()
            population_value = result.get("b1", None)

            if population_value is not None:
                year_values.append(population_value)
                valid_years.append(y)
                logger.info(
                    "Processed LandScan population data for (%s, %s) in %d: %s",
                    lon, lat, y, population_value,
                )

    if len(year_values) == 0:
        logger.warning(
            "No available data for (%s, %s) in %d or previous years, setting to 0",
            lon, lat, year,
        )
        return 0

    if year not in valid_years:
        if len(valid_years) > 1:
            interp_func = interp1d(
                valid_years, year_values, kind="linear", fill_value="extrapolate"
            )
            interpolated_value = float(interp_func(year))
            logger.info(
                "Interpolated LandScan population for (%s, %s) in %d: %s",
                lon, lat, year, interpolated_value,
            )
            return interpolated_value
        else:
            logger.info(
                "Not enough data for interpolation for (%s, %s) in %d, "
                "using closest available value.",
                lon, lat, year,
            )
            return year_values[0]

    return year_values[0]


def process_csv(file_path, output_folder, max_workers=20):
    """Process a single CSV file: add population column and save."""
    df = pd.read_csv(file_path)

    if not {"longitude", "latitude", "Date"}.issubset(df.columns):
        logger.warning("Skipping %s, missing required columns.", file_path)
        return None

    df["Year"] = pd.to_datetime(df["Date"]).dt.year
    df = df.drop_duplicates(subset=["longitude", "latitude", "Year"])

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            executor.map(
                lambda row: get_landscan_population(
                    row["longitude"], row["latitude"], row["Year"]
                ),
                [row for _, row in df.iterrows()],
            )
        )
        df["LandScan_Population"] = results

    df = df[["longitude", "latitude", "Year", "LandScan_Population"]]

    output_file = os.path.join(output_folder, os.path.basename(file_path))
    df.to_csv(output_file, index=False)
    logger.info("Processed data saved to %s", output_file)
    return df


def main(input_folder, output_folder, max_workers=20):
    """Process all CSV files in the input folder."""
    os.makedirs(output_folder, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for file in os.listdir(input_folder):
            if file.endswith(".csv"):
                file_path = os.path.join(input_folder, file)
                futures.append(
                    executor.submit(process_csv, file_path, output_folder, max_workers)
                )
        for future in futures:
            future.result()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download LandScan population data from Google Earth Engine."
    )
    parser.add_argument(
        "--input-folder",
        required=True,
        help="Folder containing input CSV files.",
    )
    parser.add_argument(
        "--output-folder",
        required=True,
        help="Folder to save output CSV files.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=20,
        help="Maximum number of concurrent threads (default: 20).",
    )
    parser.add_argument(
        "--gee-project-id",
        default=None,
        help="GEE project ID (default: GEE_PROJECT_ID env var).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging()
    initialize_gee(args.gee_project_id)
    main(args.input_folder, args.output_folder, args.max_workers)
