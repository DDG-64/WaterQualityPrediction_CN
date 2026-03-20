"""
Download Dynamic World land use/land cover data from Google Earth Engine.

Extracts land cover class probabilities for monitoring station locations
at monthly intervals.
"""

import sys
import os
import argparse
import logging
import time
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import initialize_gee, setup_logging, create_square_buffer

logger = logging.getLogger(__name__)

# Thread lock for CSV write safety
_csv_lock = threading.Lock()


def fetch_gee_data(latitude, longitude, start_date, end_date):
    """
    Fetch Dynamic World data from GEE for a given location and date range.

    Uses a 5km x 5km square buffer around the point.
    """
    region = create_square_buffer(longitude, latitude)
    col_filter = ee.Filter.And(
        ee.Filter.bounds(region),
        ee.Filter.date(start_date, end_date),
    )

    dw_col = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filter(col_filter)

    def extract_probabilities(image):
        prob_dict = image.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=region, scale=10
        ).getInfo()
        date = (
            ee.Date(image.get("system:time_start")).format("YYYY-MM-dd").getInfo()
        )
        prob_dict["Date"] = date
        label = (
            image.select("label")
            .reduceRegion(reducer=ee.Reducer.first(), geometry=region, scale=10)
            .getInfo()
        )
        prob_dict["label"] = label.get("label", None)
        return prob_dict

    probabilities_list = []
    size = dw_col.size().getInfo()
    image_list = dw_col.toList(size)
    for i in range(size):
        image = ee.Image(image_list.get(i))
        probabilities = extract_probabilities(image)
        probabilities_list.append(probabilities)

    return probabilities_list


def process_row(row, output_file, output_columns):
    """Process a single row: fetch data and append to CSV with thread safety."""
    latitude = row["Latitude"]
    longitude = row["Longitude"]
    station = row["station"]

    nearest_date = datetime.strptime(
        row["Nearest_Slot_UTC_str"], "%Y-%m-%d %H:%M:%S"
    )
    year, month = nearest_date.year, nearest_date.month

    start_date = f"{year}-{month:02d}-01"
    if month == 12:
        end_date = f"{year + 1}-01-01"
    else:
        end_date = f"{year}-{month + 1:02d}-01"

    retries = 3
    delay = 5
    while retries > 0:
        try:
            gee_data = fetch_gee_data(latitude, longitude, start_date, end_date)
            if gee_data:
                with _csv_lock:
                    for data in gee_data:
                        data["Latitude"] = latitude
                        data["Longitude"] = longitude
                        data["station"] = station
                        data_df = pd.DataFrame([data], columns=output_columns)
                        data_df.to_csv(
                            output_file,
                            mode="a",
                            index=False,
                            header=not os.path.exists(output_file),
                            encoding="utf-8-sig",
                        )
                logger.info(
                    "Processed %s, %s for %s successfully.",
                    latitude, longitude, station,
                )
            break
        except Exception as e:
            retries -= 1
            logger.error(
                "Error processing %s, %s for %s: %s",
                latitude, longitude, station, e,
            )
            if retries > 0:
                logger.info("Retrying... (%d attempts remaining)", retries)
                time.sleep(delay)
            else:
                logger.error(
                    "Failed to process %s, %s for %s after multiple retries.",
                    latitude, longitude, station,
                )


def main(input_file, output_file, max_threads=50):
    """Main processing function: read CSV, process all rows with threads."""
    df = pd.read_csv(input_file)

    # Rename Chinese column names to English if present
    column_map = {
        "\u7ad9\u70b9": "station",
    }
    df.rename(columns=column_map, inplace=True)

    df = df[["Latitude", "Longitude", "Nearest_Slot_UTC_str", "station"]]

    output_columns = [
        "Date", "water", "trees", "grass", "flooded_vegetation", "crops",
        "shrub_and_scrub", "built", "bare", "snow_and_ice", "label",
        "Latitude", "Longitude", "station",
    ]

    if not os.path.exists(output_file):
        pd.DataFrame(columns=output_columns).to_csv(
            output_file, index=False, encoding="utf-8-sig"
        )

    tasks = []
    with ThreadPoolExecutor(max_threads) as executor:
        for _, row in df.iterrows():
            task = executor.submit(process_row, row, output_file, output_columns)
            tasks.append(task)

        for future in as_completed(tasks):
            future.result()

    logger.info("All tasks completed.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download Dynamic World land use data from Google Earth Engine."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to input CSV file with station coordinates.",
    )
    parser.add_argument(
        "--output-file",
        required=True,
        help="Path to output CSV file.",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=50,
        help="Maximum number of concurrent threads (default: 50).",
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
    main(args.input_file, args.output_file, args.max_threads)
