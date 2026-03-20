"""
Download ERA5-Land hourly climate reanalysis data from Google Earth Engine.

Extracts temperature, precipitation, radiation, and vegetation variables for
monitoring station locations.
"""

import sys
import os
import argparse
import logging
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import initialize_gee, setup_logging, create_square_buffer

logger = logging.getLogger(__name__)

# ERA5-Land variables (bands)
VARIABLES = [
    "temperature_2m",
    "total_precipitation",
    "surface_pressure",
    "surface_runoff_hourly",
    "sub_surface_runoff_hourly",
    "snowfall_hourly",
    "total_precipitation_hourly",
    "total_evaporation_hourly",
    "surface_net_solar_radiation",
    "leaf_area_index_high_vegetation",
    "leaf_area_index_low_vegetation",
]


def extract_values(image, region):
    """Extract mean values for all variables from a single image."""
    date = ee.Date(image.get("system:time_start")).format("YYYY-MM-dd HH:mm:ss")
    mean_values = image.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=region, scale=5000
    )
    data = {"date": date}
    for var in VARIABLES:
        data[var] = mean_values.get(var)
    return ee.Feature(None, data)


def feature_collection_to_dataframe(fc):
    """Convert a GEE FeatureCollection to a Pandas DataFrame."""
    features = fc.getInfo()["features"]
    rows = [f["properties"] for f in features]
    return pd.DataFrame(rows)


def get_station_time_range(df):
    """Compute time range for a station with a 20-day lead buffer."""
    min_time = datetime.strptime(
        df["Nearest_Slot_UTC_str"].min(), "%Y-%m-%d %H:%M:%S"
    ) - timedelta(days=20)
    max_time = datetime.strptime(
        df["Nearest_Slot_UTC_str"].max(), "%Y-%m-%d %H:%M:%S"
    ) + timedelta(days=1)
    return min_time, max_time


def process_station(station_name, df, output_dir):
    """Process a single station: download ERA5 data and save to CSV."""
    min_time, max_time = get_station_time_range(df)

    output_file = os.path.join(output_dir, f"{station_name}.csv")
    if os.path.exists(output_file):
        logger.info("Data for station %s already exists. Skipping...", station_name)
        return

    data_frames = []

    for _, row in df.iterrows():
        longitude, latitude = row["Longitude"], row["Latitude"]
        # 5km x 5km square buffer
        region_of_interest = create_square_buffer(longitude, latitude)

        logger.info(
            "Processing station %s at (%s, %s) from %s to %s...",
            station_name, longitude, latitude, min_time, max_time,
        )
        try:
            collection = (
                ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
                .filterDate(min_time.isoformat(), max_time.isoformat())
                .filterBounds(region_of_interest)
                .select(VARIABLES)
                .limit(5000)  # Avoid exceeding 5000 element limit
            )

            reduced_data = collection.map(
                lambda img: extract_values(img, region_of_interest)
            )
            df_data = feature_collection_to_dataframe(reduced_data)

            if not df_data.empty:
                df_data["temperature_2m"] = df_data["temperature_2m"].apply(
                    lambda x: x - 273.15 if x else None
                )
                df_data["longitude"] = longitude
                df_data["latitude"] = latitude
                df_data["station"] = station_name
                data_frames.append(df_data)
        except Exception as e:
            logger.error(
                "Error processing station %s at (%s, %s): %s",
                station_name, longitude, latitude, e,
            )
            continue

    if data_frames:
        combined_df = pd.concat(data_frames, ignore_index=True)
        combined_df.sort_values(by="date", inplace=True)
        combined_df.to_csv(output_file, index=False, encoding="utf-8-sig")
        logger.info("Data for station %s saved to %s.", station_name, output_file)
    else:
        logger.warning("No data collected for station %s.", station_name)


def process_stations_from_csv(input_file, output_dir, max_workers=50):
    """Main processing function: read CSV, process all stations with threads."""
    df = pd.read_csv(input_file)

    # Rename Chinese column names to English if present
    column_map = {
        "\u7ad9\u70b9": "station",
    }
    df.rename(columns=column_map, inplace=True)

    os.makedirs(output_dir, exist_ok=True)

    grouped = df.groupby("station")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_station, station_name, group, output_dir)
            for station_name, group in grouped
        ]
        for future in futures:
            try:
                future.result()
            except Exception as e:
                logger.error("Error during processing: %s", e)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download ERA5-Land climate reanalysis data from Google Earth Engine."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to input CSV file with station coordinates.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save output CSV files.",
    )
    parser.add_argument(
        "--max-workers",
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
    process_stations_from_csv(args.input_file, args.output_dir, args.max_workers)
    logger.info("All station data saved in directory: %s", args.output_dir)
