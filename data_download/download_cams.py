"""
Download CAMS (Copernicus Atmosphere Monitoring Service) data from Google Earth Engine.

Extracts aerosol, pollutant, and atmospheric composition variables for monitoring
station locations over specified date ranges.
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

# CAMS dataset bands
DATASETS = {
    "aerosol_optical_depth": "total_aerosol_optical_depth_at_550nm_surface",
    "particulate_10um": "particulate_matter_d_less_than_10_um_surface",
    "nitrogen_dioxide": "total_column_nitrogen_dioxide_surface",
    "sulphur_dioxide": "total_column_sulphur_dioxide_surface",
    "carbon_monoxide": "total_column_carbon_monoxide_surface",
    "nitrogen_monoxide": "total_column_nitrogen_monoxide_surface",
    "methane": "total_column_methane_surface",
}


def split_date_range_daily(start_date, end_date):
    """Split a date range into daily intervals."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    date_ranges = []
    while start < end:
        next_day = start + timedelta(days=1)
        date_ranges.append((start.strftime("%Y-%m-%d"), next_day.strftime("%Y-%m-%d")))
        start = next_day
    return date_ranges


def extract_values(variable, dataset_name, region, start_date, end_date):
    """Extract mean values for a variable from the CAMS NRT collection."""
    collection = (
        ee.ImageCollection("ECMWF/CAMS/NRT")
        .select(dataset_name)
        .filterDate(start_date, end_date)
        .filterBounds(region)
        .filter(ee.Filter.eq("model_initialization_hour", 0))
    )

    def reduce_to_point(image):
        date = ee.Date(image.get("system:time_start")).format("YYYY-MM-dd HH:mm:ss")
        mean_value = image.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=region, scale=1000
        ).get(dataset_name)
        return ee.Feature(None, {"date": date, variable: mean_value})

    return collection.map(reduce_to_point)


def process_single_point(index, row, date_ranges, output_dir):
    """Process a single monitoring point across all date ranges."""
    longitude = row["longitude"]
    latitude = row["latitude"]
    section = row["section"]
    basin = row["basin"]
    province = row["province"]

    point_output_file = os.path.join(
        output_dir, f"{index + 1}_{longitude:.6f}_{latitude:.6f}.csv"
    )

    if os.path.exists(point_output_file):
        logger.info("Point %d already processed. Skipping.", index + 1)
        return

    # 5km x 5km square buffer
    region_of_interest = create_square_buffer(longitude, latitude)

    output_columns = (
        ["date"] + list(DATASETS.keys()) + ["longitude", "latitude", "section", "basin", "province"]
    )

    with open(point_output_file, "w", encoding="utf-8-sig") as f:
        pd.DataFrame(columns=output_columns).to_csv(f, index=False)

    for start, end in date_ranges:
        logger.info(
            "Processing data for point (%s, %s) from %s to %s...",
            longitude, latitude, start, end,
        )
        data_frames = []
        for variable, dataset in DATASETS.items():
            try:
                reduced_data = extract_values(
                    variable, dataset, region_of_interest, start, end
                )
                fc = reduced_data.getInfo()["features"]
                records = [feature["properties"] for feature in fc]
                if records:
                    df_variable = pd.DataFrame(records)
                else:
                    df_variable = pd.DataFrame({"date": [], variable: []})
                if df_variable.empty:
                    df_variable = pd.DataFrame(
                        {"date": [start], variable: [float("nan")]}
                    )
                if "date" not in df_variable.columns:
                    df_variable["date"] = start
                data_frames.append(df_variable)
            except Exception as e:
                logger.error(
                    "Error processing %s for point (%s, %s) from %s to %s: %s",
                    variable, longitude, latitude, start, end, e,
                )
                continue

        if data_frames:
            combined_df = pd.concat(data_frames, axis=1)
            combined_df = combined_df.loc[:, ~combined_df.columns.duplicated()]
            combined_df["date"] = pd.to_datetime(combined_df["date"])
            daily_mean_df = combined_df.groupby("date", as_index=False).mean()
            daily_mean_df["longitude"] = longitude
            daily_mean_df["latitude"] = latitude
            daily_mean_df["section"] = section
            daily_mean_df["basin"] = basin
            daily_mean_df["province"] = province
            daily_mean_df.to_csv(
                point_output_file,
                mode="a",
                index=False,
                header=False,
                encoding="utf-8-sig",
            )
            logger.info(
                "Processed data for point (%s, %s) from %s to %s successfully.",
                longitude, latitude, start, end,
            )
        else:
            logger.warning(
                "No data processed for point (%s, %s) from %s to %s.",
                longitude, latitude, start, end,
            )


def process_points_from_excel(input_file, output_dir, start_date, end_date):
    """Main processing function: read Excel, process all points with threads."""
    df = pd.read_excel(input_file)

    # Rename Chinese column names to English if present
    column_map = {
        "\u7ecf\u5ea6": "longitude",
        "\u7eac\u5ea6": "latitude",
        "\u65ad\u9762": "section",
        "\u6d41\u57df": "basin",
        "\u7701\u4efd": "province",
    }
    df.rename(columns=column_map, inplace=True)

    date_ranges = split_date_range_daily(start_date, end_date)
    os.makedirs(output_dir, exist_ok=True)

    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(process_single_point, index, row, date_ranges, output_dir)
            for index, row in df.iterrows()
        ]
        for future in futures:
            future.result()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download CAMS atmospheric data from Google Earth Engine."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to input Excel file with station coordinates.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save output CSV files.",
    )
    parser.add_argument(
        "--start-date",
        required=True,
        help="Start date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end-date",
        required=True,
        help="End date in YYYY-MM-DD format.",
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
    process_points_from_excel(
        args.input_file, args.output_dir, args.start_date, args.end_date
    )
    logger.info("All data saved in directory: %s", args.output_dir)
