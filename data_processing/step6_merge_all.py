"""
Step 6: Main data merge.

Joins four data sources into final processed CSV files:
  1. Water quality (main file)  - matched by (lon, lat, Date)
  2. ERA5 climate (secondary)   - matched by (lon, lat) from filename, then by date
  3. CAMS air quality (tertiary) - matched by (lon, lat) from filename, then by date
  4. Land use (additional)       - matched by (lon, lat, month) from Excel

Coordinate matching uses truncation to 3 decimal places.
"""

import os
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

logger = logging.getLogger(__name__)

# Columns to keep from each data source
COLUMNS_ERA5 = [
    "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation",
    "snowfall_hourly", "sub_surface_runoff_hourly", "surface_net_solar_radiation",
    "surface_pressure", "surface_runoff_hourly", "temperature_2m",
    "total_evaporation_hourly", "total_precipitation", "total_precipitation_hourly",
    "precip_1d", "precip_7d", "precip_14d", "no_rain_duration",
]

COLUMNS_CAMS = [
    "aerosol_optical_depth", "particulate_10um", "nitrogen_dioxide",
    "sulphur_dioxide", "carbon_monoxide", "nitrogen_monoxide", "methane",
]

COLUMNS_LANDUSE = [
    "water", "snow_and_ice", "trees", "grass", "flooded_vegetation",
    "crops", "shrub_and_scrub", "built", "bare",
]


def parse_coord_files(folder):
    """Build a mapping of (lon, lat) -> filepath from filename convention."""
    files_map = {}
    for filename in os.listdir(folder):
        if not filename.endswith(".csv"):
            continue
        try:
            parts = filename.rstrip(".csv").split("_")
            lon = int(float(parts[1]) * 1e3) / 1e3
            lat = int(float(parts[2]) * 1e3) / 1e3
            files_map[(lon, lat)] = os.path.join(folder, filename)
        except (IndexError, ValueError):
            logger.warning("Cannot parse filename: %s, skipping.", filename)
    return files_map


def process_main_file(
    main_file, input_main_folder, era5_map, cams_map, landuse_df, output_folder
):
    """Process a single water quality file and merge with ERA5, CAMS, land use."""
    logger.info("Processing: %s", main_file)
    main_path = os.path.join(input_main_folder, main_file)
    main_df = pd.read_csv(main_path, encoding="UTF-8-SIG")

    # Rename Chinese columns to English if present
    column_mapping = {
        "\u7eac\u5ea6": "latitude",
        "\u7ecf\u5ea6": "longitude",
        "\u76d1\u6d4b\u65f6\u95f4": "Date",
    }
    main_df.rename(columns=column_mapping, inplace=True)

    required = ["latitude", "longitude", "Date"]
    missing = [c for c in required if c not in main_df.columns]
    if missing:
        logger.warning("%s missing columns: %s, skipping.", main_file, missing)
        return

    # Truncate coordinates to 3 decimal places
    main_df["latitude"] = main_df["latitude"].apply(lambda x: int(x * 1e3) / 1e3)
    main_df["longitude"] = main_df["longitude"].apply(lambda x: int(x * 1e3) / 1e3)
    main_df["month"] = pd.to_datetime(main_df["Date"]).dt.to_period("M")

    lat = main_df["latitude"].iloc[0]
    lon = main_df["longitude"].iloc[0]

    # Match ERA5 file
    era5_file = era5_map.get((lon, lat))
    if not era5_file:
        logger.warning("No ERA5 file for (%s, %s), skipping.", lon, lat)
        return
    era5_df = pd.read_csv(era5_file, encoding="UTF-8")
    era5_df["date"] = pd.to_datetime(era5_df["date"], errors="coerce")

    # Match CAMS file
    cams_file = cams_map.get((lon, lat))
    if not cams_file:
        logger.warning("No CAMS file for (%s, %s), skipping.", lon, lat)
        return
    cams_df = pd.read_csv(cams_file, encoding="UTF-8")
    cams_df["date"] = pd.to_datetime(cams_df["date"], errors="coerce")

    results = []
    for _, row in main_df.iterrows():
        date = row["Date"]
        month = row["month"]

        # Match ERA5 row by date
        era5_row = era5_df[era5_df["date"] == date][COLUMNS_ERA5]
        era5_row = (
            era5_row.iloc[0].to_dict() if not era5_row.empty
            else {col: None for col in COLUMNS_ERA5}
        )

        # Match CAMS row by date
        cams_row = cams_df[cams_df["date"] == date][COLUMNS_CAMS]
        cams_row = (
            cams_row.iloc[0].to_dict() if not cams_row.empty
            else {col: None for col in COLUMNS_CAMS}
        )

        # Match land use by (lat, lon, month)
        lu_row = landuse_df[
            (landuse_df["latitude"] == row["latitude"])
            & (landuse_df["longitude"] == row["longitude"])
            & (landuse_df["month"] == month)
        ][COLUMNS_LANDUSE]
        lu_row = (
            lu_row.iloc[0].to_dict() if not lu_row.empty
            else {col: None for col in COLUMNS_LANDUSE}
        )

        result = row.to_dict()
        result.update(era5_row)
        result.update(cams_row)
        result.update(lu_row)
        results.append(result)

    if results:
        result_df = pd.DataFrame(results)
        if "Date" in result_df.columns:
            result_df["Date"] = pd.to_datetime(result_df["Date"]).dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        output_path = os.path.join(output_folder, f"processed_{main_file}")
        result_df.to_csv(output_path, index=False, encoding="UTF-8-SIG")
        logger.info("Saved: %s", output_path)


def main(
    wq_folder, era5_folder, cams_folder, landuse_file, output_folder, max_workers=20
):
    """Merge all data sources for every water quality station file."""
    os.makedirs(output_folder, exist_ok=True)

    # Read land use Excel
    landuse_df = pd.read_excel(landuse_file, engine="openpyxl")
    landuse_df["month"] = pd.to_datetime(
        landuse_df["month"], format="%Y-%m"
    ).dt.to_period("M")
    landuse_df["latitude"] = landuse_df["latitude"].apply(
        lambda x: int(x * 1e3) / 1e3
    )
    landuse_df["longitude"] = landuse_df["longitude"].apply(
        lambda x: int(x * 1e3) / 1e3
    )

    era5_map = parse_coord_files(era5_folder)
    cams_map = parse_coord_files(cams_folder)

    main_files = [f for f in os.listdir(wq_folder) if f.endswith(".csv")]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for mf in main_files:
            executor.submit(
                process_main_file,
                mf, wq_folder, era5_map, cams_map, landuse_df, output_folder,
            )

    logger.info("All merge tasks complete.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 6: Merge water quality, ERA5, CAMS, and land use data."
    )
    parser.add_argument("--wq-folder", required=True, help="Water quality CSV folder.")
    parser.add_argument("--era5-folder", required=True, help="ERA5 (UTC+8) CSV folder.")
    parser.add_argument("--cams-folder", required=True, help="CAMS (UTC+8) CSV folder.")
    parser.add_argument("--landuse-file", required=True, help="Land use Excel file (.xlsx).")
    parser.add_argument("--output-folder", required=True, help="Output folder for processed CSVs.")
    parser.add_argument("--max-workers", type=int, default=20, help="Max parallel processes (default: 20).")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    main(
        args.wq_folder, args.era5_folder, args.cams_folder,
        args.landuse_file, args.output_folder, args.max_workers,
    )
