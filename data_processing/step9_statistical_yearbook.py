"""
Step 9: Add China Statistical Yearbook indicators.

Merges regional economic and environmental indicators from the China
Statistical Yearbook into each station file by matching province name
and year. The yearbook year is shifted +1 to align with observation year
(yearbook 2022 data corresponds to 2023 observations).

Added columns (8): GDP, GDP_per_capita, Primary_Value, Secondary_Value,
                    Tertiary_Value, Urban_Population, Total_Water_Use, Water_per_Capita
"""

import os
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

logger = logging.getLogger(__name__)

# Columns to extract from the yearbook Excel
YEARBOOK_COLUMNS = [
    "\u5730\u533a\u751f\u4ea7\u603b\u503c(\u4ebf\u5143)",
    "\u4eba\u5747\u5730\u533a\u751f\u4ea7\u603b\u503c(\u5143/\u4eba)",
    "\u7b2c\u4e00\u4ea7\u4e1a\u589e\u52a0\u503c(\u4ebf\u5143)",
    "\u7b2c\u4e8c\u4ea7\u4e1a\u589e\u52a0\u503c(\u4ebf\u5143)",
    "\u7b2c\u4e09\u4ea7\u4e1a\u589e\u52a0\u503c(\u4ebf\u5143)",
    "\u57ce\u9547\u4eba\u53e3(\u4e07\u4eba)",
    "\u7528\u6c34\u603b\u91cf(\u4ebf\u7acb\u65b9\u7c73)",
    "\u4eba\u5747\u7528\u6c34\u91cf(\u7acb\u65b9\u7c73/\u4eba)",
]

# Rename Chinese yearbook columns to English
RENAME_MAP = {
    "\u5730\u533a\u751f\u4ea7\u603b\u503c(\u4ebf\u5143)": "GDP",
    "\u4eba\u5747\u5730\u533a\u751f\u4ea7\u603b\u503c(\u5143/\u4eba)": "GDP_per_capita",
    "\u7b2c\u4e00\u4ea7\u4e1a\u589e\u52a0\u503c(\u4ebf\u5143)": "Primary_Value",
    "\u7b2c\u4e8c\u4ea7\u4e1a\u589e\u52a0\u503c(\u4ebf\u5143)": "Secondary_Value",
    "\u7b2c\u4e09\u4ea7\u4e1a\u589e\u52a0\u503c(\u4ebf\u5143)": "Tertiary_Value",
    "\u57ce\u9547\u4eba\u53e3(\u4e07\u4eba)": "Urban_Population",
    "\u7528\u6c34\u603b\u91cf(\u4ebf\u7acb\u65b9\u7c73)": "Total_Water_Use",
    "\u4eba\u5747\u7528\u6c34\u91cf(\u7acb\u65b9\u7c73/\u4eba)": "Water_per_Capita",
}

# Column names used for join keys
PROVINCE_COL = "\u7701\u4efd"       # province column in station CSVs
REGION_COL = "\u5730\u533a"         # region column in yearbook
YEAR_COL = "\u5e74\u4efd"           # year column


def process_csv_file(csv_file, df_yearbook, output_folder):
    """Merge yearbook indicators into a single station file."""
    filename = os.path.basename(csv_file)
    try:
        df_csv = pd.read_csv(csv_file, encoding="utf-8")
        df_csv["Date"] = pd.to_datetime(
            df_csv["Date"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
        )
        df_csv[YEAR_COL] = df_csv["Date"].dt.year.astype(str)

        # Merge on province name and year
        df_merged = pd.merge(
            df_csv, df_yearbook,
            left_on=[PROVINCE_COL, YEAR_COL],
            right_on=[REGION_COL, YEAR_COL],
            how="left",
        )
        df_merged = df_merged.drop(columns=[REGION_COL])
        df_merged = df_merged.rename(columns=RENAME_MAP)

        # Check for unmatched rows
        unmatched = df_merged[df_merged["GDP"].isna()]
        if not unmatched.empty:
            provinces = unmatched[PROVINCE_COL].unique()
            logger.warning("Unmatched provinces in %s: %s", filename, provinces)

        out_path = os.path.join(output_folder, filename)
        df_merged.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("Processed: %s", filename)
    except Exception as e:
        logger.error("Error processing %s: %s", filename, e)


def add_statistical_yearbook(
    input_folder, yearbook_file, output_folder, max_workers=10
):
    """Add China Statistical Yearbook data to all station files."""
    os.makedirs(output_folder, exist_ok=True)

    # Read yearbook and keep only merge keys + indicator columns
    df_yearbook = pd.read_excel(yearbook_file)
    merge_cols = [REGION_COL, YEAR_COL] + YEARBOOK_COLUMNS
    df_yearbook = df_yearbook[merge_cols]

    # Shift yearbook year +1 to align with observation year
    df_yearbook[YEAR_COL] = (df_yearbook[YEAR_COL].astype(int) + 1).astype(str)
    df_yearbook[REGION_COL] = df_yearbook[REGION_COL].astype(str)

    csv_files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.endswith(".csv")
    ]

    logger.info("Processing %d files with yearbook data...", len(csv_files))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_csv_file, f, df_yearbook, output_folder)
            for f in csv_files
        ]
        for future in futures:
            future.result()

    logger.info("Statistical yearbook merge complete.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 9: Add China Statistical Yearbook indicators (GDP, population, water use)."
    )
    parser.add_argument(
        "--input-folder", required=True,
        help="Step 8 output folder.",
    )
    parser.add_argument(
        "--yearbook-file", required=True,
        help="Yearbook Excel file (data_interpolated.xlsx).",
    )
    parser.add_argument(
        "--output-folder", required=True,
        help="Output folder for final dataset.",
    )
    parser.add_argument(
        "--max-workers", type=int, default=10,
        help="Max parallel processes (default: 10).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    args = parse_args()
    add_statistical_yearbook(
        args.input_folder, args.yearbook_file,
        args.output_folder, args.max_workers,
    )
