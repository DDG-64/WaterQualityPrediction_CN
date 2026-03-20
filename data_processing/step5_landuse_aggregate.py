"""
Step 5: Aggregate Dynamic World land use data.

Reads a raw Dynamic World CSV (point-based, 5km resolution), groups by
(latitude, longitude), filters by the most common label, computes monthly
averages for all 9 land cover categories, and merges water + snow_and_ice.

Output: an Excel file with monthly land use proportions per location.
"""

import argparse
import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def aggregate_landuse(input_file, output_file):
    """Aggregate Dynamic World data into monthly proportions per location."""
    df = pd.read_csv(input_file, encoding="UTF-8-SIG", low_memory=False)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date", "latitude", "longitude", "water", "snow_and_ice"])

    grouped = df.groupby(["latitude", "longitude"])

    numeric_cols = [
        "water", "snow_and_ice", "trees", "grass", "flooded_vegetation",
        "crops", "shrub_and_scrub", "built", "bare",
    ]

    result_list = []

    for (lat, lon), group in grouped:
        # Find the most common label (ignoring NaN)
        label_mode = group["label"].dropna().mode()
        most_common_label = label_mode.iloc[0] if not label_mode.empty else None

        if most_common_label is None:
            continue

        # Keep rows with the most common label (or NaN label)
        group = group[
            (group["label"] == most_common_label) | (group["label"].isna())
        ]

        group = group.assign(month=group["Date"].dt.to_period("M"))

        group_numeric = group[numeric_cols + ["month"]].copy()
        monthly_avg = group_numeric.groupby("month").mean()

        # Merge water + snow_and_ice into water column
        monthly_avg["water"] = monthly_avg["water"] + monthly_avg["snow_and_ice"]

        monthly_avg["latitude"] = lat
        monthly_avg["longitude"] = lon

        result_list.append(monthly_avg)

    if result_list:
        final_result = pd.concat(result_list)
        final_result.reset_index().to_excel(output_file, index=False)
        logger.info(
            "Aggregation complete. %d location-months saved to %s",
            len(final_result), output_file,
        )
    else:
        logger.warning("No valid data to aggregate.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 5: Aggregate Dynamic World land use data into monthly averages."
    )
    parser.add_argument(
        "--input-file", required=True,
        help="Raw Dynamic World CSV file (e.g. Dynamic_world_5km.csv).",
    )
    parser.add_argument(
        "--output-file", required=True,
        help="Output Excel file (e.g. Processed_Output_5km.xlsx).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    aggregate_landuse(args.input_file, args.output_file)
