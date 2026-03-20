"""
Step 3: Align CAMS timestamps to 4-hour intervals.

Rounds each CAMS record's timestamp to the nearest 4-hour slot
(0:00, 4:00, 8:00, 12:00, 16:00, 20:00). When multiple records
fall in the same slot, keeps the one closest to the target time.
"""

import os
import argparse
import logging
from datetime import timedelta

import pandas as pd

logger = logging.getLogger(__name__)


def round_to_nearest_4_hours(dt):
    """Round a datetime to the nearest 4-hour interval."""
    nearest_hour = (dt.hour // 4 + (1 if dt.hour % 4 >= 2 else 0)) * 4
    if nearest_hour == 24:
        dt = dt.replace(hour=0, minute=0, second=0) + timedelta(days=1)
    else:
        dt = dt.replace(hour=nearest_hour, minute=0, second=0)
    return dt


def process_csv_files(input_folder, output_folder):
    """Align all CAMS CSV files to 4-hour intervals."""
    os.makedirs(output_folder, exist_ok=True)

    for file_name in os.listdir(input_folder):
        if not file_name.endswith(".csv"):
            continue

        file_path = os.path.join(input_folder, file_name)
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        df.dropna(how="all", inplace=True)

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df.dropna(subset=["date"], inplace=True)

            df["rounded_date"] = df["date"].apply(round_to_nearest_4_hours)
            df["time_diff"] = abs(
                (df["date"] - df["rounded_date"]).dt.total_seconds()
            )
            df = df.loc[df.groupby("rounded_date")["time_diff"].idxmin()]
            df["date"] = df["rounded_date"]
            df.drop(columns=["rounded_date", "time_diff"], inplace=True)

        output_path = os.path.join(output_folder, file_name)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info("Aligned: %s", file_name)

    logger.info("All CAMS files aligned to 4-hour intervals.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 3: Align CAMS timestamps to 4-hour intervals."
    )
    parser.add_argument("--input-folder", required=True, help="Folder with encoding-fixed CAMS CSVs.")
    parser.add_argument("--output-folder", required=True, help="Output folder for aligned CSVs.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    process_csv_files(args.input_folder, args.output_folder)
