"""
Step 4: Convert UTC timestamps to local time (UTC+8 by default).

Processes both ERA5 and CAMS CSV folders in parallel, shifting the
'date' column by the specified UTC offset.
"""

import os
import argparse
import logging
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

logger = logging.getLogger(__name__)


def process_csv(input_path, output_path, utc_offset_hours, date_format):
    """Shift the 'date' column by utc_offset_hours and save."""
    try:
        df = pd.read_csv(input_path, encoding="utf-8-sig")

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["date"] = df["date"] + timedelta(hours=utc_offset_hours)
            df["date"] = df["date"].dt.strftime(date_format)
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
            logger.info("Converted: %s", os.path.basename(input_path))
        else:
            logger.warning("Skipping %s: no 'date' column.", os.path.basename(input_path))
    except Exception as e:
        logger.error("Failed: %s - %s", os.path.basename(input_path), e)


def process_folder(input_folder, output_folder, utc_offset_hours, date_format, max_workers):
    """Process all CSVs in a folder with timezone conversion."""
    os.makedirs(output_folder, exist_ok=True)

    tasks = []
    for f in os.listdir(input_folder):
        if f.endswith(".csv"):
            tasks.append((
                os.path.join(input_folder, f),
                os.path.join(output_folder, f),
            ))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for input_path, output_path in tasks:
            executor.submit(
                process_csv, input_path, output_path, utc_offset_hours, date_format
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 4: Convert UTC timestamps to local time."
    )
    parser.add_argument(
        "--folders", nargs="+", required=True,
        help="Pairs of input:output folders (e.g. era5_in:era5_out cams_in:cams_out).",
    )
    parser.add_argument(
        "--utc-offset", type=int, default=8,
        help="UTC offset in hours (default: 8 for China Standard Time).",
    )
    parser.add_argument(
        "--date-format", default="%d/%m/%Y %H:%M",
        help="Output date format (default: '%%d/%%m/%%Y %%H:%%M').",
    )
    parser.add_argument(
        "--max-workers", type=int, default=24,
        help="Max parallel threads (default: 24).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    for folder_pair in args.folders:
        input_dir, output_dir = folder_pair.split(":")
        logger.info("Processing folder: %s -> %s", input_dir, output_dir)
        process_folder(input_dir, output_dir, args.utc_offset, args.date_format, args.max_workers)

    logger.info("All timezone conversions complete.")
