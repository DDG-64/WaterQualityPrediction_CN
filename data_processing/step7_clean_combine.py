"""
Step 7: Clean and combine processed station files.

Drops rows with any NaN values from each processed CSV, saves cleaned
individual files, then concatenates all into a single summary.csv with
per-column statistics (count, max, min, mean, std, coefficient of variation).
"""

import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def process_single_file(input_path, output_folder):
    """Clean a single CSV by dropping NaN rows."""
    file_name = os.path.basename(input_path)
    try:
        df = pd.read_csv(input_path, encoding="utf-8-sig")
        cleaned_df = df.dropna()

        if cleaned_df.empty:
            logger.warning("File '%s' has no valid data after cleaning, skipping.", file_name)
            return None

        output_path = os.path.join(output_folder, file_name)
        cleaned_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info("Cleaned: %s (%d -> %d rows)", file_name, len(df), len(cleaned_df))
        return cleaned_df

    except Exception as e:
        logger.error("Cannot process '%s': %s", file_name, e)
        return None


def clean_and_combine(input_folder, output_folder, summary_file="summary.csv"):
    """Clean all CSVs and combine into a summary file with statistics."""
    os.makedirs(output_folder, exist_ok=True)

    csv_files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.endswith(".csv")
    ]

    combined_data = pd.DataFrame()

    with ThreadPoolExecutor() as executor:
        future_map = {
            executor.submit(process_single_file, fp, output_folder): fp
            for fp in csv_files
        }
        for future in as_completed(future_map):
            result = future.result()
            if result is not None:
                combined_data = pd.concat([combined_data, result], ignore_index=True)

    if combined_data.empty:
        logger.warning("No valid data after cleaning. Summary is empty.")
        return

    # Compute per-column statistics
    stats = {}
    for column in combined_data.columns:
        col_data = pd.to_numeric(combined_data[column], errors="coerce").dropna()
        if col_data.empty:
            continue
        mean_val = col_data.mean()
        stats[column] = {
            "valid_rows": len(col_data),
            "max": col_data.max(),
            "min": col_data.min(),
            "mean": mean_val,
            "std": col_data.std(),
            "cv": (col_data.std() / mean_val) if mean_val != 0 else np.nan,
        }

    logger.info("Combined data statistics:")
    for column, stat in stats.items():
        logger.info(
            "  %s: count=%d, max=%.4f, min=%.4f, mean=%.4f, std=%.4f, cv=%.4f",
            column, stat["valid_rows"], stat["max"], stat["min"],
            stat["mean"], stat["std"], stat["cv"] if not np.isnan(stat["cv"]) else 0,
        )

    # Save combined summary
    summary_path = os.path.join(output_folder, summary_file)
    combined_data.to_csv(summary_path, index=False, encoding="utf-8-sig")
    logger.info("Summary saved to: %s (%d total rows)", summary_path, len(combined_data))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 7: Clean NaN rows and combine into summary."
    )
    parser.add_argument("--input-folder", required=True, help="Folder with processed CSVs.")
    parser.add_argument("--output-folder", required=True, help="Output folder for cleaned CSVs.")
    parser.add_argument("--summary-file", default="summary.csv", help="Summary filename (default: summary.csv).")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    clean_and_combine(args.input_folder, args.output_folder, args.summary_file)
