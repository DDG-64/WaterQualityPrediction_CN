"""
Step 0: Merge ERA5 CSV files from different time periods.

Combines two folders of ERA5 CSVs (e.g. different download batches)
into a single set of merged files per station.
"""

import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

logger = logging.getLogger(__name__)


def merge_files(file1, file2, folder1, folder2, output_folder):
    """Merge two CSV files with matching column headers."""
    try:
        df1 = pd.read_csv(os.path.join(folder1, file1))
        headers = df1.columns.tolist()

        df2 = pd.read_csv(os.path.join(folder2, file2))

        if not set(headers).issubset(df2.columns):
            raise ValueError(
                f"Headers of {file2} do not fully match {file1}."
            )

        df2_reordered = df2[headers]
        combined_df = pd.concat([df1, df2_reordered], ignore_index=True)

        output_path = os.path.join(output_folder, file1)
        combined_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info("Merged: %s", file1)
    except Exception as e:
        logger.error("Error merging %s and %s: %s", file1, file2, e)


def main(folder1, folder2, output_folder):
    """Merge all matching CSV files from two folders."""
    os.makedirs(output_folder, exist_ok=True)

    files1 = sorted(f for f in os.listdir(folder1) if f.endswith(".csv"))
    files2 = sorted(f for f in os.listdir(folder2) if f.endswith(".csv"))

    if len(files1) != len(files2):
        logger.error(
            "File count mismatch: folder1 has %d, folder2 has %d.",
            len(files1), len(files2),
        )
        return

    file_pairs = list(zip(files1, files2))

    with ThreadPoolExecutor() as executor:
        for f1, f2 in file_pairs:
            executor.submit(merge_files, f1, f2, folder1, folder2, output_folder)

    logger.info("All files merged.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 0: Merge ERA5 CSVs from different time periods."
    )
    parser.add_argument("--folder1", required=True, help="First ERA5 CSV folder.")
    parser.add_argument("--folder2", required=True, help="Second ERA5 CSV folder.")
    parser.add_argument("--output-folder", required=True, help="Output folder for merged CSVs.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    main(args.folder1, args.folder2, args.output_folder)
