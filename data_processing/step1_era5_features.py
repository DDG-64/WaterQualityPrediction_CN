"""
Step 1: ERA5 feature engineering.

Computes derived precipitation features from raw ERA5 hourly data:
  - precip_1d:  Rolling 24-hour cumulative precipitation
  - precip_7d:  Rolling 7-day cumulative precipitation
  - precip_14d: Rolling 14-day cumulative precipitation
  - no_rain_duration: Consecutive no-rain hours

Then downsamples from hourly to every-4-hours.

Requires: cupy (GPU-accelerated). Falls back to numpy if cupy unavailable.
"""

import os
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

logger = logging.getLogger(__name__)

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    import numpy as cp
    HAS_CUPY = False


def calculate_no_rain_duration(precipitation):
    """Calculate consecutive no-rain duration at each timestep."""
    no_rain = precipitation == 0
    max_indices = cp.zeros_like(precipitation, dtype=cp.int32)
    current_max = -1

    for i in range(len(no_rain)):
        if no_rain[i]:
            current_max = i
        max_indices[i] = current_max

    indices = cp.arange(len(no_rain))
    no_rain_duration = indices - max_indices
    return no_rain_duration


def process_single_file(file_path, output_folder, gpu_id=0):
    """Process a single ERA5 CSV file: add precipitation features, downsample to 4h."""
    try:
        if HAS_CUPY:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        df = pd.read_csv(file_path, parse_dates=["date"])
        df = df.sort_values(by="date")

        if "total_precipitation_hourly" not in df.columns:
            logger.warning(
                "Skipping %s: 'total_precipitation_hourly' column missing.",
                os.path.basename(file_path),
            )
            return

        precipitation = cp.array(df["total_precipitation_hourly"].values)

        # Rolling window cumulative precipitation
        window_1d = cp.ones(24, dtype=cp.float32)
        window_7d = cp.ones(24 * 7, dtype=cp.float32)
        window_14d = cp.ones(24 * 14, dtype=cp.float32)

        precip_1d = cp.convolve(precipitation, window_1d, mode="valid")
        precip_7d = cp.convolve(precipitation, window_7d, mode="valid")
        precip_14d = cp.convolve(precipitation, window_14d, mode="valid")

        # Align length with original data
        precip_1d = cp.pad(precip_1d, (23, 0), constant_values=0)
        precip_7d = cp.pad(precip_7d, (167, 0), constant_values=0)
        precip_14d = cp.pad(precip_14d, (335, 0), constant_values=0)

        # No-rain duration
        no_rain_duration = calculate_no_rain_duration(precipitation)

        # Convert back to pandas
        to_numpy = cp.asnumpy if HAS_CUPY else lambda x: x
        df["precip_1d"] = to_numpy(precip_1d)
        df["precip_7d"] = to_numpy(precip_7d)
        df["precip_14d"] = to_numpy(precip_14d)
        df["no_rain_duration"] = to_numpy(no_rain_duration)

        # Downsample to every 4 hours
        df["hour"] = df["date"].dt.hour
        df_filtered = df[df["hour"] % 4 == 0]

        output_path = os.path.join(output_folder, os.path.basename(file_path))
        df_filtered.to_csv(output_path, index=False, encoding="UTF-8-SIG")
        logger.info("Processed: %s", output_path)

    except Exception as e:
        logger.error("Error processing %s: %s", os.path.basename(file_path), e)


def main(input_folder, output_folder, num_gpus=1, max_workers=4):
    """Process all ERA5 CSV files in parallel."""
    os.makedirs(output_folder, exist_ok=True)
    files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.endswith(".csv")
    ]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for i, file_path in enumerate(files):
            gpu_id = i % num_gpus
            executor.submit(process_single_file, file_path, output_folder, gpu_id)

    logger.info("All ERA5 files processed.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 1: ERA5 feature engineering (precipitation features + 4h downsample)."
    )
    parser.add_argument("--input-folder", required=True, help="Folder with merged ERA5 CSVs.")
    parser.add_argument("--output-folder", required=True, help="Output folder.")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs (default: 1).")
    parser.add_argument("--max-workers", type=int, default=16, help="Max parallel processes (default: 16).")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    main(args.input_folder, args.output_folder, args.num_gpus, args.max_workers)
