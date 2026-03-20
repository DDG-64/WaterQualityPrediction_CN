"""
Split dataset for 3-day (72h) prediction at 4-hour resolution.

Reads processed station CSVs, normalizes per modality, constructs
sliding-window time-series samples, and splits into train/val/test
by station with chronological block splitting (60/10/30).

Input:  Step 9 output folder (dataset_MT_cn format, 65 columns)
Output: train_samples.pkl, val_samples.pkl, test_samples.pkl, scalers.pkl

Temporal configuration:
  - Input window: 12 steps x 4h = 48h lookback
  - Prediction: 19 consecutive 4h steps (t to t+18) = 72h ahead
  - Station filter: >= 500 valid water temperature readings
  - Target mask threshold: >= 72 valid target entries per sample
"""

import os
import argparse
import logging

from data_splitting.utils import (
    MOD1_COLS, MOD2_COLS, MOD3_COLS, MOD4_COLS,
    TARGET_COLS, COORDS_COLS,
    load_all_data, normalize_data, filter_stations,
    extract_samples, geo_block_split, filter_by_target_validity,
    save_splits, save_scalers,
)

logger = logging.getLogger(__name__)


def main(input_folder, output_folder, min_station_count=500,
         min_target_valid=72, max_workers=12):
    """Run the 4-hour resolution data splitting pipeline."""
    required_columns = (
        MOD1_COLS + MOD2_COLS + MOD3_COLS + MOD4_COLS
        + TARGET_COLS + COORDS_COLS
    )

    # 1. Load data
    logger.info("Loading data from %s ...", input_folder)
    data = load_all_data(input_folder, required_columns, max_workers=max_workers)
    logger.info("Loaded %d records.", len(data))

    # 2. Filter stations
    counts_path = os.path.join(output_folder, "station_counts.xlsx")
    data = filter_stations(data, min_station_count, counts_path)

    # 3. Normalize per modality
    data, scaler_mod1 = normalize_data(data, MOD1_COLS)
    data, scaler_mod2 = normalize_data(data, MOD2_COLS)
    data, scaler_mod3 = normalize_data(data, MOD3_COLS)
    data, scaler_mod4 = normalize_data(data, MOD4_COLS)
    data, scaler_target = normalize_data(data, TARGET_COLS)
    logger.info("Normalization complete.")

    save_scalers({
        "scaler_mod1": scaler_mod1,
        "scaler_mod2": scaler_mod2,
        "scaler_mod3": scaler_mod3,
        "scaler_mod4": scaler_mod4,
        "scaler_target": scaler_target,
    }, output_folder)

    # 4. Extract time-series samples (GPU-accelerated)
    sequence_length = 12
    prediction_offsets = list(range(19))  # [0, 1, 2, ..., 18]

    samples = extract_samples(data, sequence_length, prediction_offsets)

    # 5. Geo-grouped block split (60/10/30)
    split_samples = geo_block_split(samples, block_size=100)

    # 6. Filter by target validity
    split_samples = filter_by_target_validity(split_samples, min_target_valid)

    # 7. Save
    split_folder = os.path.join(output_folder, "split_data")
    save_splits(split_samples, split_folder)
    logger.info("Done.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split dataset for 3-day (72h) prediction at 4-hour resolution."
    )
    parser.add_argument(
        "--input-folder", required=True,
        help="Processed dataset folder (step 9 output).",
    )
    parser.add_argument(
        "--output-folder", required=True,
        help="Output folder for split pickle files.",
    )
    parser.add_argument(
        "--min-station-count", type=int, default=500,
        help="Minimum valid water temperature readings per station (default: 500).",
    )
    parser.add_argument(
        "--min-target-valid", type=int, default=72,
        help="Minimum valid target entries per sample (default: 72).",
    )
    parser.add_argument(
        "--max-workers", type=int, default=12,
        help="Max parallel workers for data loading (default: 12).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    args = parse_args()
    main(
        args.input_folder, args.output_folder,
        args.min_station_count, args.min_target_valid, args.max_workers,
    )
