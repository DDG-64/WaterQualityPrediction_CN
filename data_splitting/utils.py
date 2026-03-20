"""
Shared utilities for data splitting scripts.

Provides parallel CSV loading, MinMax normalization, GPU-accelerated
sliding window extraction, and geo-grouped train/val/test splitting.
"""

import os
import logging
import pickle

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── Column definitions ──────────────────────────────────────────────

# Modality 1: Air quality (sliding window)
MOD1_COLS = [
    "aerosol_optical_depth", "particulate_10um",
    "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide",
    "nitrogen_monoxide", "methane",
]

# Modality 2: Meteorological (sliding window)
MOD2_COLS = [
    "snowfall_hourly", "sub_surface_runoff_hourly", "surface_net_solar_radiation",
    "surface_pressure", "surface_runoff_hourly", "temperature_2m",
    "total_evaporation_hourly", "total_precipitation_hourly",
]

# Modality 3: Vegetation, land use, precipitation aggregates (current timestep)
MOD3_COLS = [
    "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation",
    "total_precipitation", "precip_1d", "precip_7d", "precip_14d",
    "no_rain_duration", "water", "snow_and_ice", "trees", "grass",
    "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare",
    "LandScan_Population", "climate_code_mapped",
]

# Modality 4: Socioeconomic indicators (current timestep)
MOD4_COLS = [
    "GDP", "GDP_per_capita", "Primary_Value", "Secondary_Value",
    "Tertiary_Value", "Urban_Population", "Total_Water_Use", "Water_per_Capita",
]

# Target variables (9 water quality parameters)
TARGET_COLS = [
    "\u9ad8\u9530\u9178\u76d0\u6307\u6570(mg/L)",
    "\u6c34\u6e29(\u2103)",
    "pH(\u65e0\u91cf\u7eb2)",
    "\u6eb6\u89e3\u6c27(mg/L)",
    "\u7535\u5bfc\u7387(\u03bcS/cm)",
    "\u6d4a\u5ea6(NTU)",
    "\u6c28\u6c2e(mg/L)",
    "\u603b\u78f7(mg/L)",
    "\u603b\u6c2e(mg/L)",
]

# Coordinate columns (not normalized)
COORDS_COLS = ["longitude", "latitude"]


# ── Data loading ────────────────────────────────────────────────────

def process_file(file_path, required_columns):
    """Read and preprocess a single CSV file.

    - Replaces '--' with NaN
    - Fills missing columns with NaN
    - Converts to numeric (category encoding for province column)
    - Does NOT drop NaN rows (handled later after windowing)
    """
    try:
        df = pd.read_csv(file_path)
        df.replace("--", np.nan, inplace=True)

        for col in set(required_columns) - set(df.columns):
            df[col] = np.nan

        for col in required_columns:
            if col == "\u7701\u4efd":
                df[col] = df[col].astype("category").cat.codes
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df
    except Exception as e:
        logger.error("Error processing %s: %s", file_path, e)
        return pd.DataFrame(columns=required_columns)


def load_all_data(folder_path, required_columns, max_workers=8):
    """Parallel load all CSV files from a folder into one DataFrame."""
    file_paths = [
        os.path.join(folder_path, fn)
        for fn in os.listdir(folder_path)
        if fn.endswith(".csv")
    ]
    dfs = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_file, fp, required_columns): fp
            for fp in file_paths
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Loading CSVs"):
            df = future.result()
            if not df.empty:
                dfs.append(df)

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=required_columns)


# ── Normalization ───────────────────────────────────────────────────

def normalize_data(df, columns, scaler=None):
    """MinMax normalize specified columns. Returns (df, scaler)."""
    if scaler is None:
        scaler = MinMaxScaler()
        df[columns] = scaler.fit_transform(df[columns])
    else:
        df[columns] = scaler.transform(df[columns])
    return df, scaler


# ── Station filtering ───────────────────────────────────────────────

def filter_stations(data, min_valid_count, count_output_path=None):
    """Filter stations by minimum valid water temperature readings.

    Groups by (longitude, latitude), counts non-null water temperature
    records, keeps stations with >= min_valid_count valid readings.
    Optionally saves station counts to an Excel file.
    """
    temp_col = "\u6c34\u6e29(\u2103)"
    grouped = data.groupby(COORDS_COLS)

    valid_groups = []
    station_counts = []

    for coords, group in grouped:
        valid_count = group[temp_col].notnull().sum()
        station_counts.append(list(coords) + [valid_count])
        if valid_count >= min_valid_count:
            valid_groups.append(group)

    if count_output_path:
        os.makedirs(os.path.dirname(count_output_path), exist_ok=True)
        counts_df = pd.DataFrame(station_counts, columns=COORDS_COLS + ["valid_count"])
        counts_df.to_excel(count_output_path, index=False)
        logger.info("Station counts saved to: %s", count_output_path)

    logger.info("Stations with >= %d valid readings: %d / %d",
                min_valid_count, len(valid_groups), len(station_counts))

    if not valid_groups:
        raise ValueError(f"No stations have >= {min_valid_count} valid water temperature readings.")

    return pd.concat(valid_groups, axis=0)


# ── GPU-accelerated sample extraction ───────────────────────────────

def extract_samples(data, sequence_length, prediction_offsets):
    """Extract time-series samples using GPU-accelerated sliding windows.

    Args:
        data: normalized DataFrame
        sequence_length: input window length (number of timesteps)
        prediction_offsets: list of prediction time offsets from reference

    Returns:
        dict with keys: mod1, mod2, mod3, mod4, coords, target, target_mask
    """
    import torch

    prediction_length = len(prediction_offsets)
    n_total = len(data)
    max_offset = max(prediction_offsets)

    if n_total < sequence_length + max_offset:
        raise ValueError(
            f"Not enough data ({n_total} rows) for sequence_length={sequence_length} "
            f"+ max_offset={max_offset}."
        )

    n_samples = n_total - sequence_length - max_offset + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s, constructing %d samples...", device, n_samples)

    # Modality 1 & 2: sliding windows
    mod1_t = torch.tensor(data[MOD1_COLS].values, dtype=torch.float32, device=device)
    mod1_win = mod1_t.unfold(0, sequence_length, 1)[:n_samples]

    mod2_t = torch.tensor(data[MOD2_COLS].values, dtype=torch.float32, device=device)
    mod2_win = mod2_t.unfold(0, sequence_length, 1)[:n_samples]

    # Modality 3, 4, coords: current timestep only
    ref_start = sequence_length - 1
    mod3_t = torch.tensor(
        data[MOD3_COLS].values[ref_start: ref_start + n_samples],
        dtype=torch.float32, device=device,
    )
    mod4_t = torch.tensor(
        data[MOD4_COLS].values[ref_start: ref_start + n_samples],
        dtype=torch.float32, device=device,
    )
    coords_t = torch.tensor(
        data[COORDS_COLS].values[ref_start: ref_start + n_samples],
        dtype=torch.float32, device=device,
    )

    # Target: extract at prediction offsets
    target_full = torch.tensor(data[TARGET_COLS].values, dtype=torch.float32, device=device)
    mask_full = (~torch.isnan(target_full)).float()

    ref_indices = torch.arange(n_samples, device=device).unsqueeze(1) + sequence_length - 1
    offsets = torch.tensor(prediction_offsets, device=device).unsqueeze(0)
    target_idx = ref_indices + offsets

    target_win = target_full[target_idx]
    mask_win = mask_full[target_idx]

    logger.info(
        "Samples: %d, input window: %d steps, prediction: %d offsets",
        n_samples, sequence_length, prediction_length,
    )

    # Filter: keep samples where all input modalities are non-NaN
    valid = (
        ~np.isnan(mod1_win.cpu().numpy()).any(axis=(1, 2))
        & ~np.isnan(mod2_win.cpu().numpy()).any(axis=(1, 2))
        & ~np.isnan(mod3_t.cpu().numpy()).any(axis=1)
        & ~np.isnan(mod4_t.cpu().numpy()).any(axis=1)
        & ~np.isnan(coords_t.cpu().numpy()).any(axis=1)
    )

    samples = {
        "mod1": mod1_win.cpu().numpy()[valid],
        "mod2": mod2_win.cpu().numpy()[valid],
        "mod3": mod3_t.cpu().numpy()[valid],
        "mod4": mod4_t.cpu().numpy()[valid],
        "coords": coords_t.cpu().numpy()[valid],
        "target": target_win.cpu().numpy()[valid],
        "target_mask": mask_win.cpu().numpy()[valid],
    }
    logger.info("After NaN filtering: %d samples", samples["mod1"].shape[0])
    return samples


# ── Geo-grouped train/val/test splitting ────────────────────────────

def geo_block_split(samples, block_size=100, train_ratio=0.6, val_ratio=0.1):
    """Split samples by station, then chronologically within blocks.

    Groups samples by (longitude, latitude). Within each station,
    splits every `block_size` consecutive samples into
    train/val/test at the given ratios.
    """
    coords_array = samples["coords"]
    unique_coords = np.unique(coords_array, axis=0)
    logger.info("Splitting %d samples across %d stations...",
                len(coords_array), len(unique_coords))

    keys = list(samples.keys())
    split_lists = {
        split: {k: [] for k in keys}
        for split in ["train", "val", "test"]
    }

    for coord in unique_coords:
        group_idx = np.where((coords_array == coord).all(axis=1))[0]
        group_idx = np.sort(group_idx)
        n_group = len(group_idx)

        # Process in blocks
        for start in range(0, n_group, block_size):
            block_idx = group_idx[start: start + block_size]
            n = len(block_idx)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            splits = {
                "train": block_idx[:train_end],
                "val": block_idx[train_end:val_end],
                "test": block_idx[val_end:],
            }

            for split_name, idx in splits.items():
                if len(idx) > 0:
                    for k in keys:
                        split_lists[split_name][k].append(samples[k][idx])

    # Concatenate all blocks
    result = {}
    for split_name in ["train", "val", "test"]:
        result[split_name] = {
            k: np.concatenate(v, axis=0)
            for k, v in split_lists[split_name].items()
        }

    return result


def filter_by_target_validity(split_samples, min_valid):
    """Remove samples with too few valid target values."""
    for split in ["train", "val", "test"]:
        valid_counts = np.sum(split_samples[split]["target_mask"] > 0, axis=(1, 2))
        keep = valid_counts >= min_valid
        for key in split_samples[split]:
            split_samples[split][key] = split_samples[split][key][keep]
        logger.info("%s: %d samples after target validity filter (>= %d)",
                    split, split_samples[split]["mod1"].shape[0], min_valid)
    return split_samples


# ── Save / load helpers ─────────────────────────────────────────────

def save_splits(split_samples, output_folder):
    """Save train/val/test splits as pickle files."""
    os.makedirs(output_folder, exist_ok=True)
    for split in ["train", "val", "test"]:
        path = os.path.join(output_folder, f"{split}_samples.pkl")
        with open(path, "wb") as f:
            pickle.dump(split_samples[split], f)
        logger.info("Saved %s: %d samples -> %s",
                    split, split_samples[split]["mod1"].shape[0], path)


def save_scalers(scalers, output_folder):
    """Save normalization scalers as pickle."""
    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, "scalers.pkl")
    with open(path, "wb") as f:
        pickle.dump(scalers, f)
    logger.info("Scalers saved to: %s", path)
