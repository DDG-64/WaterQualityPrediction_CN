"""
Land use image fusion pipeline.

Processes Dynamic World land use PNG images through multiple stages:
  A) GPU-accelerated transparent pixel filling and monthly image fusion
  B) Processed PNG to CSV conversion (label proportions)
  C) PNG downsampling via majority vote
  D) CSV merging into XLSX

Each stage can be run independently via subcommands.
"""

import os
import re
import sys
import glob
import csv
import argparse
import logging
from datetime import datetime
from collections import defaultdict, Counter
import calendar
import concurrent.futures

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import setup_logging

logger = logging.getLogger(__name__)

# ==============================
# Fixed color palette and land use type mapping
# ==============================
FIXED_PALETTE = [
    "419bdf",  # water
    "397d49",  # trees
    "88b053",  # grass
    "7a87c6",  # flooded_vegetation
    "e49635",  # crops
    "dfc35a",  # shrub_and_scrub
    "c4281b",  # built
    "a59b8f",  # bare
    "b39fe1",  # snow_and_ice
]
LABEL_NAMES = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]


def hex_to_rgb(hex_str):
    """Convert a hex color string to an (R, G, B) tuple."""
    return tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))


# Build RGB -> label name mapping
color_label_map = {}
for _name, _hexcol in zip(LABEL_NAMES, FIXED_PALETTE):
    _rgb = hex_to_rgb(_hexcol)
    color_label_map[_rgb] = _name


# ==============================
# Filename parsing and I/O
# ==============================
FILENAME_PATTERN = re.compile(
    r"^(\d{4}-\d{2}-\d{2})_(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)(?:_\d+)?(?:\.[^.]+)?$"
)


def parse_filename(filename):
    """
    Parse image filenames like:
      - '2023-01-15_120.1234_30.5678.png'
      - '2024-09-01_108.6342_19.0719_1'
    Returns: (date_obj, lon, lat) or None
    """
    match = FILENAME_PATTERN.match(filename)
    if not match:
        return None
    date_str, lon_str, lat_str = match.groups()
    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    return date_obj, float(lon_str), float(lat_str)


def load_image_as_array(filepath):
    """Load an image file as an RGBA numpy array."""
    with Image.open(filepath) as img:
        img = img.convert("RGBA")
        return np.array(img)


def save_array_as_image(arr, filepath):
    """Save a numpy array as a PNG image."""
    img = Image.fromarray(arr)
    img.save(filepath, format="PNG")


# ==============================
# Utility functions
# ==============================
def is_transparent_pixel(pixel):
    """Check if a pixel (R, G, B, A) is transparent."""
    return len(pixel) == 4 and pixel[3] == 0


def month_diff(m1, m2):
    """Calculate circular distance between two months."""
    diff = abs(m1 - m2)
    return min(diff, 12 - diff)


def compute_original_coverage(img):
    """Compute non-transparent pixel ratio for an original image."""
    H, W, _ = img.shape
    total = H * W
    non_transparent = np.sum(img[..., 3] != 0)
    return non_transparent / total


def compute_quality(arr):
    """Compute non-transparent pixel ratio for a fused image."""
    H, W, _ = arr.shape
    total = H * W
    non_transparent = np.sum(arr[..., 3] != 0)
    return non_transparent / total


def compute_label_proportions(img):
    """
    Compute proportion of each land use category in the image.
    Denominator is total pixel count (including transparent).
    Only counts fully opaque pixels with colors in the fixed palette.
    """
    H, W, _ = img.shape
    total_pixels = H * W
    label_counts = {name: 0 for name in LABEL_NAMES}

    for y in range(H):
        for x in range(W):
            px = img[y, x]
            if px[3] == 255:
                rgb = (px[0], px[1], px[2])
                if rgb in color_label_map:
                    label_counts[color_label_map[rgb]] += 1

    proportions = {name: label_counts[name] / total_pixels for name in LABEL_NAMES}
    return proportions


def get_max_original_coverage(loaded_imgs, year, month):
    """
    Find the maximum original image coverage for a given (year, month).

    If no images exist for the current month, checks the last 5 days
    of the previous month.
    """
    qualities = []
    for d, img in loaded_imgs:
        if d.year == year and d.month == month:
            qualities.append(compute_original_coverage(img))
    if qualities:
        return max(qualities)

    # Fall back to previous month's last 5 days
    if month == 1:
        prev_year = year - 1
        prev_month = 12
    else:
        prev_year = year
        prev_month = month - 1
    prev_qualities = []
    for d, img in loaded_imgs:
        if d.year == prev_year and d.month == prev_month:
            last_day = calendar.monthrange(prev_year, prev_month)[1]
            if d.day >= (last_day - 4):
                prev_qualities.append(compute_original_coverage(img))
    if prev_qualities:
        return max(prev_qualities)
    return 0.0


# ==============================
# GPU-accelerated pixel filling and fusion
# ==============================
def fill_transparent_pixels_multi_gpu(current_arr, candidate_arrays):
    """
    Fill transparent pixels in current_arr using majority vote from candidates.

    Pixels with alpha < 255 are considered as needing filling.
    Only pixels matching the fixed palette are used for voting.
    Uses GPU (CUDA) if available, otherwise falls back to CPU.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    current = torch.from_numpy(current_arr).to(torch.int64).to(device)
    H, W, _ = current.shape
    if len(candidate_arrays) == 0:
        return current.cpu().numpy()

    cand_list = []
    for arr in candidate_arrays:
        if arr.shape[-1] == 3:
            alpha = 255 * np.ones((arr.shape[0], arr.shape[1], 1), dtype=arr.dtype)
            arr = np.concatenate([arr, alpha], axis=-1)
        t = torch.from_numpy(arr).to(torch.int64).to(device)
        cand_list.append(t)

    cand_tensor = torch.stack(cand_list, dim=0)  # [C, H, W, 4]
    candidate_alpha = cand_tensor[..., 3]  # [C, H, W]
    valid_alpha = candidate_alpha != 0
    candidate_rgb = cand_tensor[..., :3]  # [C, H, W, 3]

    # Only allow pixels matching the fixed palette
    palette_tensor = torch.tensor(
        [list(hex_to_rgb(c)) for c in FIXED_PALETTE],
        dtype=torch.int64,
        device=device,
    )
    cand_rgb_exp = candidate_rgb.unsqueeze(3)  # [C,H,W,1,3]
    palette_exp = palette_tensor.view(1, 1, 1, -1, 3)  # [1,1,1,P,3]
    eq = cand_rgb_exp == palette_exp  # [C,H,W,P,3]
    valid_palette = eq.all(dim=-1).any(dim=-1)  # [C,H,W]

    valid_mask = valid_alpha & valid_palette

    # Set invalid pixels to a special value for voting
    special_value = torch.tensor(
        [300, 300, 300, 300], dtype=torch.int64, device=device
    )
    valid_mask_exp = valid_mask.unsqueeze(-1)  # [C,H,W,1]
    cand_tensor_filled = torch.where(
        valid_mask_exp, cand_tensor, special_value.expand_as(cand_tensor)
    )

    # Integer encoding for majority vote
    factor = torch.tensor(
        [1, 256, 256**2, 256**3], dtype=torch.int64, device=device
    ).view(1, 1, 1, 4)
    candidate_code = (cand_tensor_filled * factor).sum(dim=-1)  # [C,H,W]
    mode_code, _ = torch.mode(candidate_code, dim=0)  # [H,W]

    special_value_code = (special_value * factor).sum()

    # Decode back to RGBA
    output = current.clone()
    fill_mask = current[..., 3] < 255  # Pixels needing filling
    code_val = mode_code.clone()
    R = code_val % 256
    code_val //= 256
    G = code_val % 256
    code_val //= 256
    B = code_val % 256
    code_val //= 256
    A = code_val % 256

    filled_pixels = torch.stack([R, G, B, A], dim=-1)
    final_fill_mask = fill_mask & (mode_code != special_value_code)
    output[final_fill_mask] = filled_pixels[final_fill_mask]

    output = output.to(torch.uint8)
    return output.cpu().numpy()


def fuse_monthly_images_gpu(image_list):
    """
    Fuse multiple images for the same location/month via majority vote.

    Only votes on pixels matching the fixed palette colors.
    Uses GPU (CUDA) if available.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors = []
    for img in image_list:
        if img.shape[2] == 3:
            alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=img.dtype)
            img = np.concatenate([img, alpha], axis=-1)
        t = torch.from_numpy(img).to(torch.int64).to(device)
        tensors.append(t)

    stacked = torch.stack(tensors, dim=0)  # [N, H, W, 4]

    # Encode each pixel's RGBA as a single integer
    factors = torch.tensor(
        [1, 256, 256**2, 256**3], dtype=torch.int64, device=device
    ).view(1, 1, 1, 4)
    codes = (stacked * factors).sum(dim=-1)  # [N, H, W]

    # Compute allowed codes from the fixed palette (alpha=255)
    allowed_codes = []
    for hex_str in FIXED_PALETTE:
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        a = 255
        code_val = r + 256 * g + (256**2) * b + (256**3) * a
        allowed_codes.append(code_val)
    allowed_codes_tensor = torch.tensor(
        allowed_codes, dtype=torch.int64, device=device
    )

    # Count occurrences of each palette color at each pixel position
    comparison = codes.unsqueeze(-1) == allowed_codes_tensor.view(
        1, 1, 1, -1
    )  # [N, H, W, P]
    counts = comparison.sum(dim=0)  # [H, W, P]

    max_counts, max_indices = counts.max(dim=-1)  # [H, W]
    fused_codes = allowed_codes_tensor[max_indices]

    valid_mask = max_counts > 0

    # Decode fused codes back to RGBA
    H, W = fused_codes.shape
    out = torch.empty((H, W, 4), dtype=torch.int64, device=device)
    temp = fused_codes.clone()
    out[..., 0] = temp % 256
    temp //= 256
    out[..., 1] = temp % 256
    temp //= 256
    out[..., 2] = temp % 256
    temp //= 256
    out[..., 3] = temp % 256

    out[~valid_mask] = 0
    out = out.to(torch.uint8)
    return out.cpu().numpy()


# ==============================
# Temporal interpolation
# ==============================
def temporal_interpolation_for_fused(fused_img, candidate_imgs):
    """
    Fill remaining transparent or off-palette pixels in a fused image
    using majority vote from temporal candidate images.
    """
    H, W, _ = fused_img.shape
    result = fused_img.copy()
    for y in range(H):
        for x in range(W):
            pixel = result[y, x]
            if pixel[3] < 255 or tuple(pixel[:3]) not in color_label_map:
                pixel_candidates = []
                for cand in candidate_imgs:
                    px = cand[y, x]
                    if px[3] == 255:
                        if tuple(px[:3]) in color_label_map:
                            pixel_candidates.append(tuple(px[:3]))
                if pixel_candidates:
                    mode_color = Counter(pixel_candidates).most_common(1)[0][0]
                    result[y, x] = np.array(
                        list(mode_color) + [255], dtype=np.uint8
                    )
    return result


def supplement_with_overall(fused_img, overall_img):
    """Supplement a fused image with a global/overall image for remaining gaps."""
    H, W, _ = fused_img.shape
    new_img = fused_img.copy()
    for y in range(H):
        for x in range(W):
            if fused_img[y, x, 3] == 0 and overall_img[y, x, 3] != 0:
                new_img[y, x] = overall_img[y, x]
    return new_img


# ==============================
# Part A: Monthly fusion pipeline
# ==============================
def fuse_all_months_for_group(images_info, quality_threshold=0.8):
    """
    Fuse all daily images for a location into monthly composites.

    Steps:
      1. Group images by (year, month)
      2. For each month, fill transparent pixels using same-month candidates
      3. Fuse filled images via majority vote
    """
    loaded = [(date, load_image_as_array(fp)) for date, fp in images_info]
    loaded.sort(key=lambda x: x[0])

    ym_groups = defaultdict(list)
    for date, img in loaded:
        ym_groups[(date.year, date.month)].append((date, img))

    fused_dict = {}
    for (year, month), group_list in ym_groups.items():
        filled_imgs = []
        for i, (date, current_arr) in enumerate(group_list):
            candidate_arrays = [
                img2
                for j, (d2, img2) in enumerate(group_list)
                if j != i and month_diff(d2.month, date.month) <= 1
            ]
            if not candidate_arrays:
                candidate_arrays = [
                    img2 for j, (d2, img2) in enumerate(group_list) if j != i
                ]
            filled = fill_transparent_pixels_multi_gpu(current_arr, candidate_arrays)
            filled_imgs.append(filled)

        fused_img = fuse_monthly_images_gpu(filled_imgs)
        q = compute_quality(fused_img)
        max_conf = get_max_original_coverage(loaded, year, month)
        label_props = compute_label_proportions(fused_img)

        fused_dict[(year, month)] = (fused_img, max_conf, label_props, q)

    return fused_dict, loaded


def month_distance(y1, m1, y2, m2):
    """Calculate absolute month distance between two (year, month) pairs."""
    return abs((y1 * 12 + (m1 - 1)) - (y2 * 12 + (m2 - 1)))


def temporal_supplement_for_months(fused_dict, loaded_list, coverage_threshold=0.8):
    """
    Supplement monthly fused images that have insufficient coverage.

    Uses images from +/- 6 months and historically similar months (+/- 3 months)
    for majority vote temporal interpolation.
    """
    all_ym = sorted(list(fused_dict.keys()))
    monthly_images = {
        (ym[0], ym[1]): fused_dict[ym][0] for ym in fused_dict
    }

    new_fused_dict = {}

    for i, (year, month) in enumerate(all_ym):
        fused_img, max_conf, label_props, initial_quality = fused_dict[
            (year, month)
        ]

        if initial_quality >= coverage_threshold:
            new_fused_dict[(year, month)] = (fused_img, max_conf, label_props)
            continue

        # Collect candidate images from +/- 6 months
        candidate_imgs = []
        for offset in range(-6, 7):
            if offset == 0:
                continue
            ym_idx = i + offset
            if 0 <= ym_idx < len(all_ym):
                y2, m2 = all_ym[ym_idx]
                candidate_imgs.append(monthly_images[(y2, m2)])

        # Collect historically similar months (+/- 3 months)
        for (y2, m2) in fused_dict.keys():
            if (y2, m2) == (year, month):
                continue
            dist = month_distance(year, month, y2, m2)
            if dist <= 3:
                candidate_imgs.append(monthly_images[(y2, m2)])

        supplemented = temporal_interpolation_for_fused(fused_img, candidate_imgs)

        final_quality = compute_quality(supplemented)
        label_props_new = compute_label_proportions(supplemented)

        new_fused_dict[(year, month)] = (supplemented, max_conf, label_props_new)

    return new_fused_dict


def process_single_folder(
    input_folder, output_folder, csv_root, folder_idx, coverage_threshold=1
):
    """
    Process a single folder of raw daily land use images.

    Performs monthly fusion, temporal supplementation, saves output images
    and writes a CSV with label proportions.
    """
    os.makedirs(output_folder, exist_ok=True)

    folder_name = os.path.basename(input_folder)
    csv_filename = f"{folder_idx}_{folder_name}.csv"
    csv_path = os.path.join(csv_root, csv_filename)

    fieldnames = ["year", "month", "lon", "lat", "confidence"] + LABEL_NAMES
    write_header = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        groups = defaultdict(list)
        for filepath in glob.glob(os.path.join(input_folder, "*.png")):
            filename = os.path.basename(filepath)
            parsed = parse_filename(filename)
            if parsed is None:
                continue
            date_obj, lon, lat = parsed
            groups[(lon, lat)].append((date_obj, filepath))

        for (lon, lat), images_info in groups.items():
            logger.info(
                "Processing location lon=%s, lat=%s with %d images.",
                lon, lat, len(images_info),
            )

            fused_dict, loaded_list = fuse_all_months_for_group(
                images_info, coverage_threshold
            )
            final_fused = temporal_supplement_for_months(
                fused_dict, loaded_list, coverage_threshold
            )

            for (year, month), (
                final_img,
                max_conf,
                label_props,
            ) in final_fused.items():
                out_name = (
                    f"{year}_{month:02d}_{lon:.4f}_{lat:.4f}_{max_conf:.2f}.png"
                )
                out_path = os.path.join(output_folder, out_name)
                save_array_as_image(final_img, out_path)

                row_data = {
                    "year": year,
                    "month": month,
                    "lon": lon,
                    "lat": lat,
                    "confidence": f"{max_conf:.2f}",
                }
                for name in LABEL_NAMES:
                    row_data[name] = f"{label_props[name]:.6f}"
                writer.writerow(row_data)

    logger.info("[Folder: %s] Done. CSV -> %s", input_folder, csv_path)


def process_multiple_folders_parallel(
    input_parent, output_parent, csv_root, max_workers=12
):
    """Process all subfolders in parallel using ProcessPoolExecutor."""
    subfolders = [
        f
        for f in os.listdir(input_parent)
        if os.path.isdir(os.path.join(input_parent, f))
    ]

    os.makedirs(output_parent, exist_ok=True)
    os.makedirs(csv_root, exist_ok=True)

    futures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for idx, folder in enumerate(subfolders, start=1):
            input_folder = os.path.join(input_parent, folder)
            out_folder = os.path.join(output_parent, folder)
            futures.append(
                executor.submit(
                    process_single_folder, input_folder, out_folder, csv_root, idx
                )
            )
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error("Error processing folder: %s", e)


# ==============================
# Part B: Processed PNG to CSV
# ==============================
def parse_processed_image_info(filepath):
    """
    Parse processed image filenames in two formats:
      Format 1: "year_month_lon_lat_confidence.png"
      Format 2: "year_month_confidence.png"
        - Location is inferred from parent folder name (format: "lat_lon")
    Returns a dict with year, month, lon, lat, confidence; or None on failure.
    """
    filename = os.path.basename(filepath)
    name_no_ext = os.path.splitext(filename)[0]
    parts = name_no_ext.split("_")

    try:
        if len(parts) == 5:
            return {
                "year": int(parts[0]),
                "month": int(parts[1]),
                "lon": float(parts[2]),
                "lat": float(parts[3]),
                "confidence": float(parts[4]),
            }
        elif len(parts) == 3:
            year = int(parts[0])
            month = int(parts[1])
            confidence = float(parts[2])
            parent_folder = os.path.basename(os.path.dirname(filepath))
            loc_parts = parent_folder.split("_")
            if len(loc_parts) >= 2:
                lat = float(loc_parts[0])
                lon = float(loc_parts[1])
                return {
                    "year": year,
                    "month": month,
                    "lon": lon,
                    "lat": lat,
                    "confidence": confidence,
                }
    except Exception as e:
        logger.error("Failed to parse image info from %s: %s", filepath, e)
    return None


def process_single_folder_csv(input_folder, csv_output_folder, folder_idx):
    """
    Generate CSV from processed PNG images in a single folder.

    For each (year, month) group, keeps only the record with the highest
    confidence value.
    """
    folder_name = os.path.basename(input_folder)
    csv_filename = f"{folder_idx}_{folder_name}.csv"
    csv_path = os.path.join(csv_output_folder, csv_filename)

    fieldnames = ["year", "month", "lon", "lat", "confidence"] + LABEL_NAMES
    best_rows = {}

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.lower().endswith(".png"):
                filepath = os.path.join(root, file)
                info = parse_processed_image_info(filepath)
                if info is None:
                    continue
                img = load_image_as_array(filepath)
                label_props = compute_label_proportions(img)
                key = (info["year"], info["month"])
                row_data = {
                    "year": info["year"],
                    "month": info["month"],
                    "lon": info["lon"],
                    "lat": info["lat"],
                    "confidence": info["confidence"],
                }
                for label in LABEL_NAMES:
                    row_data[label] = label_props[label]

                if (
                    key not in best_rows
                    or info["confidence"] > best_rows[key]["confidence"]
                ):
                    best_rows[key] = row_data

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(best_rows.keys()):
            row = best_rows[key]
            out_row = {
                "year": row["year"],
                "month": row["month"],
                "lon": row["lon"],
                "lat": row["lat"],
                "confidence": f"{row['confidence']:.2f}",
            }
            for label in LABEL_NAMES:
                out_row[label] = f"{row[label]:.6f}"
            writer.writerow(out_row)

    logger.info("CSV saved to %s", csv_path)
    return csv_path


# ==============================
# Part C: PNG downsampling (majority vote)
# ==============================
def downsample_majority_vote(image, target_size=(32, 32)):
    """
    Downsample an RGBA image using block-wise majority voting.

    If the source dimensions are not evenly divisible by target_size,
    the image is cropped to the nearest multiple.

    Args:
        image: RGBA numpy array.
        target_size: (height, width) tuple for the output size.
    """
    H, W, C = image.shape
    target_h, target_w = target_size
    block_h = H // target_h
    block_w = W // target_w
    new_H = block_h * target_h
    new_W = block_w * target_w
    image_cropped = image[:new_H, :new_W, :]
    reshaped = image_cropped.reshape(target_h, block_h, target_w, block_w, C)
    downsampled = np.zeros((target_h, target_w, C), dtype=image.dtype)
    for i in range(target_h):
        for j in range(target_w):
            block = reshaped[i, :, j, :, :]
            block_flat = block.reshape(-1, C)
            vals, counts = np.unique(block_flat, axis=0, return_counts=True)
            majority_idx = np.argmax(counts)
            downsampled[i, j, :] = vals[majority_idx]
    return downsampled


def process_image(filepath, input_root, output_root, target_size):
    """Downsample a single image and save to the output directory."""
    rel_path = os.path.relpath(filepath, input_root)
    output_path = os.path.join(output_root, rel_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with Image.open(filepath) as img:
        img = img.convert("RGBA")
        image_array = np.array(img)

    downsampled = downsample_majority_vote(image_array, target_size=target_size)
    out_img = Image.fromarray(downsampled)
    out_img.save(output_path, format="PNG")
    logger.info("Processed: %s -> %s", filepath, output_path)
    return output_path


def process_all_images(input_root, output_root, target_size=(32, 32), max_workers=14):
    """Downsample all PNG images in a directory tree using parallel processing."""
    image_files = []
    for root, dirs, files in os.walk(input_root):
        for file in files:
            if file.lower().endswith(".png"):
                image_files.append(os.path.join(root, file))
    logger.info("Found %d images.", len(image_files))

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for filepath in image_files:
            futures.append(
                executor.submit(
                    process_image, filepath, input_root, output_root, target_size
                )
            )
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error("Error processing an image: %s", e)


# ==============================
# Part D: CSV to XLSX merge
# ==============================
def merge_csv_to_xlsx(csv_folder, xlsx_output_path):
    """Merge all CSV files in a folder into a single XLSX file."""
    import pandas as pd

    csv_files = glob.glob(os.path.join(csv_folder, "*.csv"))
    logger.info("Found %d CSV files.", len(csv_files))

    dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            dfs.append(df)
        except Exception as e:
            logger.error("Error reading %s: %s", csv_file, e)

    if dfs:
        merged_df = pd.concat(dfs, ignore_index=True)
        merged_df["month_combined"] = (
            merged_df["year"].astype(str) + "-" + merged_df["month"].astype(str)
        )
        merged_df.rename(
            columns={"lat": "latitude", "lon": "longitude"}, inplace=True
        )
        merged_df.drop(columns=["year", "month"], inplace=True)
        merged_df.rename(columns={"month_combined": "month"}, inplace=True)

        desired_order = [
            "month", "water", "snow_and_ice", "trees", "grass",
            "flooded_vegetation", "crops", "shrub_and_scrub", "built",
            "bare", "latitude", "longitude", "confidence",
        ]
        merged_df = merged_df[desired_order]
        merged_df.to_excel(xlsx_output_path, index=False)
        logger.info(
            "Merge complete: %d CSV files merged, saved to %s",
            len(csv_files), xlsx_output_path,
        )
    else:
        logger.warning("No CSV files found to merge.")


# ==============================
# CLI entry point
# ==============================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Land use image fusion and processing pipeline."
    )
    subparsers = parser.add_subparsers(dest="command", help="Processing stage to run.")

    # Part A: fuse
    fuse_parser = subparsers.add_parser(
        "fuse", help="GPU-accelerated monthly image fusion."
    )
    fuse_parser.add_argument(
        "--input-parent", required=True, help="Parent directory containing subfolders of raw PNG images."
    )
    fuse_parser.add_argument(
        "--output-parent", required=True, help="Parent directory for fused output images."
    )
    fuse_parser.add_argument(
        "--csv-root", required=True, help="Directory for output CSV files."
    )
    fuse_parser.add_argument(
        "--max-workers", type=int, default=12, help="Number of parallel processes (default: 12)."
    )

    # Part B: to-csv
    csv_parser = subparsers.add_parser(
        "to-csv", help="Generate CSV from processed PNG images."
    )
    csv_parser.add_argument(
        "--input-parent", required=True, help="Parent directory containing processed image subfolders."
    )
    csv_parser.add_argument(
        "--csv-output", required=True, help="Directory to save output CSV files."
    )
    csv_parser.add_argument(
        "--max-workers", type=int, default=14, help="Number of parallel processes (default: 14)."
    )

    # Part C: downsample
    ds_parser = subparsers.add_parser(
        "downsample", help="Downsample PNG images via majority vote."
    )
    ds_parser.add_argument(
        "--input-root", required=True, help="Root directory of source images."
    )
    ds_parser.add_argument(
        "--output-root", required=True, help="Root directory for downsampled output."
    )
    ds_parser.add_argument(
        "--target-size", type=int, nargs=2, default=[32, 32],
        metavar=("HEIGHT", "WIDTH"),
        help="Target dimensions for downsampling (default: 32 32)."
    )
    ds_parser.add_argument(
        "--max-workers", type=int, default=14, help="Number of parallel processes (default: 14)."
    )

    # Part D: merge
    merge_parser = subparsers.add_parser(
        "merge", help="Merge CSV files into a single XLSX file."
    )
    merge_parser.add_argument(
        "--csv-folder", required=True, help="Folder containing CSV files to merge."
    )
    merge_parser.add_argument(
        "--output-xlsx", required=True, help="Path for the output XLSX file."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging()

    if args.command == "fuse":
        process_multiple_folders_parallel(
            args.input_parent, args.output_parent, args.csv_root, args.max_workers
        )
    elif args.command == "to-csv":
        os.makedirs(args.csv_output, exist_ok=True)
        input_parent = args.input_parent
        subfolders = [
            os.path.join(input_parent, d)
            for d in os.listdir(input_parent)
            if os.path.isdir(os.path.join(input_parent, d))
        ]
        subfolders.sort()
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.max_workers
        ) as executor:
            futures = []
            for idx, subfolder in enumerate(subfolders, start=1):
                futures.append(
                    executor.submit(
                        process_single_folder_csv,
                        subfolder,
                        args.csv_output,
                        idx,
                    )
                )
            for future in concurrent.futures.as_completed(futures):
                try:
                    csv_path = future.result()
                    logger.info("Completed: %s", csv_path)
                except Exception as e:
                    logger.error("Error processing subfolder: %s", e)
    elif args.command == "downsample":
        target_size = tuple(args.target_size)
        process_all_images(
            args.input_root, args.output_root, target_size, args.max_workers
        )
    elif args.command == "merge":
        merge_csv_to_xlsx(args.csv_folder, args.output_xlsx)
    else:
        parse_args()  # Will print help
