"""
Assign Koppen climate classification to station data.

Reads per-station CSV files and the Koppen climate zone shapefile,
performs spatial join to assign climate_code_mapped to each row.
For points that fall outside any polygon, uses nearest-neighbor
lookup from the global valid dataset as fallback.

Input:
  - Station CSV folder (each file has longitude, latitude columns)
  - Koppen climate zone shapefile (data/climate_map/气候区划.shp)

Output:
  - Per-station CSVs with added climate_code_mapped column.

This script is used BEFORE step8_add_population.py to generate
the population/climate CSVs that step8 merges.
"""

import os
import argparse
import logging

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# Koppen climate classification encoding (case-insensitive)
CLIMATE_ENCODING = {
    "af": 1, "am": 2, "aw": 3,                                    # Tropical
    "bwh": 4, "bwk": 5, "bsh": 6, "bsk": 7,                      # Arid
    "csa": 8, "csb": 9, "cwa": 10, "cwb": 11, "cfa": 12, "cfb": 13,  # Temperate
    "dwa": 14, "dwb": 15, "dfa": 16, "dfb": 17, "dfc": 18, "dwc": 19,  # Continental
    "et": 20, "ef": 21,                                            # Polar
}


def _find_column(columns, keywords):
    """Find the first column name containing any of the given keywords."""
    for col in columns:
        for kw in keywords:
            if kw in col.lower():
                return col
    return None


def _build_global_valid_dataset(input_folder, koppen, climate_column):
    """First pass: build global valid dataset for nearest-neighbor fallback.

    Returns:
        (global_valid_gdf, global_tree, global_coords) or (None, None, None).
    """
    global_valid_list = []

    for fn in os.listdir(input_folder):
        if not fn.endswith(".csv"):
            continue
        try:
            df = pd.read_csv(os.path.join(input_folder, fn))
        except Exception as e:
            logger.warning("Error reading %s: %s", fn, e)
            continue

        if "latitude" not in df.columns or "longitude" not in df.columns:
            continue

        df["latitude"] = df["latitude"].round(6)
        df["longitude"] = df["longitude"].round(6)
        df["geometry"] = df.apply(
            lambda r: Point(r["longitude"], r["latitude"]), axis=1)
        geo_df = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")

        res = gpd.sjoin(geo_df, koppen, how="left", predicate="intersects")
        res["climate_type"] = res.get(climate_column, "")
        res["climate_code"] = res.get("Code", "")

        valid = res[
            res["climate_type"].notna() & (res["climate_type"] != "")]
        if not valid.empty:
            global_valid_list.append(valid)

    if not global_valid_list:
        logger.warning("Global valid dataset is empty.")
        return None, None, None

    global_valid = pd.concat(global_valid_list, ignore_index=True)
    global_valid_gdf = gpd.GeoDataFrame(
        global_valid, geometry="geometry", crs="EPSG:4326")
    global_valid_proj = global_valid_gdf.to_crs("EPSG:3857")
    global_coords = np.array(
        [[geom.x, geom.y] for geom in global_valid_proj.geometry])
    global_tree = cKDTree(global_coords)

    logger.info("Global valid dataset: %d records.", len(global_valid_gdf))
    return global_valid_gdf, global_tree, global_coords


def assign_climate(input_folder, output_folder, shp_file):
    """Assign Koppen climate zone to all station CSV files.

    Args:
        input_folder: Folder with per-station CSVs (must have lon/lat).
        output_folder: Output folder for CSVs with climate_code_mapped.
        shp_file: Path to Koppen climate zone shapefile.
    """
    os.makedirs(output_folder, exist_ok=True)

    # Load shapefile
    logger.info("Loading Koppen shapefile: %s", shp_file)
    koppen = gpd.read_file(shp_file)
    if koppen.crs is None:
        koppen.set_crs("EPSG:4326", inplace=True)
    koppen = koppen.to_crs("EPSG:4326")

    # Auto-detect climate classification column
    climate_column = _find_column(koppen.columns, ["climate", "koppen", "zone"])
    if climate_column is None:
        raise ValueError(
            f"Cannot find climate classification column in shapefile. "
            f"Columns: {koppen.columns.tolist()}")
    logger.info("Climate classification column: %s", climate_column)

    # Auto-detect code column
    code_column = _find_column(koppen.columns, ["code"])
    if code_column is None:
        raise ValueError(
            f"Cannot find 'Code' column in shapefile. "
            f"Columns: {koppen.columns.tolist()}")
    logger.info("Climate code column: %s", code_column)

    # Filter invalid geometries
    koppen = koppen[~koppen.geometry.is_empty].dropna(subset=["geometry"])
    koppen["rep_point"] = koppen.geometry.representative_point()

    # Phase 1: build global valid dataset for nearest-neighbor fallback
    logger.info("Phase 1: Building global valid dataset...")
    global_valid_gdf, global_tree, global_coords = \
        _build_global_valid_dataset(input_folder, koppen, climate_column)

    # Phase 2: process each CSV
    logger.info("Phase 2: Assigning climate zones...")
    csv_files = [f for f in os.listdir(input_folder) if f.endswith(".csv")]

    for fn in csv_files:
        file_path = os.path.join(input_folder, fn)
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            logger.warning("Error reading %s: %s", fn, e)
            continue

        if "latitude" not in df.columns or "longitude" not in df.columns:
            logger.warning("%s: missing latitude/longitude columns, skipping.", fn)
            continue

        df["latitude"] = df["latitude"].round(6)
        df["longitude"] = df["longitude"].round(6)
        df["geometry"] = df.apply(
            lambda r: Point(r["longitude"], r["latitude"]), axis=1)
        geo_df = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")

        result = gpd.sjoin(geo_df, koppen, how="left", predicate="intersects")
        result["climate_type"] = result.get(climate_column, "")
        result["climate_code"] = result.get("Code", "")

        # Nearest-neighbor fallback for unmatched points
        missing_mask = result["climate_type"].isna() | (result["climate_type"] == "")
        if missing_mask.sum() > 0 and global_tree is not None:
            logger.info("%s: %d unmatched points, using nearest-neighbor fallback.",
                        fn, missing_mask.sum())
            missing_proj = result.loc[missing_mask].copy()
            missing_proj = gpd.GeoDataFrame(
                missing_proj, geometry="geometry", crs="EPSG:4326"
            ).to_crs("EPSG:3857")

            for idx, row in missing_proj.iterrows():
                pt_coord = np.array([row.geometry.x, row.geometry.y])
                _, nn_idx = global_tree.query(pt_coord, k=1)
                nearest = global_valid_gdf.iloc[nn_idx]
                result.loc[idx, "climate_type"] = nearest["climate_type"]
                result.loc[idx, "climate_code"] = nearest["climate_code"]

        # Map code to numeric encoding
        result["climate_code"] = (
            result["climate_code"].fillna("")
            .astype(str).str.strip().str.lower())
        result["climate_code_mapped"] = result["climate_code"].map(CLIMATE_ENCODING)

        # Save
        out_path = os.path.join(output_folder, fn)
        result.drop(
            columns=["geometry", "index_right"], errors="ignore"
        ).to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("Done: %s", fn)

    logger.info("All files processed. Output: %s", output_folder)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Assign Koppen climate zone to station CSV files.")
    parser.add_argument(
        "--input-folder", required=True,
        help="Folder with per-station CSVs (must have longitude, latitude).")
    parser.add_argument(
        "--output-folder", required=True,
        help="Output folder for CSVs with climate_code_mapped column.")
    parser.add_argument(
        "--shp-file",
        default=os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "data", "climate_map", "\u6c14\u5019\u533a\u5212.shp"),
        help="Path to Koppen climate zone shapefile "
             "(default: data/climate_map/\u6c14\u5019\u533a\u5212.shp).")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    assign_climate(args.input_folder, args.output_folder, args.shp_file)
