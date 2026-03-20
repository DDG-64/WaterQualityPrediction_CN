"""
Unified GEE data download runner.

Run all downloads or individual ones by name.

Usage examples:
    # Run ALL downloads:
    python data_download/run_download.py --config config/pipeline_config.yaml

    # Run specific downloads:
    python data_download/run_download.py --config config/pipeline_config.yaml --steps cams,era5

    # List available download steps:
    python data_download/run_download.py --list
"""

import os
import sys
import argparse
import logging
import time
import yaml

logger = logging.getLogger(__name__)

STEPS = [
    {
        "name": "cams",
        "description": "Download CAMS atmospheric composition data",
        "required_keys": ["cams_input_file", "cams_output_dir",
                          "cams_start_date", "cams_end_date"],
    },
    {
        "name": "era5",
        "description": "Download ERA5-Land climate reanalysis data",
        "required_keys": ["era5_input_file", "era5_output_dir"],
    },
    {
        "name": "dw",
        "description": "Download Dynamic World land use classification",
        "required_keys": ["dw_input_file", "dw_output_file"],
    },
    {
        "name": "population",
        "description": "Download LandScan population density data",
        "required_keys": ["population_input_folder", "population_output_folder"],
    },
]

STEP_LOOKUP = {s["name"]: s for s in STEPS}


def run_step(step_info, cfg):
    """Execute a single download step."""
    name = step_info["name"]
    logger.info("=" * 60)
    logger.info("Download: %s — %s", name, step_info["description"])
    logger.info("=" * 60)

    for key in step_info["required_keys"]:
        if key not in cfg:
            raise ValueError(
                f"Download '{name}' requires config key '{key}' but it is missing.")

    start = time.time()

    from config.settings import initialize_gee
    initialize_gee(cfg.get("gee_project_id"))

    if name == "cams":
        from data_download.download_cams import process_points_from_excel
        process_points_from_excel(
            cfg["cams_input_file"], cfg["cams_output_dir"],
            cfg["cams_start_date"], cfg["cams_end_date"])

    elif name == "era5":
        from data_download.download_era5 import process_stations_from_csv
        process_stations_from_csv(
            cfg["era5_input_file"], cfg["era5_output_dir"],
            max_workers=cfg.get("era5_max_workers", 20))

    elif name == "dw":
        from data_download.download_dw import main as dw_main
        dw_main(cfg["dw_input_file"], cfg["dw_output_file"],
                max_threads=cfg.get("dw_max_threads", 20))

    elif name == "population":
        from data_download.download_population import main as pop_main
        pop_main(cfg["population_input_folder"],
                 cfg["population_output_folder"],
                 max_workers=cfg.get("population_max_workers", 10))

    elapsed = time.time() - start
    logger.info("Download '%s' completed in %.1f seconds.", name, elapsed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run GEE data downloads (all or selected).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Available downloads:
  cams        CAMS atmospheric composition (aerosol, NO2, SO2, CO, CH4)
  era5        ERA5-Land climate reanalysis (temperature, precipitation, etc.)
  dw          Dynamic World land use classification
  population  LandScan population density

Examples:
  python data_download/run_download.py --config config/pipeline_config.yaml --steps all
  python data_download/run_download.py --config config/pipeline_config.yaml --steps cams,era5
  python data_download/run_download.py --config config/pipeline_config.yaml --steps population
""")
    parser.add_argument(
        "--config", help="YAML config file with download settings.")
    parser.add_argument(
        "--steps", default="all",
        help="Downloads to run: 'all' or comma-separated names (default: all).")
    parser.add_argument(
        "--list", action="store_true",
        help="List available download steps and exit.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list:
        print("\nAvailable download steps:\n")
        print(f"  {'Name':<14} Description")
        print(f"  {'-'*14} {'-'*50}")
        for s in STEPS:
            print(f"  {s['name']:<14} {s['description']}")
        print(f"\nUsage: --steps all | --steps cams,era5")
        return

    if not args.config:
        print("Error: --config is required. "
              "See config/pipeline_config_example.yaml for template.")
        sys.exit(1)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.steps == "all":
        selected = list(STEPS)
    else:
        selected = []
        for name in args.steps.split(","):
            name = name.strip()
            if name not in STEP_LOOKUP:
                raise ValueError(
                    f"Unknown download: '{name}'. "
                    f"Available: {[s['name'] for s in STEPS]}")
            selected.append(STEP_LOOKUP[name])

    logger.info("Running %d download(s): %s",
                len(selected), [s["name"] for s in selected])

    total_start = time.time()
    for step_info in selected:
        run_step(step_info, cfg)

    total_elapsed = time.time() - total_start
    logger.info("All downloads complete. Total time: %.1f seconds.", total_elapsed)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
