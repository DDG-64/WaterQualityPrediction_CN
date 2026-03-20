"""
Shared configuration for GEE initialization, logging, and common utilities.
"""

import os
import sys
import logging

import ee
from dotenv import load_dotenv

# Default constants
BUFFER_HALF_SIDE_M = 2500  # half side of 5km x 5km square buffer
MAX_WORKERS = 50

load_dotenv()


def initialize_gee(project_id=None):
    """
    Initialize Google Earth Engine.

    Reads the project ID from the argument, falling back to the
    GEE_PROJECT_ID environment variable. Attempts ee.Initialize() first;
    if that fails, triggers ee.Authenticate() then retries.

    Args:
        project_id: GEE project ID. If None, reads from env GEE_PROJECT_ID.
    """
    if project_id is None:
        project_id = os.environ.get("GEE_PROJECT_ID")

    kwargs = {}
    if project_id:
        kwargs["project"] = project_id

    try:
        ee.Initialize(**kwargs)
    except Exception:
        ee.Authenticate()
        ee.Initialize(**kwargs)


def create_square_buffer(lon, lat, half_side_m=BUFFER_HALF_SIDE_M):
    """
    Create a 5km x 5km (by default) square buffer around a point.

    Args:
        lon: Longitude of the center point.
        lat: Latitude of the center point.
        half_side_m: Half the side length in meters (default 2500 for 5km square).

    Returns:
        ee.Geometry.Rectangle representing the square buffer.
    """
    point = ee.Geometry.Point([lon, lat])
    return point.buffer(half_side_m).bounds()


def setup_logging(level=logging.INFO):
    """
    Configure logging with a standard format.

    Args:
        level: Logging level (default INFO).

    Returns:
        The root logger.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger()
