"""
AI4ESS - Lester Lorch Park Project Configuration
Central configuration for file paths, coordinate reference systems (CRS),
study area bounding boxes, and API endpoints. Works seamlessly on both
local Windows workstations and Google Colab environments.
"""

import os
from pathlib import Path

# ------------------------------------------------------------------------------
# 1. Environment & Path Resolver
# ------------------------------------------------------------------------------
def get_project_root() -> Path:
    """Resolve paths from the root containing this release copy of Scripts."""
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = get_project_root()

# Key Subdirectories
DATA_DIR = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_DIR / "Raw"
PROCESSED_DATA_DIR = DATA_DIR / "Processed"
FIELD_SURVEY_DIR = DATA_DIR / "Field_Survey"
REPORTS_DIR = PROJECT_ROOT / "Reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "Notebooks"
SCRIPTS_DIR = PROJECT_ROOT / "Scripts"

# Specific Raw Data Directories
ELEVATION_DIR = RAW_DATA_DIR / "Elevation"
SOILS_DIR = RAW_DATA_DIR / "Soils"
IMAGERY_DIR = RAW_DATA_DIR / "Imagery"
OSM_DIR = RAW_DATA_DIR / "OSM"

# Ensure directories exist
for d in [
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, FIELD_SURVEY_DIR,
    NOTEBOOKS_DIR, SCRIPTS_DIR, ELEVATION_DIR, SOILS_DIR, IMAGERY_DIR, OSM_DIR
]:
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 2. Coordinate Reference Systems (CRS)
# ------------------------------------------------------------------------------
# Analytical standard: UTM Zone 14N (NAD83), metric units (meters)
# Essential for slope, curvature, D8 flow, and TWI calculations without foot conversion
CRS_ANALYSIS = "EPSG:26914"

# Local administrative standard: Texas State Plane North Central (NAD83), US Feet
# Used for Dallas County and City of Cedar Hill reporting
CRS_LOCAL = "EPSG:2276"

# Geographic standard: WGS84 (degrees)
# Used for Web mapping (Folium, Leaflet, GeoJSON) and GPS field navigation
CRS_WGS84 = "EPSG:4326"

# ------------------------------------------------------------------------------
# 3. Lester Lorch Preserve Identifiers & Boundaries
# ------------------------------------------------------------------------------
# Dallas County Tax Appraisal Account Numbers for the 3 contiguous preserve parcels
# Total recorded acreage = 8.65 + 50.00 + 23.35 = 82.00 AC
LESTER_LORCH_PARCEL_ACCOUNTS = [
    "65067655510170000",  # Parcel 52: 8.650 AC
    "65067655510160000",  # Parcel 53: 50.000 AC (Main park preserve)
    "65067655510180000",  # Parcel 75: 23.350 AC
]

# Source park parcels shapefile
PARK_PARCELS_SHP = DATA_DIR / "Park_Parcels" / "Park_Parcles.shp"

# Processed Boundary Files
PARK_BOUNDARY_GEOJSON = PROCESSED_DATA_DIR / "Lester_Lorch_Boundary.geojson"
PARK_PARCELS_GEOJSON = PROCESSED_DATA_DIR / "Lester_Lorch_Parcels.geojson"
PARK_BUFFER_GEOJSON = PROCESSED_DATA_DIR / "Lester_Lorch_Buffer_500m.geojson"

# Study Area Bounding Box (WGS84) - Lester Lorch Preserve
BBOX_WGS84 = {
    "minx": -96.9940,
    "miny": 32.5538,
    "maxx": -96.9865,
    "maxy": 32.5608,
}

# Study Area Hydrological Buffer Bounding Box (~500m / 0.006 deg buffer)
BBOX_BUFFER_WGS84 = {
    "minx": -96.9995,
    "miny": 32.5485,
    "maxx": -96.9810,
    "maxy": 32.5660,
}

# Preserve Centroid (WGS84)
CENTROID_WGS84 = {"lat": 32.55744, "lon": -96.98976}

# ------------------------------------------------------------------------------
# 4. External Data URLs & API Endpoints
# ------------------------------------------------------------------------------
# USGS 3DEP 1-Meter Bare-Earth LiDAR DEM (Cloud-Optimized GeoTIFF on AWS S3)
USGS_3DEP_1M_COG_URL = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/"
    "TX_Pecos_Dallas_2018_D19/TIFF/USGS_1M_14_x68y361_TX_Pecos_Dallas_2018_D19.tif"
)

# USDA Soil Data Access (SDA) REST API
USDA_SDA_POST_URL = "https://sdmdataaccess.nrcs.usda.gov/Tabular/post.rest"

# OpenStreetMap Overpass API
OVERPASS_API_URL = "https://overpass-api.de/api/interpreter"

# Microsoft Planetary Computer STAC API
PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
