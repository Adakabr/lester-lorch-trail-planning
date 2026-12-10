"""
AI4ESS - Wall-to-Wall Physical Environmental Susceptibility Modeling
Lester Lorch Park, Cedar Hill, TX

Generates interpretable physical environmental components at 1.0-meter resolution:
1. Terrain Difficulty Index (0 - 100)
2. Potential Wetness & Drainage Susceptibility Index (0 - 100) - physically decoupled from dry survey!
3. Soil Tread Stability / Degradation Index (0 - 100)
4. Vegetation & Physical Obstruction Index (0 - 100)
5. Social & Planning Constraints (Disc-golf avoidance buffer & boundary masks)
6. Composite Trail Planning Cost Surface
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
import rasterio
from rasterio.features import rasterize, geometry_mask
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt, gaussian_filter

sys.path.append(str(Path(__file__).resolve().parent))
from config import (
    PROJECT_ROOT, DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    PARK_BOUNDARY_GEOJSON, CRS_ANALYSIS, CRS_WGS84
)

TERRAIN_DIR = PROCESSED_DATA_DIR / "Terrain_Hydrology" / "Park_Clipped"
SUSCEPT_DIR = PROCESSED_DATA_DIR / "Susceptibility"
SUSCEPT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. Terrain Difficulty Index
# ------------------------------------------------------------------------------
def compute_terrain_difficulty(ref_meta: dict, park_mask: np.ndarray) -> np.ndarray:
    """
    Computes Terrain Difficulty Index (0 - 100) based on:
    - Slope in degrees (classified using sustainable trail grade guidelines)
      * 0 - 2.86 deg (0-5%): optimal, minimal difficulty (0 - 20)
      * 2.86 - 5.71 deg (5-10%): moderate natural-surface trail (20 - 45)
      * 5.71 - 8.53 deg (10-15%): challenging / steeper (45 - 75)
      * >8.53 deg (>15%): severe trail constraint / high erosion risk (75 - 100)
    - Profile curvature (concave convergent slopes accelerate runoff)
    """
    print("\n--- Computing Terrain Difficulty Index (1m) ---")
    slope_path = TERRAIN_DIR / "Lester_Lorch_slope_deg_park.tif"
    prof_path = TERRAIN_DIR / "Lester_Lorch_profile_curvature_park.tif"
    
    with rasterio.open(slope_path) as src:
        slope = src.read(1)
        
    with rasterio.open(prof_path) as src:
        prof = src.read(1)
        
    # Standardize slope score (0 - 80 points)
    # Using non-linear penalty matching trail sustainability thresholds
    slope_score = np.zeros_like(slope, dtype=np.float32)
    slope_score[slope <= 2.86] = (slope[slope <= 2.86] / 2.86) * 20.0
    slope_score[(slope > 2.86) & (slope <= 5.71)] = 20.0 + ((slope[(slope > 2.86) & (slope <= 5.71)] - 2.86) / (5.71 - 2.86)) * 25.0
    slope_score[(slope > 5.71) & (slope <= 8.53)] = 45.0 + ((slope[(slope > 5.71) & (slope <= 8.53)] - 5.71) / (8.53 - 5.71)) * 30.0
    slope_score[slope > 8.53] = np.clip(75.0 + ((slope[slope > 8.53] - 8.53) / 10.0) * 25.0, 75.0, 100.0)
    
    # Profile curvature score (0 - 20 points): concave slopes (negative profile curvature in many GIS convs)
    # Converging slopes where runoff accelerates get an added difficulty penalty
    prof_clean = np.nan_to_num(prof, nan=0.0)
    prof_score = np.clip(-prof_clean * 5.0, 0.0, 20.0)
    
    terrain_difficulty = np.clip(slope_score * 0.85 + prof_score * 0.75, 0.0, 100.0)
    terrain_difficulty[~park_mask] = -9999.0
    
    out_tif = SUSCEPT_DIR / "Terrain_Difficulty_Index.tif"
    meta = ref_meta.copy()
    meta.update({"count": 1, "dtype": "float32", "nodata": -9999.0})
    with rasterio.open(out_tif, "w", **meta) as dst:
        dst.write(terrain_difficulty.astype(np.float32), 1)
        dst.set_band_description(1, "Terrain_Difficulty_Index_0_to_100")
        
    print(f"Saved Terrain Difficulty Index: {out_tif}")
    valid = terrain_difficulty[park_mask]
    print(f"  Mean: {np.mean(valid):.1f} | Median: {np.median(valid):.1f} | 95th Percentile: {np.percentile(valid, 95):.1f}")
    return terrain_difficulty

# ------------------------------------------------------------------------------
# 2. Potential Wetness & Drainage Susceptibility Index
# ------------------------------------------------------------------------------
def compute_potential_wetness_susceptibility(ref_meta: dict, park_mask: np.ndarray, boundary_utm: gpd.GeoDataFrame) -> np.ndarray:
    """
    Computes Potential Wetness & Drainage Susceptibility Index (0 - 100).
    CRITICAL METHODOLOGICAL REFINEMENT:
    Explicitly separated from the dry field observations!
    Derived from:
    1. Topographic Wetness Index (TWI) (35%)
    2. Log D8 Flow Accumulation (convergent overland drainage lines) (25%)
    3. Distance to Stream Channels / Concentrated Draws (20%)
    4. SSURGO Hydrologic Soil Group (Group D = high runoff/low infiltration) (20%)
    """
    print("\n--- Computing Potential Wetness & Drainage Susceptibility Index (1m) ---")
    twi_path = TERRAIN_DIR / "Lester_Lorch_twi_park.tif"
    flow_path = TERRAIN_DIR / "Lester_Lorch_flow_accum_cells_park.tif"
    soils_path = RAW_DATA_DIR / "Soils" / "Lester_Lorch_SSURGO.geojson"
    
    with rasterio.open(twi_path) as src:
        twi = src.read(1)
        
    with rasterio.open(flow_path) as src:
        flow = src.read(1)
        
    # 1. TWI normalized (0 - 100)
    # Realistic TWI range in park is ~4 to 16
    twi_clean = np.clip(twi, 4.0, 16.0)
    twi_score = ((twi_clean - 4.0) / (16.0 - 4.0)) * 100.0
    
    # 2. Flow Accumulation score (log-scaled)
    flow_pos = np.clip(flow, 1.0, 50000.0)
    log_flow = np.log10(flow_pos)
    flow_score = (log_flow / np.log10(50000.0)) * 100.0
    
    # 3. Drainage channel network proximity
    # Cells with flow_accumulation > 500 cells define concentrated drainage threads
    stream_mask = (flow >= 500)
    stream_dist = distance_transform_edt(~stream_mask) # distance in meters (1m resolution)
    # Proximity score: 100 at channel, decays to 0 at 30 meters
    channel_proximity_score = np.clip((1.0 - (stream_dist / 30.0)) * 100.0, 0.0, 100.0)
    
    # 4. SSURGO Hydrologic Soil Group Factor
    # Group D: 100 points (very slow infiltration, high runoff)
    # Group C: 60 points (slow infiltration, moderately high runoff)
    soils_gdf = gpd.read_file(soils_path).to_crs(CRS_ANALYSIS)
    
    shapes_hydgrp = []
    for _, row in soils_gdf.iterrows():
        val = 100.0 if row.get("hydgrp") == "D" else 60.0
        shapes_hydgrp.append((row.geometry, val))
        
    hydgrp_raster = rasterize(
        shapes_hydgrp,
        out_shape=(ref_meta["height"], ref_meta["width"]),
        transform=ref_meta["transform"],
        fill=60.0,
        dtype=np.float32
    )
    
    # Composite Potential Wetness Susceptibility
    wetness_susceptibility = (
        0.35 * twi_score +
        0.25 * flow_score +
        0.20 * channel_proximity_score +
        0.20 * hydgrp_raster
    )
    wetness_susceptibility = np.clip(wetness_susceptibility, 0.0, 100.0)
    wetness_susceptibility[~park_mask] = -9999.0
    
    out_tif = SUSCEPT_DIR / "Potential_Wetness_Susceptibility.tif"
    meta = ref_meta.copy()
    meta.update({"count": 1, "dtype": "float32", "nodata": -9999.0})
    with rasterio.open(out_tif, "w", **meta) as dst:
        dst.write(wetness_susceptibility.astype(np.float32), 1)
        dst.set_band_description(1, "Potential_Wetness_Susceptibility_0_to_100")
        
    print(f"Saved Potential Wetness Susceptibility: {out_tif}")
    valid = wetness_susceptibility[park_mask]
    print(f"  Mean: {np.mean(valid):.1f} | Median: {np.median(valid):.1f} | 95th Percentile: {np.percentile(valid, 95):.1f}")
    return wetness_susceptibility

# ------------------------------------------------------------------------------
# 3. Soil Tread Stability Index
# ------------------------------------------------------------------------------
def compute_soil_tread_stability(ref_meta: dict, park_mask: np.ndarray) -> np.ndarray:
    """
    Computes Soil Tread Degradation / Stability Index (0 - 100).
    Higher score = greater soil degradation / rutting / compaction vulnerability.
    Inputs:
    - SSURGO Soil Erodibility Factor (Kf: 0.20 - 0.28)
    - Surface Clay Total (30 - 45% clay, shrink-swell and slick when wet)
    - Slope interaction
    """
    print("\n--- Computing Soil Tread Stability Index (1m) ---")
    soils_path = RAW_DATA_DIR / "Soils" / "Lester_Lorch_SSURGO.geojson"
    slope_path = TERRAIN_DIR / "Lester_Lorch_slope_deg_park.tif"
    
    with rasterio.open(slope_path) as src:
        slope = src.read(1)
        
    soils_gdf = gpd.read_file(soils_path).to_crs(CRS_ANALYSIS)
    
    shapes_kf = []
    shapes_clay = []
    for _, row in soils_gdf.iterrows():
        kf_val = float(row.get("kffact", 0.24)) if pd.notnull(row.get("kffact")) else 0.24
        clay_val = float(row.get("claytotal_r", 35.0)) if pd.notnull(row.get("claytotal_r")) else 35.0
        shapes_kf.append((row.geometry, kf_val))
        shapes_clay.append((row.geometry, clay_val))
        
    kf_raster = rasterize(shapes_kf, out_shape=(ref_meta["height"], ref_meta["width"]), transform=ref_meta["transform"], fill=0.24, dtype=np.float32)
    clay_raster = rasterize(shapes_clay, out_shape=(ref_meta["height"], ref_meta["width"]), transform=ref_meta["transform"], fill=35.0, dtype=np.float32)
    
    # Kf normalized (0.20 -> 0, 0.28 -> 100)
    kf_score = np.clip((kf_raster - 0.20) / (0.28 - 0.20) * 100.0, 0.0, 100.0)
    
    # Clay normalized (30% -> 30, 45% -> 100)
    clay_score = np.clip((clay_raster - 30.0) / (45.0 - 30.0) * 70.0 + 30.0, 30.0, 100.0)
    
    # Combined soil vulnerability
    soil_vulnerability = (0.50 * kf_score + 0.50 * clay_score)
    # Slight slope interaction
    soil_vulnerability = soil_vulnerability * (1.0 + 0.02 * np.clip(slope, 0.0, 15.0))
    soil_vulnerability = np.clip(soil_vulnerability, 0.0, 100.0)
    soil_vulnerability[~park_mask] = -9999.0
    
    out_tif = SUSCEPT_DIR / "Soil_Tread_Stability_Index.tif"
    meta = ref_meta.copy()
    meta.update({"count": 1, "dtype": "float32", "nodata": -9999.0})
    with rasterio.open(out_tif, "w", **meta) as dst:
        dst.write(soil_vulnerability.astype(np.float32), 1)
        dst.set_band_description(1, "Soil_Tread_Vulnerability_0_to_100")
        
    print(f"Saved Soil Tread Stability Index: {out_tif}")
    return soil_vulnerability

# ------------------------------------------------------------------------------
# 4. Vegetation / Obstruction Index
# ------------------------------------------------------------------------------
def compute_vegetation_obstruction(ref_meta: dict, park_mask: np.ndarray) -> np.ndarray:
    """
    Computes Vegetation & Physical Obstruction Index (0 - 100) from NAIP 0.6m NDVI.
    High NDVI & high canopy density = dense thicket/brush requiring clearing.
    Moderate NDVI = open hardwood canopy. Low NDVI = open grassland / existing path.
    """
    print("\n--- Computing Vegetation Obstruction Index (1m) ---")
    naip_path = RAW_DATA_DIR / "Imagery" / "Lester_Lorch_NAIP_2022_06m.tif"
    
    # Resample NAIP Red and NIR to reference 1m grid
    red_1m = np.zeros((ref_meta["height"], ref_meta["width"]), dtype=np.float32)
    nir_1m = np.zeros((ref_meta["height"], ref_meta["width"]), dtype=np.float32)
    
    with rasterio.open(naip_path) as src_naip:
        reproject(rasterio.band(src_naip, 1), red_1m, src_transform=src_naip.transform, src_crs=src_naip.crs, dst_transform=ref_meta["transform"], dst_crs=ref_meta["crs"], resampling=Resampling.bilinear)
        reproject(rasterio.band(src_naip, 4), nir_1m, src_transform=src_naip.transform, src_crs=src_naip.crs, dst_transform=ref_meta["transform"], dst_crs=ref_meta["crs"], resampling=Resampling.bilinear)
        
    denom = nir_1m + red_1m
    denom[denom == 0] = 1e-5
    ndvi = np.clip((nir_1m - red_1m) / denom, -1.0, 1.0)
    
    # Obstruction score:
    # Prairie / grass (NDVI 0.1 - 0.3): low obstruction (10 - 25)
    # Open woodland (NDVI 0.3 - 0.5): moderate obstruction (25 - 55)
    # Dense brush / thickets (NDVI > 0.55): high clearing obstruction (55 - 90)
    veg_score = np.clip(((ndvi - 0.1) / (0.65 - 0.1)) * 80.0 + 10.0, 10.0, 95.0)
    veg_score[~park_mask] = -9999.0
    
    out_tif = SUSCEPT_DIR / "Vegetation_Obstruction_Index.tif"
    meta = ref_meta.copy()
    meta.update({"count": 1, "dtype": "float32", "nodata": -9999.0})
    with rasterio.open(out_tif, "w", **meta) as dst:
        dst.write(veg_score.astype(np.float32), 1)
        dst.set_band_description(1, "Vegetation_Obstruction_Index_0_to_100")
        
    print(f"Saved Vegetation Obstruction Index: {out_tif}")
    return veg_score

# ------------------------------------------------------------------------------
# 5. Recreation & Planning Constraints
# ------------------------------------------------------------------------------
def compute_social_and_boundary_constraints(ref_meta: dict, park_mask: np.ndarray, boundary_utm: gpd.GeoDataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes:
    1. Disc-golf avoidance penalty buffer (using the 16 observed disc-golf paths and course geography)
    2. Hard exclusion mask:
       - Exterior preserve boundary (outside 82 acres) = INF cost
       - Permanent pond open water = INF cost
       - CRITICAL: SOUTHEAST IS NOT EXCLUDED! Accessible public preserve land.
    """
    print("\n--- Computing Social & Planning Constraints (1m) ---")
    field_obs_path = DATA_DIR / "Field_Survey" / "Lester_Lorch_57_Observations_Harmonized.geojson"
    soils_path = RAW_DATA_DIR / "Soils" / "Lester_Lorch_SSURGO.geojson"
    
    height, width = ref_meta["height"], ref_meta["width"]
    transform = ref_meta["transform"]
    
    # 1. Disc-Golf Fairway Avoidance Zone
    gdf_obs = gpd.read_file(field_obs_path).to_crs(CRS_ANALYSIS)
    dg_points = gdf_obs[gdf_obs["Existing_Route_Type"].astype(str).str.contains("disc", case=False, na=False)]
    print(f"Found {len(dg_points)} field-verified disc golf travel points")
    
    # Buffer disc-golf points by 25m to represent active fairway conflict zone
    dg_buffer = dg_points.geometry.buffer(25.0).union_all()
    
    dg_raster = rasterize(
        [(dg_buffer, 50.0)], # 50 point soft penalty
        out_shape=(height, width),
        transform=transform,
        fill=0.0,
        dtype=np.float32
    )
    # Smooth disc-golf penalty edges
    dg_raster_smooth = gaussian_filter(dg_raster, sigma=3.0)
    
    # 2. Hard Exclusion Mask
    # Pond polygon (SSURGO musym = 'W')
    soils_gdf = gpd.read_file(soils_path).to_crs(CRS_ANALYSIS)
    pond_geom = soils_gdf[soils_gdf["musym"] == "W"].geometry.union_all()
    
    hard_exclusion = np.zeros((height, width), dtype=bool)
    # Outside park is excluded
    hard_exclusion[~park_mask] = True
    
    # Pond is excluded
    if not pond_geom.is_empty:
        pond_mask = geometry_mask([pond_geom], transform=transform, invert=True, out_shape=(height, width))
        hard_exclusion[pond_mask] = True
        print("Pond open water masked as hard exclusion")
        
    print(f"Hard exclusion mask ready (Southeast is fully retained as accessible parkland)")
    return dg_raster_smooth, hard_exclusion

# ------------------------------------------------------------------------------
# 6. Composite Trail Planning Cost Surface
# ------------------------------------------------------------------------------
def build_composite_cost_surface():
    """
    Synthesizes the physical indices and social constraints into the
    Composite Trail Planning Cost Surface at 1-meter resolution.
    Cost = w_terrain * Terrain + w_wetness * Wetness + w_soil * Soil + w_veg * Veg + DiscGolf_Penalty
    Locations outside park or in open pond have infinite cost.
    """
    print("\n" + "="*70)
    print("STEP: Synthesizing Composite Trail Planning Cost Surface (1m)")
    print("="*70)
    
    # Reference grid
    elev_path = TERRAIN_DIR / "Lester_Lorch_elevation_conditioned_park.tif"
    with rasterio.open(elev_path) as src:
        ref_meta = src.meta.copy()
        elev = src.read(1)
        
    gdf_boundary = gpd.read_file(PARK_BOUNDARY_GEOJSON).to_crs(CRS_ANALYSIS)
    park_mask = geometry_mask([gdf_boundary.geometry.iloc[0]], transform=ref_meta["transform"], invert=True, out_shape=(ref_meta["height"], ref_meta["width"]))
    
    # Compute component surfaces
    terrain_diff = compute_terrain_difficulty(ref_meta, park_mask)
    wetness_susc = compute_potential_wetness_susceptibility(ref_meta, park_mask, gdf_boundary)
    soil_stab = compute_soil_tread_stability(ref_meta, park_mask)
    veg_obstr = compute_vegetation_obstruction(ref_meta, park_mask)
    dg_penalty, hard_mask = compute_social_and_boundary_constraints(ref_meta, park_mask, gdf_boundary)
    
    # Balanced Planning Weights
    # Terrain (35%), Wetness Susceptibility (25%), Soil Tread (20%), Vegetation (20%)
    cost_base = (
        0.35 * terrain_diff +
        0.25 * wetness_susc +
        0.20 * soil_stab +
        0.20 * veg_obstr +
        dg_penalty
    )
    
    # Scale to base travel cost (e.g. 1.0 to 10.0 per meter)
    cost_surface = 1.0 + (cost_base / 100.0) * 8.0
    
    # Apply hard exclusions
    cost_surface[hard_mask] = 1e8 # Infinite / impassable cost
    
    out_cost_tif = SUSCEPT_DIR / "Composite_Trail_Cost_Surface.tif"
    meta = ref_meta.copy()
    meta.update({"count": 1, "dtype": "float32", "nodata": 1e8})
    with rasterio.open(out_cost_tif, "w", **meta) as dst:
        dst.write(cost_surface.astype(np.float32), 1)
        dst.set_band_description(1, "Trail_Planning_Cost_Surface_1m")
        
    print(f"\nSaved Composite Trail Planning Cost Surface: {out_cost_tif}")
    valid = cost_surface[park_mask & ~hard_mask]
    print(f"  Valid pixel cost range: {valid.min():.2f} to {valid.max():.2f} (Mean: {valid.mean():.2f})")
    return out_cost_tif

if __name__ == "__main__":
    build_composite_cost_surface()
