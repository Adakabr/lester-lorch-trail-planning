"""
AI4ESS - Data Acquisition & Preprocessing Pipeline for Lester Lorch Park
Automated data downloader for:
1. Preserve Boundary & Parcels (82 Acres, Dallas County baseline)
2. USGS 3DEP 1-Meter Bare-Earth LiDAR DEM (via Cloud-Optimized GeoTIFF streaming)
3. USDA NRCS SSURGO Soils (via Soil Data Access spatial SQL query)
4. USDA NAIP High-Resolution 0.6m 4-band Imagery (via Planetary Computer STAC)
5. OpenStreetMap Park Infrastructure & Access Points (via Overpass API)
"""

import sys
import json
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Dict, Any, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import box, shape, mapping, Point, LineString, Polygon
from pyproj import Transformer
import rasterio
from rasterio.windows import from_bounds

from config import (
    PROJECT_ROOT, DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    ELEVATION_DIR, SOILS_DIR, IMAGERY_DIR, OSM_DIR,
    CRS_ANALYSIS, CRS_LOCAL, CRS_WGS84,
    LESTER_LORCH_PARCEL_ACCOUNTS, PARK_PARCELS_SHP,
    PARK_BOUNDARY_GEOJSON, PARK_PARCELS_GEOJSON, PARK_BUFFER_GEOJSON,
    BBOX_WGS84, BBOX_BUFFER_WGS84, CENTROID_WGS84,
    USGS_3DEP_1M_COG_URL, USDA_SDA_POST_URL, OVERPASS_API_URL,
    PLANETARY_COMPUTER_STAC_URL
)

# ------------------------------------------------------------------------------
# 1. Process Preserve Boundary & Parcels
# ------------------------------------------------------------------------------
def process_park_boundary() -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Extracts the 3 contiguous Lester Lorch parcels from Park_Parcels.shp,
    dissolves them into the unified 82-acre preserve boundary, and generates
    a 500-meter hydrological buffer in UTM Zone 14N (EPSG:26914).
    """
    print("\n" + "="*70)
    print("STEP 1: Processing Lester Lorch Park Boundary")
    print("="*70)
    
    if not PARK_PARCELS_SHP.exists():
        raise FileNotFoundError(f"Source parcel shapefile not found at: {PARK_PARCELS_SHP}")
        
    gdf = gpd.read_file(PARK_PARCELS_SHP)
    print(f"Loaded {len(gdf)} total parcels from source shapefile (CRS: {gdf.crs})")
    
    # Filter by account numbers
    parcels = gdf[gdf["Acct"].isin(LESTER_LORCH_PARCEL_ACCOUNTS)].copy()
    if len(parcels) == 0:
        print("Warning: Matching by account number failed, attempting preserve name search...")
        parcels = gdf[gdf["Preserve"].astype(str).str.contains("Lester", case=False, na=False)].copy()
        
    print(f"Found {len(parcels)} preserve parcels:")
    for idx, row in parcels.iterrows():
        print(f"  - Account: {row.get('Acct')} | Area: {row.get('RecAcs', 'N/A')} | Owner: {row.get('Owner')}")
        
    # Standardize attributes
    parcels["Preserve_Name"] = "Lester Lorch Park"
    parcels["Managing_Agency"] = "City of Cedar Hill"
    parcels["Owning_Entity"] = "Dallas County"
    
    # Reproject to WGS84 for GeoJSON export
    parcels_wgs84 = parcels.to_crs(CRS_WGS84)
    parcels_wgs84.to_file(PARK_PARCELS_GEOJSON, driver="GeoJSON")
    print(f"Saved parcel features to: {PARK_PARCELS_GEOJSON}")
    
    # Dissolve to single unified boundary
    boundary_geom = parcels.union_all()
    boundary_gdf = gpd.GeoDataFrame(
        [{"Preserve": "Lester Lorch Park", "Recorded_Acres": 82.0, "Source": "Dallas County Open Space Plan"}],
        geometry=[boundary_geom],
        crs=gdf.crs
    )
    
    # Calculate GIS acreage in native CRS (EPSG:2276, sq ft / 43560)
    gis_acres = boundary_geom.area / 43560.0
    boundary_gdf["GIS_Acres"] = round(gis_acres, 2)
    print(f"Unified boundary dissolved: {gis_acres:.2f} GIS acres (Official: 82.00 AC)")
    
    # Reproject boundary to WGS84
    boundary_wgs84 = boundary_gdf.to_crs(CRS_WGS84)
    boundary_wgs84.to_file(PARK_BOUNDARY_GEOJSON, driver="GeoJSON")
    print(f"Saved unified boundary to: {PARK_BOUNDARY_GEOJSON}")
    
    # Create 500m hydrological buffer in UTM Zone 14N (EPSG:26914)
    boundary_utm = boundary_gdf.to_crs(CRS_ANALYSIS)
    buffer_geom = boundary_utm.geometry.iloc[0].buffer(500.0)
    buffer_gdf = gpd.GeoDataFrame(
        [{"Preserve": "Lester Lorch Park", "Buffer_m": 500.0}],
        geometry=[buffer_geom],
        crs=CRS_ANALYSIS
    )
    buffer_wgs84 = buffer_gdf.to_crs(CRS_WGS84)
    buffer_wgs84.to_file(PARK_BUFFER_GEOJSON, driver="GeoJSON")
    print(f"Saved 500m watershed buffer to: {PARK_BUFFER_GEOJSON}")
    
    return parcels_wgs84, boundary_wgs84, buffer_wgs84

# ------------------------------------------------------------------------------
# 2. Download USGS 3DEP 1-Meter Bare-Earth LiDAR DEM
# ------------------------------------------------------------------------------
def download_usgs_3dep_dem(buffer_m: float = 500.0) -> Path:
    """
    Window-crops the 1-meter USGS 3DEP bare-earth DEM from AWS S3 COG
    directly covering the Lester Lorch Park boundary + buffer.
    Saves a clean GeoTIFF in EPSG:26914 (UTM Zone 14N).
    """
    print("\n" + "="*70)
    print("STEP 2: Downloading USGS 3DEP 1-Meter Bare-Earth LiDAR DEM")
    print("="*70)
    output_dem = ELEVATION_DIR / "Lester_Lorch_DEM_1m.tif"
    
    # Load boundary in UTM 14N
    if PARK_BOUNDARY_GEOJSON.exists():
        boundary_gdf = gpd.read_file(PARK_BOUNDARY_GEOJSON).to_crs(CRS_ANALYSIS)
        buffer_geom = boundary_gdf.geometry.iloc[0].buffer(buffer_m)
        minx, miny, maxx, maxy = buffer_geom.bounds
    else:
        transformer = Transformer.from_crs(CRS_WGS84, CRS_ANALYSIS, always_xy=True)
        minx, miny = transformer.transform(BBOX_BUFFER_WGS84["minx"], BBOX_BUFFER_WGS84["miny"])
        maxx, maxy = transformer.transform(BBOX_BUFFER_WGS84["maxx"], BBOX_BUFFER_WGS84["maxy"])
        
    print(f"Target bounds (EPSG:26914, buffer={buffer_m}m):")
    print(f"  X: [{minx:.1f}, {maxx:.1f}] | Y: [{miny:.1f}, {maxy:.1f}]")
    print(f"Connecting to Cloud-Optimized GeoTIFF at: {USGS_3DEP_1M_COG_URL}")
    
    with rasterio.open(USGS_3DEP_1M_COG_URL) as src:
        print(f"Source DEM properties:")
        print(f"  CRS: {src.crs} | Native Resolution: {src.res} m")
        print(f"  Source Dimensions: {src.width} x {src.height} cells")
        
        # Calculate pixel window for our buffered bounds
        window = from_bounds(minx, miny, maxx, maxy, src.transform)
        window = window.round_offsets().round_lengths()
        
        data = src.read(1, window=window)
        win_transform = src.window_transform(window)
        
        # Handle nodata
        nodata_val = src.nodata if src.nodata is not None else -9999.0
        valid_mask = (data != nodata_val) & (data > -100) & (data < 10000)
        
        valid_elev = data[valid_mask]
        print(f"Cropped Elevation Stats:")
        print(f"  Shape: {data.shape} ({data.shape[0]} rows x {data.shape[1]} cols)")
        print(f"  Min Elevation: {valid_elev.min():.2f} m ({valid_elev.min()*3.28084:.1f} ft)")
        print(f"  Max Elevation: {valid_elev.max():.2f} m ({valid_elev.max()*3.28084:.1f} ft)")
        print(f"  Elevation Relief: {valid_elev.max() - valid_elev.min():.2f} m")
        
        meta = src.meta.copy()
        meta.update({
            "driver": "GTiff",
            "height": data.shape[0],
            "width": data.shape[1],
            "transform": win_transform,
            "crs": src.crs,
            "nodata": -9999.0,
            "compress": "lzw"
        })
        
        with rasterio.open(output_dem, "w", **meta) as dst:
            dst.write(data.astype(np.float32), 1)
            
    print(f"Saved 1-meter DEM to: {output_dem} ({output_dem.stat().st_size / (1024*1024):.2f} MB)")
    return output_dem

# ------------------------------------------------------------------------------
# 3. Download USDA NRCS SSURGO Soils Database
# ------------------------------------------------------------------------------
def download_ssurgo_soils() -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """
    Queries USDA Soil Data Access (SDA) REST API for soil map units,
    component names, drainage class, hydric rating, K-factor (erodibility),
    and clay total. Saves GeoJSON and tabular CSV.
    """
    print("\n" + "="*70)
    print("STEP 3: Querying USDA NRCS SSURGO Soils via Soil Data Access (SDA)")
    print("="*70)
    output_geojson = SOILS_DIR / "Lester_Lorch_SSURGO.geojson"
    output_csv = SOILS_DIR / "Lester_Lorch_SSURGO_Summary.csv"
    
    # Query spatial polygons within buffered study area
    wkt_bbox = (
        f"POLYGON(({BBOX_BUFFER_WGS84['minx']} {BBOX_BUFFER_WGS84['miny']}, "
        f"{BBOX_BUFFER_WGS84['maxx']} {BBOX_BUFFER_WGS84['miny']}, "
        f"{BBOX_BUFFER_WGS84['maxx']} {BBOX_BUFFER_WGS84['maxy']}, "
        f"{BBOX_BUFFER_WGS84['minx']} {BBOX_BUFFER_WGS84['maxy']}, "
        f"{BBOX_BUFFER_WGS84['minx']} {BBOX_BUFFER_WGS84['miny']}))"
    )
    
    spatial_sql = f"""
    SELECT 
        P.mupolygonkey, P.mukey, M.musym, M.muname,
        P.mupolygongeo.STAsText() as geom_wkt
    FROM mupolygon P
    INNER JOIN mapunit M ON P.mukey = M.mukey
    WHERE P.mupolygongeo.STIntersects(geometry::STGeomFromText('{wkt_bbox}', 4326)) = 1
    """
    
    data_enc = urllib.parse.urlencode({"query": spatial_sql, "format": "JSON"}).encode("utf-8")
    req = urllib.request.Request(USDA_SDA_POST_URL, data=data_enc, headers={"User-Agent": "AI4ESS_LesterLorch/1.0"})
    
    with urllib.request.urlopen(req, timeout=45) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        
    raw_polys = res.get("Table", [])
    print(f"Retrieved {len(raw_polys)} soil polygon records from SDA")
    
    geoms = []
    poly_records = []
    for r in raw_polys:
        mupolygonkey, mukey, musym, muname, geom_str = r[0], r[1], r[2], r[3], r[4]
        try:
            g = wkt.loads(geom_str)
            geoms.append(g)
            poly_records.append({
                "mupolygonkey": str(mupolygonkey),
                "mukey": str(mukey),
                "musym": str(musym),
                "muname": str(muname)
            })
        except Exception as e:
            continue
            
    gdf_polys = gpd.GeoDataFrame(poly_records, geometry=geoms, crs=CRS_WGS84)
    
    # Query tabular component & horizon attributes for these mukeys
    unique_mukeys = list(set([str(r["mukey"]) for r in poly_records]))
    mukey_list_str = ",".join([f"'{k}'" for k in unique_mukeys])
    
    tabular_sql = f"""
    SELECT 
        c.mukey, c.compname, c.comppct_r, c.drainagecl, c.hydgrp,
        ch.kffact, ch.claytotal_r, c.hydricrating
    FROM component c
    LEFT JOIN chorizon ch ON c.cokey = ch.cokey AND ch.hzdept_r = 0
    WHERE c.mukey IN ({mukey_list_str}) AND c.majcompflag = 'Yes'
    """
    
    tab_data_enc = urllib.parse.urlencode({"query": tabular_sql, "format": "JSON"}).encode("utf-8")
    tab_req = urllib.request.Request(USDA_SDA_POST_URL, data=tab_data_enc, headers={"User-Agent": "AI4ESS_LesterLorch/1.0"})
    
    with urllib.request.urlopen(tab_req, timeout=45) as tab_resp:
        tab_res = json.loads(tab_resp.read().decode("utf-8"))
        
    tab_rows = tab_res.get("Table", [])
    df_comp = pd.DataFrame(tab_rows, columns=[
        "mukey", "compname", "comppct_r", "drainagecl", "hydgrp",
        "kffact", "claytotal_r", "hydricrating"
    ])
    
    # Convert numeric fields
    df_comp["mukey"] = df_comp["mukey"].astype(str)
    df_comp["kffact"] = pd.to_numeric(df_comp["kffact"], errors="coerce")
    df_comp["claytotal_r"] = pd.to_numeric(df_comp["claytotal_r"], errors="coerce")
    df_comp["comppct_r"] = pd.to_numeric(df_comp["comppct_r"], errors="coerce")
    
    # Take primary major component for each mukey
    df_comp_primary = df_comp.sort_values(by=["mukey", "comppct_r"], ascending=[True, False]).drop_duplicates(subset=["mukey"])
    
    # Merge with spatial polygons
    gdf_soils = gdf_polys.merge(df_comp_primary, on="mukey", how="left")
    
    # Save files
    gdf_soils.to_file(output_geojson, driver="GeoJSON")
    df_comp.to_csv(output_csv, index=False)
    
    print(f"Saved SSURGO GeoJSON to: {output_geojson}")
    print(f"Saved SSURGO Tabular Summary to: {output_csv}")
    
    # Summary of unique soil units present
    print("\nSoil Map Units in Lester Lorch Study Area:")
    summary_cols = ["musym", "muname", "compname", "drainagecl", "hydgrp", "kffact", "claytotal_r"]
    unique_units = gdf_soils[summary_cols].drop_duplicates()
    for _, row in unique_units.iterrows():
        print(f"  - [{row['musym']}] {row['muname']}: {row['compname']} | Drain: {row['drainagecl']} | Hydric Grp: {row['hydgrp']} | K-factor: {row['kffact']} | Clay: {row['claytotal_r']}%")
        
    return gdf_soils, unique_units

# ------------------------------------------------------------------------------
# 4. Download USDA NAIP High-Resolution Imagery (0.6m, 4-band)
# ------------------------------------------------------------------------------
def download_naip_imagery() -> Path:
    """
    Downloads and window-crops 0.6m 4-band (Red, Green, Blue, NIR)
    USDA NAIP aerial imagery from Microsoft Planetary Computer COG.
    """
    print("\n" + "="*70)
    print("STEP 4: Downloading USDA NAIP 0.6-Meter Aerial Imagery (2022)")
    print("="*70)
    output_naip = IMAGERY_DIR / "Lester_Lorch_NAIP_2022_06m.tif"
    
    # Search Planetary Computer STAC
    payload = {
        "collections": ["naip"],
        "bbox": [BBOX_BUFFER_WGS84["minx"], BBOX_BUFFER_WGS84["miny"],
                 BBOX_BUFFER_WGS84["maxx"], BBOX_BUFFER_WGS84["maxy"]],
        "limit": 10
    }
    
    req = urllib.request.Request(
        PLANETARY_COMPUTER_STAC_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "AI4ESS_LesterLorch/1.0"}
    )
    
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        
    scenes = res.get("features", [])
    target_scene = None
    for s in scenes:
        if "2022" in s.get("id", "") and "sw" in s.get("id", ""):
            target_scene = s
            break
    if target_scene is None and len(scenes) > 0:
        target_scene = scenes[0]
        
    print(f"Selected NAIP Scene: {target_scene['id']}")
    print(f"  Acquisition Date: {target_scene['properties'].get('datetime')}")
    print(f"  Ground Sample Distance: {target_scene['properties'].get('gsd')} m")
    
    raw_cog_url = target_scene["assets"]["image"]["href"]
    
    # Request SAS signed URL from Planetary Computer
    sign_url = f"https://planetarycomputer.microsoft.com/api/sas/v1/sign?href={urllib.parse.quote(raw_cog_url)}"
    sign_req = urllib.request.Request(sign_url, headers={"User-Agent": "AI4ESS_LesterLorch/1.0"})
    try:
        with urllib.request.urlopen(sign_req, timeout=20) as s_resp:
            s_data = json.loads(s_resp.read().decode("utf-8"))
            signed_url = s_data.get("href", raw_cog_url)
    except Exception as e:
        print(f"Planetary Computer signing fallback: {e}")
        signed_url = raw_cog_url
        
    print(f"Streaming from COG...")
    
    with rasterio.open(signed_url) as src:
        print(f"Source NAIP properties: CRS: {src.crs} | Bands: {src.count} | Res: {src.res}")
        
        # Transform buffered bbox to NAIP CRS
        t = Transformer.from_crs(CRS_WGS84, src.crs, always_xy=True)
        minx, miny = t.transform(BBOX_BUFFER_WGS84["minx"], BBOX_BUFFER_WGS84["miny"])
        maxx, maxy = t.transform(BBOX_BUFFER_WGS84["maxx"], BBOX_BUFFER_WGS84["maxy"])
        
        window = from_bounds(minx, miny, maxx, maxy, src.transform)
        window = window.round_offsets().round_lengths()
        
        # Read all 4 bands: 1=Red, 2=Green, 3=Blue, 4=NIR
        data = src.read(window=window)
        win_transform = src.window_transform(window)
        
        meta = src.meta.copy()
        meta.update({
            "driver": "GTiff",
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": win_transform,
            "compress": "lzw"
        })
        
        with rasterio.open(output_naip, "w", **meta) as dst:
            dst.write(data)
            
    print(f"Saved 4-band NAIP imagery to: {output_naip} ({output_naip.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Image shape: {data.shape} (Bands: {data.shape[0]}, Rows: {data.shape[1]}, Cols: {data.shape[2]})")
    return output_naip

# ------------------------------------------------------------------------------
# 5. Download OpenStreetMap Park Features & Access Points
# ------------------------------------------------------------------------------
def download_osm_features() -> gpd.GeoDataFrame:
    """
    Queries OpenStreetMap Overpass API for roads, tracks, paths,
    gates, and structures around Lester Lorch Park. Saves GeoJSON.
    """
    print("\n" + "="*70)
    print("STEP 5: Downloading OpenStreetMap Park Features & Access")
    print("="*70)
    output_geojson = OSM_DIR / "Lester_Lorch_OSM_Features.geojson"
    
    bbox_str = f"{BBOX_BUFFER_WGS84['miny']},{BBOX_BUFFER_WGS84['minx']},{BBOX_BUFFER_WGS84['maxy']},{BBOX_BUFFER_WGS84['maxx']}"
    query = f"""
    [out:json][timeout:30];
    (
      node({bbox_str});
      way({bbox_str});
      relation({bbox_str});
    );
    out body;
    >;
    out skel qt;
    """
    
    data_enc = urllib.parse.urlencode({"data": query}).encode("utf-8")
    req = urllib.request.Request(OVERPASS_API_URL, data=data_enc, headers={"User-Agent": "AI4ESS_LesterLorch/1.0"})
    
    with urllib.request.urlopen(req, timeout=45) as resp:
        osm_data = json.loads(resp.read().decode("utf-8"))
        
    elements = osm_data.get("elements", [])
    print(f"Retrieved {len(elements)} OSM elements")
    
    # Build node coordinate lookup
    nodes = {el["id"]: (el["lon"], el["lat"]) for el in elements if el["type"] == "node"}
    
    features = []
    for el in elements:
        tags = el.get("tags", {})
        if not tags:
            continue
            
        el_type = el["type"]
        geom = None
        
        if el_type == "node":
            geom = Point(el["lon"], el["lat"])
        elif el_type == "way":
            way_nodes = el.get("nodes", [])
            coords = [nodes[n] for n in way_nodes if n in nodes]
            if len(coords) >= 2:
                if coords[0] == coords[-1] and ("building" in tags or "area" in tags or "leisure" in tags):
                    geom = Polygon(coords)
                else:
                    geom = LineString(coords)
                    
        if geom is not None:
            features.append({
                "osm_id": str(el["id"]),
                "osm_type": el_type,
                "name": str(tags.get("name", "")),
                "highway": str(tags.get("highway", "")),
                "barrier": str(tags.get("barrier", "")),
                "surface": str(tags.get("surface", "")),
                "access": str(tags.get("access", "")),
                "building": str(tags.get("building", "")),
                "all_tags": json.dumps(tags),
                "geometry": geom
            })
            
    gdf_osm = gpd.GeoDataFrame(features, crs=CRS_WGS84)
    gdf_osm.to_file(output_geojson, driver="GeoJSON")
    print(f"Saved {len(gdf_osm)} tagged OSM features to: {output_geojson}")
    
    # Print key infrastructure features
    print("Key Infrastructure Features Identified:")
    for _, row in gdf_osm[gdf_osm["name"] != ""].iterrows():
        print(f"  - {row['name']} ({row['highway'] or row['barrier'] or row['osm_type']})")
        
    return gdf_osm

# ------------------------------------------------------------------------------
# 6. Generate Data Inventory & Metadata Dictionary
# ------------------------------------------------------------------------------
def generate_data_inventory() -> pd.DataFrame:
    """
    Generates a structured Data Inventory table and Markdown document
    matching Phase 1 of the Project Proposal and Data Access Directory.
    """
    print("\n" + "="*70)
    print("STEP 6: Generating Phase 1 Data Inventory & Metadata Dictionary")
    print("="*70)
    
    inventory = [
        {
            "Dataset": "Lester Lorch Preserve Boundary & Parcels",
            "Role": "Core Baseline",
            "Source": "Dallas County Open Space Plan & DCAD Parcels",
            "Survey_Date": "2024 / Fall 2026 Verification",
            "Native_Resolution": "Survey-level parcels (82.00 AC)",
            "Native_CRS": "EPSG:2276 (State Plane Feet)",
            "Projected_CRS": "EPSG:26914 (UTM 14N) / EPSG:4326",
            "File_Format": "GeoJSON / Shapefile",
            "Local_Path": "Data/Processed/Lester_Lorch_Boundary.geojson"
        },
        {
            "Dataset": "USGS 3DEP Bare-Earth LiDAR DEM",
            "Role": "Core Environmental",
            "Source": "USGS 3DEP / TX_Pecos_Dallas_2018_D19",
            "Survey_Date": "2018 (Published 2021-11)",
            "Native_Resolution": "1.0 meter",
            "Native_CRS": "EPSG:26914 (UTM Zone 14N)",
            "Projected_CRS": "EPSG:26914 (UTM Zone 14N)",
            "File_Format": "GeoTIFF (Float32)",
            "Local_Path": "Data/Raw/Elevation/Lester_Lorch_DEM_1m.tif"
        },
        {
            "Dataset": "USDA NRCS SSURGO Soils",
            "Role": "Core Environmental",
            "Source": "USDA Soil Data Access (SDA) REST API",
            "Survey_Date": "Current Fiscal Year (SSURGO 2024/2026)",
            "Native_Resolution": "1:24,000 Map Units",
            "Native_CRS": "EPSG:4326 (WGS84)",
            "Projected_CRS": "EPSG:26914 (UTM Zone 14N) / EPSG:4326",
            "File_Format": "GeoJSON & CSV",
            "Local_Path": "Data/Raw/Soils/Lester_Lorch_SSURGO.geojson"
        },
        {
            "Dataset": "USDA NAIP Aerial Orthoimagery",
            "Role": "Core Context & Land Cover",
            "Source": "USDA FPAC / MS Planetary Computer STAC",
            "Survey_Date": "2022-07-04",
            "Native_Resolution": "0.6 meter (4-band: RGB + NIR)",
            "Native_CRS": "EPSG:26914 (UTM Zone 14N)",
            "Projected_CRS": "EPSG:26914 (UTM Zone 14N)",
            "File_Format": "GeoTIFF (Byte, 4-band)",
            "Local_Path": "Data/Raw/Imagery/Lester_Lorch_NAIP_2022_06m.tif"
        },
        {
            "Dataset": "OpenStreetMap Infrastructure",
            "Role": "Core Planning Constraints",
            "Source": "OpenStreetMap Overpass API",
            "Survey_Date": "Current (Fall 2026)",
            "Native_Resolution": "Vector Points, Lines, Polygons",
            "Native_CRS": "EPSG:4326 (WGS84)",
            "Projected_CRS": "EPSG:4326 / EPSG:26914",
            "File_Format": "GeoJSON",
            "Local_Path": "Data/Raw/OSM/Lester_Lorch_OSM_Features.geojson"
        }
    ]
    
    df = pd.DataFrame(inventory)
    csv_path = DATA_DIR / "Data_Inventory.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved Data Inventory CSV to: {csv_path}")
    
    md_path = DATA_DIR / "Data_Inventory.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Lester Lorch Park - Phase 1 Geospatial Data Inventory & Access Directory\n\n")
        f.write("**Project**: AI-Assisted Sustainable Trail Suitability and Connectivity Planning  \n")
        f.write("**Study Area**: Lester Lorch Park, Cedar Hill, Dallas County, TX (82 Acres)  \n")
        f.write("**Course**: GISC 3342.001 / GISC 6379.001 - AI for Environmental Social Science (AI4ESS)  \n\n")
        # Format table as markdown manually
        headers = list(df.columns)
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for _, r in df.iterrows():
            f.write("| " + " | ".join([str(r[h]) for h in headers]) + " |\n")
        f.write("\n\n### CRS Harmonization Note\n")
        f.write("- **Primary Analytical Processing**: All raster operations (DEM hydro-conditioning, slope, curvature, flow accumulation, TWI, and least-cost path modeling) use **EPSG:26914 (NAD83 UTM Zone 14N, meters)** for exact metric spatial calculations.\n")
        f.write("- **Administrative Reporting**: Parcel and trail deliverables are exported to **EPSG:2276 (Texas State Plane North Central, US Feet)** for compatibility with Dallas County and City of Cedar Hill GIS systems.\n")
        f.write("- **Interactive Web Display**: GeoJSON files and Leaflet/Folium web layers are standardized in **EPSG:4326 (WGS84)**.\n")
        
    print(f"Saved Data Inventory Markdown to: {md_path}")
    return df

# ------------------------------------------------------------------------------
# 7. Main Execution Function
# ------------------------------------------------------------------------------
def run_all():
    print("="*70)
    print("STARTING AI4ESS DATA ACQUISITION PIPELINE")
    print(f"Target Preserve: Lester Lorch Park, Cedar Hill, TX")
    print(f"Project Root: {PROJECT_ROOT}")
    print("="*70)
    
    # 1. Boundary & Parcels
    parcels_gdf, boundary_gdf, buffer_gdf = process_park_boundary()
    
    # 2. 1m DEM
    dem_path = download_usgs_3dep_dem(buffer_m=500.0)
    
    # 3. SSURGO Soils
    soils_gdf, soils_summary = download_ssurgo_soils()
    
    # 4. NAIP 0.6m Imagery
    naip_path = download_naip_imagery()
    
    # 5. OSM Features
    osm_gdf = download_osm_features()
    
    # 6. Data Inventory
    inventory_df = generate_data_inventory()
    
    print("\n" + "="*70)
    print("ALL DATA ACQUISITION & PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    run_all()
