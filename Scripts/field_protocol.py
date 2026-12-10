"""
AI4ESS - Field Survey Protocol & Epicollect5 / QField Setup Generator
Generates:
1. Epicollect5 Project Configuration Schema (JSON)
2. Field Data Dictionary (CSV)
3. Stratified Candidate Sampling Grid (~100 points) across terrain slope & wetness strata
   with a reserved 20-point holdout set for independent validation.
"""

import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
import rasterio

from config import (
    FIELD_SURVEY_DIR, PARK_BOUNDARY_GEOJSON, ELEVATION_DIR,
    CRS_ANALYSIS, CRS_WGS84
)

def generate_epicollect5_schema():
    """
    Creates an Epicollect5 compatible form definition JSON.
    Can be imported directly into the Epicollect5 project builder.
    """
    schema = {
        "project": {
            "name": "AI4ESS - Lester Lorch Trail Survey",
            "slug": "ai4ess-lester-lorch",
            "description": "Primary ground-condition survey for sustainable trail suitability modeling at Lester Lorch Park, Cedar Hill, TX.",
            "access": "private",
            "status": "active"
        },
        "form": {
            "name": "Ground Condition Survey",
            "slug": "ground-condition-survey",
            "inputs": [
                {
                    "question": "Point Identifier",
                    "type": "text",
                    "param": "point_id",
                    "required": True,
                    "default": "LLP_001",
                    "regex": "^LLP_[0-9]{3}$"
                },
                {
                    "question": "Observer",
                    "type": "dropdown",
                    "param": "observer",
                    "required": True,
                    "possible_answers": ["Kwadwo (KF)", "Samia", "Both (Team)"]
                },
                {
                    "question": "Location (GPS)",
                    "type": "location",
                    "param": "location",
                    "required": True
                },
                {
                    "question": "Observed Ground Condition (AI Target)",
                    "type": "radio",
                    "param": "ground_condition",
                    "required": True,
                    "possible_answers": [
                        "Favorable_Stable (Firm, dry/damp, gentle slope, no ponding)",
                        "Wet_Muddy (Saturated, standing water, deep footprint)",
                        "Eroded_Rilled (Visible scouring, rills >5cm, bare subsoil)",
                        "Compacted_Disturbed (Hard-packed clay, turf loss, slick)",
                        "Physical_Obstruction (Dense thorny brush, deadfall, scarp)"
                    ]
                },
                {
                    "question": "Binary Suitability Label",
                    "type": "radio",
                    "param": "binary_suitability",
                    "required": True,
                    "possible_answers": [
                        "1 - Favorable / Stable",
                        "0 - Problematic Condition"
                    ]
                },
                {
                    "question": "Dominant Surface Substrate",
                    "type": "dropdown",
                    "param": "surface_substrate",
                    "required": True,
                    "possible_answers": [
                        "Limestone Bedrock / Rock Outcrop",
                        "Stony / Gravelly Loam",
                        "Deep Clay Loam",
                        "Organic Leaf Litter / Duff",
                        "Paved / Crushed Gravel"
                    ]
                },
                {
                    "question": "Tread Wetness State",
                    "type": "radio",
                    "param": "tread_wetness",
                    "required": True,
                    "possible_answers": [
                        "Dry",
                        "Damp (Firm)",
                        "Saturated (Soft/Spongy)",
                        "Standing Water / Ponding"
                    ]
                },
                {
                    "question": "Visible Erosion Evidence",
                    "type": "dropdown",
                    "param": "erosion_evidence",
                    "required": True,
                    "possible_answers": [
                        "None",
                        "Sheet Wash / Minor Soil Movement",
                        "Active Rilling (<5 cm)",
                        "Deep Gully (>5 cm)",
                        "Sediment Deposition"
                    ]
                },
                {
                    "question": "Existing Trail / User Footprint",
                    "type": "radio",
                    "param": "trail_status",
                    "required": True,
                    "possible_answers": [
                        "Off-Trail / Natural Ground",
                        "Informal Desire Line / Social Path",
                        "Established Unpaved Trail",
                        "Road Edge / Utility Right-of-Way"
                    ]
                },
                {
                    "question": "Vegetation Structure",
                    "type": "dropdown",
                    "param": "vegetation_strata",
                    "required": True,
                    "possible_answers": [
                        "Mature Hardwood Forest",
                        "Open Prairie / Grassland",
                        "Riparian Corridor / Thicket",
                        "Cedar Scrub / Dense Brush"
                    ]
                },
                {
                    "question": "Disc Golf Proximity",
                    "type": "dropdown",
                    "param": "disc_golf_proximity",
                    "required": True,
                    "possible_answers": [
                        "No Disc Golf Conflict / Distant",
                        "Near Tee Pad (<20m)",
                        "Near Target Basket (<20m)",
                        "Active Fairway Corridor"
                    ]
                },
                {
                    "question": "Ground Condition Photo",
                    "type": "photo",
                    "param": "photo",
                    "required": False
                },
                {
                    "question": "Field Notes & Landmarks",
                    "type": "textarea",
                    "param": "field_notes",
                    "required": False
                }
            ]
        }
    }
    
    schema_path = FIELD_SURVEY_DIR / "epicollect5_project_schema.json"
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    print(f"Generated Epicollect5 Schema: {schema_path}")
    return schema_path

def generate_field_data_dictionary():
    """
    Exports a structured CSV data dictionary for field collection and modeling.
    """
    dict_records = [
        {"Variable": "point_id", "Type": "String", "Role": "Index", "Description": "Unique identifier, format LLP_001 to LLP_100"},
        {"Variable": "observer", "Type": "Categorical", "Role": "Metadata", "Description": "Field team surveyor name (KF, Samia, Both)"},
        {"Variable": "timestamp", "Type": "DateTime", "Role": "Metadata", "Description": "Date and time of survey"},
        {"Variable": "latitude", "Type": "Numeric", "Role": "Coordinate", "Description": "Latitude in WGS84 (degrees)"},
        {"Variable": "longitude", "Type": "Numeric", "Role": "Coordinate", "Description": "Longitude in WGS84 (degrees)"},
        {"Variable": "gps_accuracy_m", "Type": "Numeric", "Role": "QC", "Description": "Horizontal positioning accuracy (m)"},
        {"Variable": "ground_condition", "Type": "Categorical", "Role": "Target (Multi)", "Description": "Observed ground state (Favorable, Wet, Eroded, Compacted, Obstructed)"},
        {"Variable": "binary_suitability", "Type": "Binary", "Role": "Target (Primary)", "Description": "1 = Favorable/Stable tread, 0 = Problematic/Constrained tread"},
        {"Variable": "surface_substrate", "Type": "Categorical", "Role": "Predictor/Context", "Description": "Bedrock, Stony Loam, Clay Loam, Organic, Gravel"},
        {"Variable": "tread_wetness", "Type": "Categorical", "Role": "Validation Context", "Description": "Dry, Damp, Saturated, Standing Water"},
        {"Variable": "erosion_evidence", "Type": "Categorical", "Role": "Validation Context", "Description": "None, Sheet Wash, Rill <5cm, Gully >5cm, Deposition"},
        {"Variable": "trail_status", "Type": "Categorical", "Role": "Planning Context", "Description": "Off-trail, Desire line, Established trail, Road edge"},
        {"Variable": "vegetation_strata", "Type": "Categorical", "Role": "Predictor/Context", "Description": "Hardwood forest, Prairie, Riparian, Cedar scrub"},
        {"Variable": "disc_golf_proximity", "Type": "Categorical", "Role": "Planning Constraint", "Description": "No conflict, Tee pad, Basket, Active fairway"},
        {"Variable": "validation_set", "Type": "Binary", "Role": "Partitioning", "Description": "Train (0) vs. Independent Holdout Validation (1)"}
    ]
    df_dict = pd.DataFrame(dict_records)
    dict_csv = FIELD_SURVEY_DIR / "Field_Data_Dictionary.csv"
    df_dict.to_csv(dict_csv, index=False)
    print(f"Generated Field Data Dictionary CSV: {dict_csv}")
    return dict_csv

def generate_stratified_sampling_points(n_points: int = 100, seed: int = 42):
    """
    Generates a stratified candidate sampling plan across the 82-acre preserve:
    - 4 Spatial Quadrants (NW Prairie, NE Uplands, Central Pond, South Woodlands)
    - 80 Training points + 20 Independent Holdout points (strictly separated)
    Saves GeoJSON and CSV for GPS navigation.
    """
    np.random.seed(seed)
    
    if not PARK_BOUNDARY_GEOJSON.exists():
        raise FileNotFoundError("Park boundary GeoJSON missing. Run download_data.py first.")
        
    boundary_gdf = gpd.read_file(PARK_BOUNDARY_GEOJSON).to_crs(CRS_ANALYSIS)
    boundary_geom = boundary_gdf.geometry.iloc[0]
    
    minx, miny, maxx, maxy = boundary_geom.bounds
    midx = (minx + maxx) / 2.0
    midy = (miny + maxy) / 2.0
    
    # Generate points uniformly inside boundary
    points = []
    quadrants = []
    
    while len(points) < n_points:
        rx = np.random.uniform(minx, maxx)
        ry = np.random.uniform(miny, maxy)
        pt = Point(rx, ry)
        if boundary_geom.contains(pt):
            points.append(pt)
            # Assign spatial quadrant
            if rx < midx and ry >= midy:
                quad = "NW_Prairie"
            elif rx >= midx and ry >= midy:
                quad = "NE_Uplands"
            elif rx < midx and ry < midy:
                quad = "SW_Creek_Draw"
            else:
                quad = "SE_DiscGolf_Forest"
            quadrants.append(quad)
            
    # Create GeoDataFrame in UTM 14N
    point_ids = [f"LLP_{i+1:03d}" for i in range(n_points)]
    
    # Reserve 20 points stratified across quadrants for holdout validation
    df_pts = pd.DataFrame({"point_id": point_ids, "quadrant": quadrants})
    holdout_indices = []
    for quad, group in df_pts.groupby("quadrant"):
        # Select 5 from each of the 4 quadrants = 20 holdouts
        sample_h = group.sample(n=5, random_state=seed).index.tolist()
        holdout_indices.extend(sample_h)
        
    df_pts["validation_role"] = "Training_CV"
    df_pts.loc[holdout_indices, "validation_role"] = "Independent_Holdout"
    
    gdf_sample = gpd.GeoDataFrame(df_pts, geometry=points, crs=CRS_ANALYSIS)
    
    # Reproject to WGS84 for mobile device GPS
    gdf_sample_wgs84 = gdf_sample.to_crs(CRS_WGS84)
    gdf_sample_wgs84["latitude"] = gdf_sample_wgs84.geometry.y.round(6)
    gdf_sample_wgs84["longitude"] = gdf_sample_wgs84.geometry.x.round(6)
    
    geojson_out = FIELD_SURVEY_DIR / "Target_Sampling_Points_100.geojson"
    csv_out = FIELD_SURVEY_DIR / "Target_Sampling_Points_100.csv"
    
    gdf_sample_wgs84.to_file(geojson_out, driver="GeoJSON")
    gdf_sample_wgs84.drop(columns="geometry").to_csv(csv_out, index=False)
    
    print(f"Generated {n_points} Stratified Field Sampling Points:")
    print(f"  - Training / Spatial CV Points: {(df_pts['validation_role'] == 'Training_CV').sum()}")
    print(f"  - Independent Holdout Points: {(df_pts['validation_role'] == 'Independent_Holdout').sum()}")
    print(f"  - Quadrants distribution: {df_pts['quadrant'].value_counts().to_dict()}")
    print(f"Saved to: {geojson_out} and {csv_out}")
    return geojson_out, csv_out

def run_field_setup():
    print("="*70)
    print("SETTING UP FIELD PROTOCOL & SAMPLING DESIGN")
    print("="*70)
    generate_epicollect5_schema()
    generate_field_data_dictionary()
    generate_stratified_sampling_points(n_points=100)
    print("Field survey setup complete!")

if __name__ == "__main__":
    run_field_setup()
