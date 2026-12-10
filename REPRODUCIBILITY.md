# Lester Lorch Park reproducibility guide

Reserved Zenodo DOI 10.5281/zenodo.25021774. Version 1.0.0 candidate.

## Start with a clean working copy

1. Download all seven ZIPs and extract them into one empty project root. Merge the top-level Data, Scripts, Notebooks, Outputs, Reports, Environment and Documentation directories. Do not extract each ZIP into a separate project folder.
2. Use PUBLIC_FILE_INVENTORY.csv to check each relative path and SHA-256. The inventory does not list itself. Keep the staged outputs as comparison files and run notebooks in a separate working copy.
3. Use the Python and geospatial package versions recorded in Environment/replay-versions.txt. This is a record of the tested packages, not a cross-platform lockfile. Start each notebook with a fresh kernel. Start Jupyter in the extracted root or its Notebooks folder. If starting elsewhere, set LESTER_LORCH_ROOT to the working-copy directory. In Colab, mount your own Drive separately if needed, and set LESTER_LORCH_ROOT to the extracted working copy. The release notebooks do not mount a particular account or select a synced-drive path.
4. Compare regenerated outputs to the listed checks below. Record the notebook version, environment, input hashes, output paths and deviations. For raster comparisons, check CRS, pixel size, spatial extent, grid alignment and NoData before comparing values. Project metric analysis uses EPSG:26914, while the screened web points use WGS84 longitude and latitude.

## Notebook order, inputs and checks

| Notebook | Main inputs and output checks | Verification |
| --- | --- | --- |
| 01 Data acquisition and preprocessing | Read the archived inputs, park boundary and buffer. Compare the baseline maps and the public inventory. Recreating the boundary from raw parcels still requires the historical shapefile and sidecars. | Completed using the archived boundary and 100 original design points. |
| 02 Terrain and hydrology | Use Data/Raw/Elevation and the park boundary. Compare the Context and Park_Products under Data/Processed/Terrain_Hydrology_Final. Keep D8 flow accumulation distinct from D-infinity specific contributing area. | Completed with Whitebox frontend 2.3.6 and engine 2.4.0. Archived and rerun park grids and masks matched. Elevation, slope, D8 flow accumulation, and TWI values matched exactly. D-infinity SCA differed by up to 4.66e-10. |
| 03 Soils | Use Data/Raw/Soils and compare the processed SSURGO map units and K-factor fields used by routing. | Completed from the public extraction. |
| 04 3DEP canopy height | Use the 2019 LAZ and outputs under Data/Processed/Vegetation_LandCover/OpenTopography_CHM_Verification. Prepare the upstream OpenTopography Python environment with GDAL and PDAL. The historical acquisition phase also calls external 3DEP services. | LAZ readback counted 2,792,088 points. Notebook stopped at the GDAL import in the test environment. |
| 05 Vegetation and imagery | Use 2022 NAIP, the archived 2024 SW tile, and the 2019 height and elevation layers. ArcGIS Online classification is a separate branch. | Completed. The regenerated 2022 and 2024 NDVI rasters matched the archived grids and values. |
| 06 Field sampling design | Use the five historical Park_Clipped rasters, boundary, SSURGO and 2022 NAIP. Compare the final target GeoJSON under Data/Field_Survey/Design_v2_Environmental_Stratified/Final_QA_Approved. | Completed on D: with the local root enforced. All 100 point IDs, candidate IDs and coordinates matched the approved target set at 1e-7 degrees. |
| 07 AlphaEarth landscape and representativeness | Legacy branch requiring Data/Raw/AlphaEarth/Lester_Lorch_AlphaEarth_64D.tif. The release code reports that the historical input is missing rather than generating a substitute. | Blocked by that legacy input. Notebook 08 uses the genuine archived 2025 raster. |
| 08 Field evidence and 2025 embeddings | Use the 64-band raster in Data/Raw/AlphaEarth and the screened observation GeoJSON. The notebook reads the archived export locally and regenerates field-support outputs for the verified 56-point cohort. | Completed offline. The archived historical surfaces use 57 records, so the public rerun may change support values and classes. |
| 09 Environmental susceptibility and trail planning | Use Data/Processed/Susceptibility, Data/Processed/Corridors and Reports/Candidate_Corridors_Comparison.csv. Compare the geometry and the maximum segment grade and sustained grade columns separately. | Completed from the public extraction. The historical standalone HTML viewer is outside the ZIPs. |
| 10 Final routing | Use final terrain, Routing_Inputs, Candidate_Trails and Integrated_Network. The private verification-registry comparison is skipped when the file is unavailable. | Main run and diagnostics completed through cell 60. The threshold experiment at cell 61 reproduced no route. Later cells were not reached in that run. |
| 11 StoryMap preparation | Use screened route-use points and the public planning layers under StoryMap_Publishing. The release notebook validates seven layers and keeps the experimental restroom comparison in its own file. | Completed. The 28 points and PR-03 preference passed the checks. The private verification layer and live ArcGIS services were outside this replay. |

The execution checks above used fresh Python processes to run notebook code cells in order with plotting in noninteractive mode. Working-copy outputs were compared to the archived release where the table specifies a match.

## ArcGIS Online land-cover change, 2018–2024

The StoryMap's data-source table identifies nominal 0.6 m NAIP imagery acquired on November 20, 2018, November 11, 2020, July 4, 2022, and October 27, 2024. The team used Esri's pretrained High Resolution Land Cover Classification – USA deep learning model, with nine classes. The change comparison in section D2 uses the 2018 and 2024 endpoint classifications. [Esri model item](https://utdepps.maps.arcgis.com/home/item.html?id=a10f46a8071a4318bcc085dae26d7ee4#overview) · [Project StoryMap](https://storymaps.arcgis.com/stories/9a80cdcf6b234273912061072808be55)

To reproduce D2, use the source imagery and model, recover the year-specific classified outputs and the endpoint change layer, and use the staged park boundary for the park-only summary. The StoryMap documents clipping the change layer to the park, recalculating each class-to-class transition in square meters, and reporting gains, losses, net changes and ranked conversions. For a reproducibility check, compare the resulting park-only values to the published benchmarks below.

| Published benchmark | Result |
| --- | ---: |
| Park area | 33.1 ha |
| Unchanged park area | About 93% |
| Changed park area | About 2.3 ha |
| Change in the surrounding area | 16.7% |
| Tree canopy share and net change | About 79% of the park, down about 0.6 ha |
| Low vegetation net change | Up about 0.9 ha |
| Water net change | Down about 0.45 ha |
| Barren land and roads combined net change | Up about 0.17 ha |
| Impervious surfaces to impervious roads | 648 m² |
| Impervious surfaces to low vegetation | 336 m² |

The StoryMap treats the two small impervious transitions as uncertain. It reports model accuracy of about 88% and notes that a 1–2 m image-registration shift along pavement could produce changes of comparable size. This is a caution about interpretation. A park-specific accuracy assessment was not cited in section D2.

**Still needed for an exact rerun.** Identify the project imagery, classified output and change-layer item IDs, the model revision and inference settings, the nine class codes, the raster grids and masks, the change tool and parameters, the exact surrounding-area boundary, and the full transition table. The archived NAIP and NDVI products cover the separate imagery and vegetation workflow. The classified layers and settings are outside the current deposit.

## Visitor access and demographics in ArcGIS Business Analyst

Section D7 uses **Entrance 1, the main entrance at the Beaver disc-golf course**, as the origin. It reports two analyses with distinct geographies. [Project StoryMap](https://storymaps.arcgis.com/stories/9a80cdcf6b234273912061072808be55)

1. **Network catchments.** Generate cumulative 5-, 10- and 15-minute drive-time service areas. Use Esri's 2026 estimates for population, daytime population, income and age, the 2031 projection for annual growth over 2026–2031, and the 2020–2024 ACS five-year estimates for households with at least one person with a disability. Preserve the variable IDs and report export for the exact vintage. Recalculate the household percentages from the reported numerator and denominator.
2. **Straight-line catchments.** Draw cumulative 1-, 3- and 5-mile rings from the same entrance. The StoryMap used 2024 census tracts and summed the population of each whole tract intersecting a ring. Count each tract once per ring. This approach is approximate for tracts partially inside a ring. An apportioned Business Analyst ring report uses a different procedure and can yield different totals. [Esri data apportionment reference](https://doc.arcgis.com/en/business-analyst/web/understand-data-apportionment.htm)

| Drive time | Residents | Daytime population | Median household income | Median age | Projected annual growth | Households with a person with a disability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 min | 904 | 1,586 | $169,031 | 47.3 | 1.44% | 64 / 305 (21%) |
| 10 min | 37,597 | 36,987 | $94,476 | 36.6 | 0.58% | 3,363 / 13,929 (24%) |
| 15 min | 146,128 | 131,346 | $94,340 | 37.2 | 0.45% | 16,488 / 60,323 (27%) |

The published whole-tract ring totals are approximately **11,450** within 1 mile, **27,719** within 3 miles, and **79,878** within 5 miles. These are estimates of the population in the study catchments. They do not measure visits or demonstrate accessibility compliance.

**Still needed for an exact rerun.** Recover the Business Analyst site or report, exact origin point, road-network vintage, travel mode and direction, traffic and time-of-day settings, the service-area and ring geometries, and the data source and field identifiers for the tract population totals. The StoryMap states the tract vintage and join rule but does not identify the population field. For archiving, use report tables and derived polygons only where the applicable Esri and underlying data terms permit redistribution.

The existing [interactive explorer](https://experience.arcgis.com/experience/cb0510f7e34f4035bbce2eecbd300cb0/) remains a presentation reference.

## Public and private inputs

Use the descriptive CSV for all 57 observations and the GeoJSON for the 56 verified spatial records. The unresolved backup appears only in the descriptive data. Original field exports, identity and device fields, and exact follow-up registry locations remain outside the release. The public StoryMap workflow checks the screened schema. The final routing notebook skips comparison to the private registry when the file is unavailable.
