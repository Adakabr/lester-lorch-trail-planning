# Lester Lorch Park Trail Suitability and Pathway Planning

Cedar Hill, Texas. Research data, planning layers and analytical materials prepared by the AI4ESS Section E3 project team at The University of Texas at Dallas. Reserved DOI `10.5281/zenodo.25021774`. Version 1.0.0 deposit candidate.

## Files

| ZIP | Contents |
| --- | --- |
| 01_Environmental_Data | Elevation, LiDAR, terrain, hydrology, imagery, soils, and wetlands. |
| 02_Field_Sampling_and_Observations | Sampling design and screened field observations. |
| 03_AlphaEarth_Analysis | 2025 satellite embeddings and field-support outputs. |
| 04_Trail_and_Amenity_Planning | Proposed routes, alternatives, routing inputs, screened route-use points, and amenity planning. |
| 05_Analytical_Code | Screened notebooks, scripts, and versions used in local replay. |
| 06_Maps_and_Figures | Screened map previews. |
| 07_Technical_Documentation | Citation, source attribution, public inventory and replay status. |

Extract the ZIPs into a single project directory. Merge Data, Notebooks, Scripts, Reports, Outputs, Documentation and Environment by relative path. The inventory records path, package, bytes and SHA-256 for each payload file. Keep the ZIPs intact for distribution and use a separate working directory for reruns.

The survey completed 57 observations from 100 planned targets. The screened CSV preserves descriptive records. The spatial file contains 56 verified original targets. The observed-use overlays contain 28 distinct points, including 12 maintained-path and 16 disc-golf travel observations. Proposed trails and amenity locations are preliminary planning outputs. PR-03 is preferred for further field assessment.

Provider attribution and the scope of the local replay are documented separately. See [data sources](DATA_SOURCES.md) and [reproducibility](REPRODUCIBILITY.md). The [StoryMap](https://storymaps.arcgis.com/stories/9a80cdcf6b234273912061072808be55) provides project context.

## Licensing and release status

Proposed terms, approved by the project contact on December 9, 2026: MIT for independently authored project code; CC BY 4.0 for team-created research data, maps and documentation. The adapted OpenTopography canopy-height notebook retains GNU GPL version 3, and all third-party materials retain their original terms. See `CODE_LICENSE_SCOPE.md`, `LICENSE_CODE.txt`, `LICENSE_OPENTOPOGRAPHY_GPL3.txt`, and `DATA_SOURCES.md`. Other rights-holder approvals and final publication authorization remain to be confirmed. This is a private deposit candidate.

## GitHub code companion

This private GitHub repository contains the analytical code and documentation only. The seven full data and code archives are being prepared for Zenodo (reserved DOI `10.5281/zenodo.25021774`, not registered until publication). No large geospatial datasets or field observation records are stored here. When the Zenodo record is released, obtain the seven ZIPs there, extract them into a separate shared project root, and follow [the reproducibility guide](REPRODUCIBILITY.md). The file inventory describes the full Zenodo package, not just this code repository. Do not run notebooks against original project files.

- [Project StoryMap](https://storymaps.arcgis.com/stories/9a80cdcf6b234273912061072808be55)
- [Interactive web application](https://experience.arcgis.com/experience/cb0510f7e34f4035bbce2eecbd300cb0/)
- [Code license scope](CODE_LICENSE_SCOPE.md)
- [Reproducibility guide](REPRODUCIBILITY.md)

The existing notebooks retain their archived paths and documented replay limitations. This GitHub README adds code-repository instructions; the archived README remains unchanged in Zenodo. Team approval for public release is outstanding.
