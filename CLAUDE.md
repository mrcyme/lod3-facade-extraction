# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research implementation workspace for upgrading CityJSON LoD2.2 building models to LoD3 by detecting facade openings (windows, doors) using mobile LiDAR point clouds and Grounding DINO. Based on the ISPRS paper: "Automatic upgrade of 3D building models to LoD3 using 3D Point Clouds and Grounding DINO" (Yarroudh et al., 2024).

## Data Assets

- `gpkg/UrbISBuildings3D_21009.gpkg` (144 MB) — LoD2.2 building model from UrbIS Brussels (GeoPackage/SQLite). Contains `BuildingFaces` table (330k rows: WALLSURFACE, ROOFSURFACE, GROUNDSURFACE) and `EngineeringWorkFaces`. CRS: EPSG:31370 (Belgian Lambert 72).
- `Tulipe_Mobile.laz` (874 MB) — Mobile laser scanning point cloud (LAZ 1.4), colorized street-level data covering the Tulipe area of Brussels.
- `isprs-archives-XLVIII-2-W8-2024-471-2024.pdf` — The reference paper describing the full methodology.

These large binary files should not be committed to git.

## Pipeline Architecture (from paper)

1. **Preprocessing** — Merge coplanar adjacent wall surfaces into unified facade polygons (topological adjacency + parallel normals).
2. **Facade Point Extraction** — For each building wall, filter MLS points within the building extent whose perpendicular distance to the facade plane is below a threshold.
3. **3D→2D Transformation** — Build a local coordinate system per facade (z aligned to normal), project points to pixel coordinates at resolution σ to produce a 2D image.
4. **Opening Detection** — Run facade images through Grounding DINO with text prompts "window" and "door" to get bounding boxes.
5. **2D→3D Geometry Integration** — Apply inverse transformation to re-project bounding boxes to 3D, cut openings in wall polygons, add window/door geometries.
6. **Postprocessing** — Filter detections by elevation (doors near ground, windows higher) and area (remove false positives). Output: LoD3 CityJSON.

## Code Structure

| File | Pipeline step | Description |
|------|--------------|-------------|
| `preprocess.py` | 1 | Wall loading, extent filtering, internal wall removal |
| `extract_facade_images.py` | 2-3 | Facade point extraction, local coordinate system, 3D→2D projection |
| `detect_openings.py` | 4 | Grounding DINO inference (window/door detection) |
| `build_cityjson.py` | 5-6 | 2D→3D back-projection, opening cutting, CityJSON output |
| `main.py` | All | Full pipeline orchestrator |
| `viewer.py` | — | PyVista 3D viewer for point cloud + LoD2.2 walls |

## Running

```bash
uv run python main.py          # full pipeline (set MAX_FACADES in main.py)
uv run python extract_facade_images.py  # facade images only (no DINO)
```

## Implementation Notes

- **Grounding DINO** is loaded via HuggingFace `transformers` (`IDEA-Research/grounding-dino-base`). The transformers 5.x API uses `threshold` (not `box_threshold`) in `post_process_grounded_object_detection`.
- **Memory**: the 141M-point LAZ (~3 GB in memory) and the DINO model (~900 MB) cannot coexist on a 16 GB machine. The pipeline frees the point cloud before loading DINO.
- **Facade orientation**: the local Y axis must point **upward** (`X' x Z'`, not `Z' x X'`) so that the projected images have doors at the bottom.
- **Postprocessing filters**: area thresholds (0.3–25 m^2), elevation-based door/window reclassification, and nested-bbox suppression (inner box of same label removed).
- **CityJSON output** includes both detected facades (with openings) and all background walls (internal, unsupported) as plain WallSurfaces.
- CityJSON is written directly as JSON (no `cjio` dependency needed). Uses millimetre-precision integer vertices with scale/translate transform.

## Key Technical Details

- All geospatial data uses **EPSG:31370** (Belgian Lambert 72), coordinates in range ~148k-153k E, ~165k-172k N.
- Output is CityJSON 1.1, viewable in [Ninja Viewer](https://ninja.cityjson.org/) or QGIS.
- The `BuildingFaces` table uses `BUSOLID_ID` to group faces belonging to the same building solid.

## Known Limitations / Future Work

- Coplanar wall merging currently merges 0 walls (union-find adjacency check may be too strict for the UrbIS data). Investigate relaxing the shared-edge tolerance.
- Detection quality depends heavily on point cloud density and occlusions (cars, trees). Higher floors with fewer points produce lower-resolution images.
- The DINO `box_threshold` and `text_threshold` may need per-dataset tuning.
- RoofSurface and GroundSurface from the GPKG are not yet included in the CityJSON output.
