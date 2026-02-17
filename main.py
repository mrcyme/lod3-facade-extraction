"""Full LoD2.2 → LoD3 pipeline.

Orchestrates: facade extraction → Grounding DINO detection → 2D→3D
back-projection → CityJSON output.
"""

import time
from pathlib import Path

import numpy as np
from PIL import Image

from build_cityjson import (
    backproject_bbox_to_3d,
    build_cityjson,
    filter_detections,
)
from detect_openings import detect_openings, load_model
from extract_facade_images import (
    BBOX_PADDING,
    MIN_POINTS_PER_FACADE,
    PLANE_DISTANCE_THRESHOLD,
    SIGMA,
    build_local_coordinate_system,
    extract_facade_points,
    filter_points_to_walls_extent,
    filter_walls_with_points,
    load_point_cloud,
    merge_coplanar_walls,
    project_to_image,
)
from preprocess import (
    filter_internal_walls,
    filter_surfaces_to_extent,
    load_all_surfaces,
)

# ── Configuration ─────────────────────────────────────────────────────────
GPKG_PATH = "gpkg/UrbISBuildings3D_21009.gpkg"
LAZ_PATH = "Tulipe_Merged.laz"
OUTPUT_DIR = Path("output")
IMAGE_DIR = OUTPUT_DIR / "facade_images_dino"
CITYJSON_PATH = OUTPUT_DIR / "lod3_model.city.json"

MAX_FACADES = 10000 # limit for testing


def main():
    t_start = time.time()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # ── Step 1-3: Load data and extract facades ───────────────────────────
    print("=" * 60)
    print("STEP 1-3: Facade extraction")
    print("=" * 60)

    xyz, rgb = load_point_cloud(LAZ_PATH)
    all_surfaces = load_all_surfaces(GPKG_PATH)

    print("Filtering surfaces to LAZ extent...")
    all_surfaces = filter_surfaces_to_extent(all_surfaces, xyz)

    # Separate walls from non-walls (roof, ground)
    walls_in_extent = [s for s in all_surfaces if s["type"] == "WALLSURFACE"]
    non_walls = [s for s in all_surfaces if s["type"] != "WALLSURFACE"]
    print(f"  {len(walls_in_extent):,} walls, {len(non_walls):,} non-walls (roof/ground)")

    # Tag each wall with an index for later deduplication
    for i, w in enumerate(walls_in_extent):
        w["_extent_idx"] = i

    walls = filter_internal_walls(walls_in_extent)

    print("Filtering points to walls extent...")
    xyz, rgb = filter_points_to_walls_extent(xyz, rgb, walls, BBOX_PADDING)

    facades = merge_coplanar_walls(walls)

    # ── Process each facade: extract image + keep transformation metadata ─
    print(f"\nExtracting facade images (sigma={SIGMA}m, "
          f"plane_dist={PLANE_DISTANCE_THRESHOLD}m)...")

    facade_data = []  # will hold per-facade info for detection + CityJSON

    for i, facade in enumerate(facades):
        pts, colors = extract_facade_points(facade, xyz, rgb)
        if len(pts) < MIN_POINTS_PER_FACADE:
            continue

        x_ax, y_ax, z_ax, orig = build_local_coordinate_system(
            facade["normal"], facade["origin_3d"]
        )

        # Compute local coordinates for back-projection metadata
        diffs = pts - orig
        local_x = diffs @ x_ax
        local_y = diffs @ y_ax

        local_x_min = local_x.min()
        local_y_max = local_y.max()
        x_range = local_x.max() - local_x_min
        y_range = local_y_max - local_y.min()

        # Determine actual sigma (may be scaled for large facades)
        sigma = SIGMA
        from extract_facade_images import MAX_IMAGE_DIM
        width = int(np.ceil(x_range / sigma)) + 1
        height = int(np.ceil(y_range / sigma)) + 1
        if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
            scale = max(width, height) / MAX_IMAGE_DIM
            sigma = SIGMA * scale

        img_array = project_to_image(pts, colors, x_ax, y_ax, z_ax, orig)
        if img_array is None:
            continue

        bid = facade["busolid_id"]
        bid_safe = str(bid).rsplit("/", 1)[-1].replace(":", "_").replace(" ", "_")

        facade_data.append({
            "facade_index": i,
            "busolid_id": bid,
            "bid_safe": bid_safe,
            "image": img_array,
            "x_axis": x_ax,
            "y_axis": y_ax,
            "z_axis": z_ax,
            "origin": orig,
            "normal": facade["normal"],
            "sigma": sigma,
            "local_x_min": local_x_min,
            "local_y_max": local_y_max,
            "wall_coords_3d": facade["all_coords_3d"],
            "source_wall_indices": facade["source_wall_indices"],
        })

        if len(facade_data) >= MAX_FACADES:
            break

    print(f"\n{len(facade_data)} facades ready for detection "
          f"(limited to {MAX_FACADES})")

    # Free point cloud memory before loading DINO model
    del xyz, rgb
    import gc
    gc.collect()
    print("  (freed point cloud memory)")

    # Track which extent-level wall indices were consumed by DINO facades.
    # facade source_wall_indices are relative to `walls` (post internal-filter).
    # Map them back to `walls_in_extent` via _extent_idx.
    processed_extent_indices = set()
    for fd in facade_data:
        for wi in fd["source_wall_indices"]:
            processed_extent_indices.add(walls[wi]["_extent_idx"])

    # Remaining walls = walls in extent NOT consumed by a DINO-processed facade
    remaining_walls = []
    for w in walls_in_extent:
        if w["_extent_idx"] not in processed_extent_indices:
            remaining_walls.append({
                "busolid_id": w["busolid_id"],
                "wall_coords_3d": w["coords_3d"],
            })

    # Non-wall surfaces (roof, ground) passed through as-is
    other_surfaces = []
    for s in non_walls:
        other_surfaces.append({
            "busolid_id": s["busolid_id"],
            "wall_coords_3d": s["coords_3d"],
            "type": s["type"],
        })

    print(f"  {len(remaining_walls):,} remaining walls (not DINO-processed)")
    print(f"  {len(other_surfaces):,} other surfaces (roof/ground)")
    del walls_in_extent, walls, facades, non_walls

    # ── Step 4: Opening detection with Grounding DINO ─────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Opening detection (Grounding DINO)")
    print("=" * 60)

    processor, model = load_model()

    for fd in facade_data:
        img = Image.fromarray(fd["image"])
        detections = detect_openings(img, processor, model)

        # Back-project each detection to 3D
        for det in detections:
            corners_3d = backproject_bbox_to_3d(
                det["bbox"],
                fd["x_axis"],
                fd["y_axis"],
                fd["z_axis"],
                fd["origin"],
                fd["sigma"],
                fd["local_x_min"],
                fd["local_y_max"],
            )
            det["corners_3d"] = corners_3d

        # Postprocess: filter by area and elevation
        wall_z_min = fd["wall_coords_3d"][:, 2].min()
        wall_z_max = fd["wall_coords_3d"][:, 2].max()
        detections = filter_detections(detections, wall_z_min, wall_z_max)

        fd["detections"] = detections

        # Save annotated image
        filename = f"facade_{fd['bid_safe']}_{fd['facade_index']:04d}.png"
        _save_annotated_image(img, detections, IMAGE_DIR / filename)

        n_win = sum(1 for d in detections if d["label"] == "window")
        n_door = sum(1 for d in detections if d["label"] == "door")
        print(f"  {filename}: {n_win} windows, {n_door} doors "
              f"(total {len(detections)} openings)")

    # ── Step 5-6: Build CityJSON ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5-6: CityJSON generation")
    print("=" * 60)

    build_cityjson(
        facade_data, CITYJSON_PATH,
        background_walls=remaining_walls,
        other_surfaces=other_surfaces,
    )

    elapsed = time.time() - t_start
    print(f"\nPipeline complete in {elapsed:.1f}s")
    print(f"  CityJSON: {CITYJSON_PATH}")
    print(f"  Annotated images: {IMAGE_DIR}")


def _save_annotated_image(
    img: Image.Image,
    detections: list[dict],
    path: Path,
) -> None:
    """Save facade image with detection bounding boxes drawn."""
    from PIL import ImageDraw

    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)

    colors = {"window": (0, 255, 0), "door": (255, 0, 0)}

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = colors.get(det["label"], (255, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label_text = f"{det['label']} {det['confidence']:.2f}"
        draw.text((x1, y1 - 12), label_text, fill=color)

    annotated.save(path)


if __name__ == "__main__":
    main()
