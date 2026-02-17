"""Facade image extraction pipeline (steps 1-3).

Reads LoD2.2 GPKG wall surfaces and mobile LiDAR LAZ, merges coplanar walls,
extracts facade points, and projects them to 2D images for visual verification
and subsequent Grounding DINO detection.
"""

import time
from pathlib import Path

import laspy
import numpy as np
import shapely
from PIL import Image

from preprocess import (
    compute_polygon_normal,
    filter_internal_walls,
    filter_walls_to_extent,
    filter_walls_without_lidar_support,
    load_wall_surfaces,
)

# ── Configuration ──────────────────────────────────────────────────────────
GPKG_PATH = "gpkg/UrbISBuildings3D_21009.gpkg"
LAZ_PATH = "Tulipe_Mobile.laz"
OUTPUT_DIR = Path("output/facade_images")

NORMAL_ANGLE_THRESHOLD_DEG = 5.0
PLANE_DISTANCE_THRESHOLD = 0.3  # metres
SIGMA = 0.02  # metres per pixel
MIN_POINTS_PER_FACADE = 500
MAX_IMAGE_DIM = 4096  # pixels
BBOX_PADDING = 0.5  # metres


# ── Data Loading ───────────────────────────────────────────────────────────

def load_point_cloud(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load LAZ point cloud, return (xyz, rgb_uint8) arrays."""
    print(f"Loading point cloud from {path}...")
    t0 = time.time()
    las = laspy.read(path)
    xyz = np.column_stack([las.x, las.y, las.z])
    r = (las.red >> 8).astype(np.uint8)
    g = (las.green >> 8).astype(np.uint8)
    b = (las.blue >> 8).astype(np.uint8)
    rgb = np.column_stack([r, g, b])
    print(f"  {len(xyz):,} points loaded in {time.time() - t0:.1f}s")
    return xyz, rgb


# ── Spatial Filtering ──────────────────────────────────────────────────────


def filter_points_to_walls_extent(
    xyz: np.ndarray, rgb: np.ndarray, walls: list[dict], padding: float
) -> tuple[np.ndarray, np.ndarray]:
    """Keep points within the union bbox of all walls + padding."""
    all_coords = np.vstack([w["coords_3d"] for w in walls])
    min_x, min_y = all_coords[:, 0].min() - padding, all_coords[:, 1].min() - padding
    max_x, max_y = all_coords[:, 0].max() + padding, all_coords[:, 1].max() + padding
    mask = (
        (xyz[:, 0] >= min_x) & (xyz[:, 0] <= max_x) &
        (xyz[:, 1] >= min_y) & (xyz[:, 1] <= max_y)
    )
    print(f"  {mask.sum():,} points within walls extent (was {len(xyz):,})")
    return xyz[mask], rgb[mask]


def filter_walls_with_points(
    walls: list[dict],
    xyz: np.ndarray,
    plane_dist_threshold: float = PLANE_DISTANCE_THRESHOLD,
    bbox_padding: float = BBOX_PADDING,
    min_points: int = MIN_POINTS_PER_FACADE,
) -> list[dict]:
    """Keep only walls that have enough LiDAR points near their plane.

    This pre-filters before merging so we only process street-facing facades.
    """
    print("Pre-filtering walls with nearby points...")
    kept = []
    for w in walls:
        coords = w["coords_3d"]
        normal = compute_polygon_normal(coords)
        if np.linalg.norm(normal) < 1e-12:
            continue

        # Bbox filter
        mn = coords.min(axis=0) - bbox_padding
        mx = coords.max(axis=0) + bbox_padding
        mask = (
            (xyz[:, 0] >= mn[0]) & (xyz[:, 0] <= mx[0]) &
            (xyz[:, 1] >= mn[1]) & (xyz[:, 1] <= mx[1]) &
            (xyz[:, 2] >= mn[2]) & (xyz[:, 2] <= mx[2])
        )
        candidates = xyz[mask]
        if len(candidates) < min_points:
            continue

        # Plane distance filter
        dists = np.abs((candidates - coords[0]) @ normal)
        n_near = (dists <= plane_dist_threshold).sum()
        if n_near >= min_points:
            kept.append(w)

    print(f"  {len(kept):,} walls with >= {min_points} nearby points "
          f"(was {len(walls):,})")
    return kept


def normals_parallel(n1: np.ndarray, n2: np.ndarray, threshold_deg: float) -> bool:
    """Check if two normals are parallel (or anti-parallel) within threshold."""
    cos_angle = abs(np.dot(n1, n2))
    cos_angle = min(cos_angle, 1.0)
    return np.degrees(np.arccos(cos_angle)) < threshold_deg


# ── Coplanar Wall Merging ─────────────────────────────────────────────────

def merge_coplanar_walls(
    walls: list[dict], angle_threshold: float = NORMAL_ANGLE_THRESHOLD_DEG
) -> list[dict]:
    """Merge coplanar adjacent walls per building into unified facades.

    Uses union-find to group walls that share edges and have parallel normals.
    Returns list of facade dicts with keys: polygon, normal, origin_3d, busolid_id.
    """
    print("Merging coplanar walls...")
    # Group walls by building
    buildings: dict[str, list[int]] = {}
    for i, w in enumerate(walls):
        buildings.setdefault(w["busolid_id"], []).append(i)

    # Precompute normals
    normals = []
    for w in walls:
        normals.append(compute_polygon_normal(w["coords_3d"]))

    # Union-find
    parent = list(range(len(walls)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # For each building, check pairwise adjacency + coplanarity
    for bid, indices in buildings.items():
        if len(indices) < 2:
            continue
        # Build 2D projections for shared-edge test
        polys_2d = []
        for idx in indices:
            c = walls[idx]["coords_3d"]
            polys_2d.append(shapely.Polygon(c[:, :2]))

        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                wi, wj = indices[i], indices[j]
                # Check parallel normals
                if not normals_parallel(normals[wi], normals[wj], angle_threshold):
                    continue
                # Check shared boundary (touching edges)
                inter = polys_2d[i].intersection(polys_2d[j])
                if inter.is_empty:
                    continue
                # Shared edge = LineString or MultiLineString (not just a point)
                if inter.geom_type in ("LineString", "MultiLineString",
                                       "GeometryCollection"):
                    has_line = False
                    if inter.geom_type == "GeometryCollection":
                        for part in inter.geoms:
                            if part.geom_type in ("LineString", "MultiLineString"):
                                has_line = True
                                break
                    else:
                        has_line = True
                    if has_line:
                        union(wi, wj)

    # Group by root and merge
    groups: dict[int, list[int]] = {}
    for i in range(len(walls)):
        groups.setdefault(find(i), []).append(i)

    facades = []
    for root, members in groups.items():
        # Merge 2D footprints and keep 3D info from first member
        normal = normals[members[0]]
        if np.linalg.norm(normal) < 1e-12:
            continue
        origin = walls[members[0]]["coords_3d"][0]
        bid = walls[members[0]]["busolid_id"]

        if len(members) == 1:
            merged_poly = walls[members[0]]["polygon"]
        else:
            polys = [walls[m]["polygon"] for m in members]
            try:
                merged_poly = shapely.union_all(polys)
            except Exception:
                merged_poly = walls[members[0]]["polygon"]

        # Collect all 3D coords for bbox purposes
        all_coords = np.vstack([walls[m]["coords_3d"] for m in members])

        facades.append({
            "polygon": merged_poly,
            "normal": normal,
            "origin_3d": origin,
            "busolid_id": bid,
            "all_coords_3d": all_coords,
            "num_original_walls": len(members),
            "source_wall_indices": list(members),
        })

    print(f"  {len(walls):,} walls -> {len(facades):,} facades "
          f"({len(walls) - len(facades):,} merged)")
    return facades


# ── Facade Point Extraction ───────────────────────────────────────────────

def extract_facade_points(
    facade: dict,
    xyz: np.ndarray,
    rgb: np.ndarray,
    plane_dist_threshold: float = PLANE_DISTANCE_THRESHOLD,
    bbox_padding: float = BBOX_PADDING,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract points near a facade plane, clipped to the wall polygon.

    Stage 1: bbox filter. Stage 2: perpendicular distance to plane.
    Stage 3: clip to wall polygon footprint in local 2D coordinates.
    Returns (xyz_filtered, rgb_filtered).
    """
    coords = facade["all_coords_3d"]
    normal = facade["normal"]
    origin = facade["origin_3d"]

    # Stage 1: 3D bbox filter
    min_xyz = coords.min(axis=0) - bbox_padding
    max_xyz = coords.max(axis=0) + bbox_padding
    mask = (
        (xyz[:, 0] >= min_xyz[0]) & (xyz[:, 0] <= max_xyz[0]) &
        (xyz[:, 1] >= min_xyz[1]) & (xyz[:, 1] <= max_xyz[1]) &
        (xyz[:, 2] >= min_xyz[2]) & (xyz[:, 2] <= max_xyz[2])
    )
    candidates = xyz[mask]
    candidates_rgb = rgb[mask]

    if len(candidates) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)

    # Stage 2: perpendicular distance to plane
    diffs = candidates - origin
    dists = np.abs(diffs @ normal)
    plane_mask = dists <= plane_dist_threshold
    candidates = candidates[plane_mask]
    candidates_rgb = candidates_rgb[plane_mask]

    if len(candidates) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)

    # Stage 3: clip to wall polygon footprint in local 2D coords
    x_ax, y_ax, _, _ = build_local_coordinate_system(normal, origin)

    # Project wall polygon to local 2D
    wall_diffs = coords - origin
    wall_lx = wall_diffs @ x_ax
    wall_ly = wall_diffs @ y_ax
    wall_poly_2d = shapely.Polygon(np.column_stack([wall_lx, wall_ly]))
    if not wall_poly_2d.is_valid:
        wall_poly_2d = wall_poly_2d.buffer(0)

    # Project candidate points to local 2D and test containment
    pt_diffs = candidates - origin
    pt_lx = pt_diffs @ x_ax
    pt_ly = pt_diffs @ y_ax
    inside = shapely.contains_xy(wall_poly_2d, pt_lx, pt_ly)

    return candidates[inside], candidates_rgb[inside]


# ── 3D -> 2D Projection ──────────────────────────────────────────────────

def build_local_coordinate_system(
    normal: np.ndarray, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a local coordinate system for the facade.

    Z' = facade normal (pointing outward)
    X' = horizontal axis along the facade
    Y' = vertical axis (roughly world-Z aligned)

    Returns (x_axis, y_axis, z_axis, origin).
    """
    z_prime = normal / np.linalg.norm(normal)
    global_z = np.array([0.0, 0.0, 1.0])

    # X' = normal x global_Z (horizontal direction along facade)
    x_prime = np.cross(z_prime, global_z)
    x_len = np.linalg.norm(x_prime)
    if x_len < 1e-8:
        # Normal is vertical — fall back to global_Y
        global_y = np.array([0.0, 1.0, 0.0])
        x_prime = np.cross(z_prime, global_y)
        x_len = np.linalg.norm(x_prime)
    x_prime /= x_len

    # Y' = X' x Z' (vertical in facade plane, pointing upward)
    y_prime = np.cross(x_prime, z_prime)
    y_prime /= np.linalg.norm(y_prime)

    return x_prime, y_prime, z_prime, origin


def project_to_image(
    points: np.ndarray,
    rgb: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    origin: np.ndarray,
    sigma: float = SIGMA,
    max_dim: int = MAX_IMAGE_DIM,
) -> np.ndarray | None:
    """Project 3D points to a 2D facade image.

    Returns RGB image as numpy array (H, W, 3) or None if image would be empty.
    Conflict resolution: farthest point (max z') wins — the point closest to
    the scanner (farthest from the wall) paints on top.
    """
    # Transform to local coordinates
    diffs = points - origin
    local_x = diffs @ x_axis
    local_y = diffs @ y_axis
    local_z = diffs @ z_axis  # depth (distance from wall plane)

    # Pixel coordinates
    x_min, x_max = local_x.min(), local_x.max()
    y_min, y_max = local_y.min(), local_y.max()

    width = int(np.ceil((x_max - x_min) / sigma)) + 1
    height = int(np.ceil((y_max - y_min) / sigma)) + 1

    if width < 2 or height < 2:
        return None
    if width > max_dim or height > max_dim:
        # Scale sigma to fit
        scale = max(width, height) / max_dim
        sigma_adj = sigma * scale
        width = int(np.ceil((x_max - x_min) / sigma_adj)) + 1
        height = int(np.ceil((y_max - y_min) / sigma_adj)) + 1
    else:
        sigma_adj = sigma

    u = ((local_x - x_min) / sigma_adj).astype(np.int32)
    v = ((y_max - local_y) / sigma_adj).astype(np.int32)  # flip Y for image coords

    # Clamp to image bounds
    u = np.clip(u, 0, width - 1)
    v = np.clip(v, 0, height - 1)

    # Conflict resolution: sort by depth ascending so farthest (max z') overwrites
    order = np.argsort(local_z)
    u = u[order]
    v = v[order]
    rgb_sorted = rgb[order]

    # Paint image
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[v, u] = rgb_sorted

    return img


# ── Main Pipeline ─────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    xyz, rgb = load_point_cloud(LAZ_PATH)
    walls = load_wall_surfaces(GPKG_PATH)

    # Spatial filtering
    print("Filtering walls to LAZ extent...")
    walls = filter_walls_to_extent(walls, xyz)

    # Remove internal/party walls (shared between adjacent buildings)
    walls = filter_internal_walls(walls)

    # Remove walls without LiDAR support (courtyards, hidden faces)
    #walls = filter_walls_without_lidar_support(walls, xyz)

    print("Filtering points to walls extent...")
    xyz, rgb = filter_points_to_walls_extent(xyz, rgb, walls, BBOX_PADDING)

    # Merge coplanar walls
    facades = merge_coplanar_walls(walls)

    # Process each facade (point check + image extraction in one pass)
    print(f"\nExtracting facade images (sigma={SIGMA}m, "
          f"plane_dist={PLANE_DISTANCE_THRESHOLD}m)...")
    saved = 0
    skipped_few_points = 0
    skipped_empty_image = 0

    for i, facade in enumerate(facades):
        pts, colors = extract_facade_points(facade, xyz, rgb)
        print(len(pts))
        if len(pts) < MIN_POINTS_PER_FACADE:
            skipped_few_points += 1
            continue

        x_ax, y_ax, z_ax, orig = build_local_coordinate_system(
            facade["normal"], facade["origin_3d"]
        )
        img_array = project_to_image(pts, colors, x_ax, y_ax, z_ax, orig)

        if img_array is None:
            skipped_empty_image += 1
            continue

        bid = facade["busolid_id"]
        # Sanitize: extract the trailing ID portion or replace path separators
        bid_safe = str(bid).rsplit("/", 1)[-1].replace(":", "_").replace(" ", "_")
        filename = f"facade_{bid_safe}_{i:04d}.png"
        print(filename)
        img = Image.fromarray(img_array)
        img.save(OUTPUT_DIR / filename)
        saved += 1
        print(f"  [{saved}] {filename} ({img_array.shape[1]}x{img_array.shape[0]}px, "
              f"{len(pts):,} pts)")

    elapsed = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {elapsed:.1f}s")
    print(f"  Total facades:     {len(facades):,}")
    print(f"  Images saved:      {saved:,}")
    print(f"  Skipped (few pts): {skipped_few_points:,}")
    print(f"  Skipped (empty):   {skipped_empty_image:,}")
    print(f"  Output directory:  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
