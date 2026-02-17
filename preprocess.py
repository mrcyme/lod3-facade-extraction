"""Shared wall preprocessing: loading, extent filtering, internal wall removal.

Used by both viewer.py and extract_facade_images.py to avoid duplication.
"""

import numpy as np
import shapely
from pyogrio.raw import read as raw_read
from scipy.spatial import cKDTree


def compute_polygon_normal(coords_3d: np.ndarray) -> np.ndarray:
    """Compute outward-facing normal via Newell's method.

    coords_3d: Nx3 array (closed ring, last == first, or not).
    Returns unit normal vector (3,).
    """
    if len(coords_3d) > 1 and np.allclose(coords_3d[0], coords_3d[-1]):
        coords_3d = coords_3d[:-1]
    n = np.zeros(3)
    nv = len(coords_3d)
    for i in range(nv):
        curr = coords_3d[i]
        nxt = coords_3d[(i + 1) % nv]
        n[0] += (curr[1] - nxt[1]) * (curr[2] + nxt[2])
        n[1] += (curr[2] - nxt[2]) * (curr[0] + nxt[0])
        n[2] += (curr[0] - nxt[0]) * (curr[1] + nxt[1])
    length = np.linalg.norm(n)
    if length < 1e-12:
        return np.array([0.0, 0.0, 0.0])
    return n / length


def load_wall_surfaces(gpkg_path: str) -> list[dict]:
    """Load WALLSURFACE polygons from GPKG, explode MultiPolygons.

    Returns list of dicts with keys: polygon (shapely), busolid_id, coords_3d.
    """
    print(f"Loading wall surfaces from {gpkg_path}...")
    meta, _fids, wkb, field_arrays = raw_read(gpkg_path, layer="BuildingFaces")
    field_names = meta["fields"].tolist()

    geometries = shapely.from_wkb(wkb, on_invalid="ignore")
    type_idx = field_names.index("TYPE")
    types = field_arrays[type_idx]
    busolid_idx = field_names.index("BUSOLID_ID")
    busolid_ids = field_arrays[busolid_idx]

    walls = []
    for geom, ftype, bid in zip(geometries, types, busolid_ids):
        if geom is None or geom.is_empty or ftype != "WALLSURFACE":
            continue
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            coords = shapely.get_coordinates(poly.exterior, include_z=True)
            if len(coords) < 4:
                continue
            walls.append({
                "polygon": poly,
                "busolid_id": bid,
                "coords_3d": coords,
            })
    print(f"  {len(walls):,} wall polygons loaded")
    return walls


def load_all_surfaces(gpkg_path: str) -> list[dict]:
    """Load all face types (WALLSURFACE, ROOFSURFACE, GROUNDSURFACE) from GPKG.

    Returns list of dicts with keys: polygon, busolid_id, coords_3d, type.
    """
    print(f"Loading all surfaces from {gpkg_path}...")
    meta, _fids, wkb, field_arrays = raw_read(gpkg_path, layer="BuildingFaces")
    field_names = meta["fields"].tolist()

    geometries = shapely.from_wkb(wkb, on_invalid="ignore")
    type_idx = field_names.index("TYPE")
    types = field_arrays[type_idx]
    busolid_idx = field_names.index("BUSOLID_ID")
    busolid_ids = field_arrays[busolid_idx]

    surfaces = []
    for geom, ftype, bid in zip(geometries, types, busolid_ids):
        if geom is None or geom.is_empty:
            continue
        if ftype not in ("WALLSURFACE", "ROOFSURFACE", "GROUNDSURFACE"):
            continue
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            coords = shapely.get_coordinates(poly.exterior, include_z=True)
            if len(coords) < 4:
                continue
            surfaces.append({
                "polygon": poly,
                "busolid_id": bid,
                "coords_3d": coords,
                "type": ftype,
            })
    counts = {}
    for s in surfaces:
        counts[s["type"]] = counts.get(s["type"], 0) + 1
    print(f"  {len(surfaces):,} surfaces loaded: "
          + ", ".join(f"{v:,} {k}" for k, v in sorted(counts.items())))
    return surfaces


def filter_walls_to_extent(
    walls: list[dict], xyz: np.ndarray, buffer: float = 5.0
) -> list[dict]:
    """Keep walls whose 2D centroid falls within the point cloud convex hull.

    Uses the 2D convex hull of the point cloud (buffered by `buffer` metres)
    instead of a simple bounding box, which avoids keeping walls in corners
    of the bbox that have no actual point coverage.
    """
    return filter_surfaces_to_extent(walls, xyz, buffer)


def filter_surfaces_to_extent(
    surfaces: list[dict], xyz: np.ndarray, buffer: float = 5.0
) -> list[dict]:
    """Keep surfaces whose 2D centroid falls within the point cloud convex hull.

    Works for any surface type (WALLSURFACE, ROOFSURFACE, GROUNDSURFACE).
    """
    from scipy.spatial import ConvexHull

    pts_xy = xyz[:, :2]
    hull = ConvexHull(pts_xy)
    hull_polygon = shapely.Polygon(pts_xy[hull.vertices])
    extent = hull_polygon.buffer(buffer)
    print(f"  LAZ convex hull area: {hull_polygon.area:.0f} m² "
          f"(buffered {buffer}m: {extent.area:.0f} m²)")

    filtered = []
    for s in surfaces:
        c = s["coords_3d"]
        centroid = shapely.Point(c[:, :2].mean(axis=0))
        if extent.contains(centroid):
            filtered.append(s)
    print(f"  {len(filtered):,} surfaces within LAZ extent (was {len(surfaces):,})")
    return filtered


def filter_internal_walls(
    walls: list[dict],
    centroid_tol: float = 1.0,
    normal_deg: float = 20.0,
) -> list[dict]:
    """Remove internal (party) walls shared between adjacent buildings.

    Improvements over the original implementation:
    - Uses 2D (XY) centroid distance instead of 3D to handle walls at different
      heights between buildings with different floor counts.
    - Adds a Z-overlap check so walls that are vertically disjoint are not paired.
    - Wider centroid tolerance (1.0m default) to catch offset party walls.
    """
    print("Filtering internal walls...")
    n = len(walls)

    centroids_xy = np.zeros((n, 2))
    normals = np.zeros((n, 3))
    z_ranges = np.zeros((n, 2))  # (z_min, z_max)

    for i, w in enumerate(walls):
        coords = w["coords_3d"]
        if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
            coords = coords[:-1]
        centroids_xy[i] = coords[:, :2].mean(axis=0)
        z_ranges[i, 0] = coords[:, 2].min()
        z_ranges[i, 1] = coords[:, 2].max()
        normals[i] = compute_polygon_normal(w["coords_3d"])

    # Build KD-tree on 2D centroids
    tree = cKDTree(centroids_xy)
    cos_threshold = np.cos(np.radians(180 - normal_deg))  # anti-parallel

    internal = set()
    pairs = tree.query_pairs(r=centroid_tol)
    for i, j in pairs:
        # Must be from different buildings
        if walls[i]["busolid_id"] == walls[j]["busolid_id"]:
            continue
        # Z-ranges must overlap
        if z_ranges[i, 1] < z_ranges[j, 0] or z_ranges[j, 1] < z_ranges[i, 0]:
            continue
        # Check anti-parallel normals (dot product close to -1)
        dot = np.dot(normals[i], normals[j])
        if dot < cos_threshold:
            internal.add(i)
            internal.add(j)

    external = [w for i, w in enumerate(walls) if i not in internal]
    print(f"  {len(internal):,} internal walls removed, "
          f"{len(external):,} external walls kept (was {n:,})")
    return external


def filter_walls_without_lidar_support(
    walls: list[dict],
    xyz: np.ndarray,
    plane_dist: float = 0.5,
    min_points: int = 20,
) -> list[dict]:
    """Remove walls that have no LiDAR points on their outward-facing side.

    For each wall, checks if there are enough points within plane_dist of the
    facade plane on the normal side. Walls facing courtyards, adjacent buildings,
    or outside the scan area will have no support and are removed.
    """
    print("Filtering walls without LiDAR support...")
    kept = []
    for w in walls:
        coords = w["coords_3d"]
        normal = compute_polygon_normal(coords)
        if np.linalg.norm(normal) < 1e-12:
            continue

        # Bbox pre-filter with padding
        padding = plane_dist + 0.5
        mn = coords.min(axis=0) - padding
        mx = coords.max(axis=0) + padding
        mask = (
            (xyz[:, 0] >= mn[0]) & (xyz[:, 0] <= mx[0]) &
            (xyz[:, 1] >= mn[1]) & (xyz[:, 1] <= mx[1]) &
            (xyz[:, 2] >= mn[2]) & (xyz[:, 2] <= mx[2])
        )
        candidates = xyz[mask]
        if len(candidates) < min_points:
            continue

        # Signed distance: positive = on the normal side (outward)
        diffs = candidates - coords[0]
        signed_dists = diffs @ normal
        # Keep points on the outward side within plane_dist
        n_support = ((signed_dists >= 0) & (signed_dists <= plane_dist)).sum()
        if n_support >= min_points:
            kept.append(w)

    print(f"  {len(kept):,} walls with LiDAR support "
          f"(was {len(walls):,}, removed {len(walls) - len(kept):,})")
    return kept
