"""CityJSON LoD3 builder with 2D→3D back-projection (steps 5-6).

Back-projects detected bounding boxes to 3D, cuts openings in wall polygons,
and outputs a CityJSON 1.1 file with Window/Door semantics.
"""

import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, box as shapely_box


# ── Postprocessing thresholds ─────────────────────────────────────────────
MIN_OPENING_AREA_M2 = 0.3       # filter tiny false positives
MAX_OPENING_AREA_M2 = 25.0      # filter huge false positives
DOOR_MAX_ELEVATION_M = 0.5      # door bottom must be within this of wall bottom
INSET_DEPTH = 0.15              # how far openings are recessed from facade plane


def backproject_bbox_to_3d(
    bbox_px: list[float],
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    origin: np.ndarray,
    sigma: float,
    local_x_min: float,
    local_y_max: float,
) -> np.ndarray:
    """Convert a 2D pixel bounding box back to 3D coordinates.

    bbox_px: [x1, y1, x2, y2] in pixel coordinates.
    Returns: 4x3 array of 3D corner points (bottom-left, bottom-right,
             top-right, top-left when viewed from outside).
    """
    x1_px, y1_px, x2_px, y2_px = bbox_px

    # Inverse of: u = (x' - x_min) / sigma, v = (y_max - y') / sigma
    local_x1 = x1_px * sigma + local_x_min
    local_x2 = x2_px * sigma + local_x_min
    local_y1 = local_y_max - y2_px * sigma  # bottom (lower y in image = higher v)
    local_y2 = local_y_max - y1_px * sigma  # top

    # 4 corners in local coords (x', y') → 3D
    corners_local = [
        (local_x1, local_y1),  # bottom-left
        (local_x2, local_y1),  # bottom-right
        (local_x2, local_y2),  # top-right
        (local_x1, local_y2),  # top-left
    ]

    corners_3d = np.zeros((4, 3))
    for i, (lx, ly) in enumerate(corners_local):
        corners_3d[i] = origin + lx * x_axis + ly * y_axis

    return corners_3d


def filter_detections(
    detections: list[dict],
    wall_z_min: float,
    wall_z_max: float,
) -> list[dict]:
    """Postprocess detections: filter by area and elevation.

    - Remove openings with area outside [MIN, MAX] thresholds.
    - Re-classify: if bottom of opening is near wall bottom → door.
    - Doors at high elevation → reclassify as window.
    """
    filtered = []
    for det in detections:
        corners = det["corners_3d"]  # 4x3
        # Compute area from 3D corners
        v1 = corners[1] - corners[0]
        v2 = corners[3] - corners[0]
        area = np.linalg.norm(np.cross(v1, v2))

        if area < MIN_OPENING_AREA_M2 or area > MAX_OPENING_AREA_M2:
            continue

        # Elevation check
        opening_z_min = corners[:, 2].min()
        opening_z_max = corners[:, 2].max()
        height_above_ground = opening_z_min - wall_z_min

        label = det["label"]
        if label == "door" and height_above_ground > 2.0:
            label = "window"  # doors don't float
        if label == "window" and height_above_ground < DOOR_MAX_ELEVATION_M:
            # Low windows could be doors, but keep label from model
            pass

        det_out = {**det, "label": label, "area_m2": area}
        filtered.append(det_out)

    # NMS: suppress overlapping same-label detections by IoU
    filtered = _nms_by_iou(filtered)

    return filtered


IOU_THRESHOLD = 0.3  # suppress overlapping boxes above this IoU


def _box_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _nms_by_iou(
    detections: list[dict], iou_threshold: float = IOU_THRESHOLD
) -> list[dict]:
    """Cross-class NMS: suppress lower-confidence boxes that overlap above
    iou_threshold with a higher-confidence one, regardless of label."""
    if len(detections) <= 1:
        return detections

    # Sort by confidence descending
    dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    keep = []
    for det in dets:
        suppressed = False
        for kept in keep:
            if _box_iou(det["bbox"], kept["bbox"]) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            keep.append(det)
    return keep


def build_opening_polygon_3d(
    corners_3d: np.ndarray, normal: np.ndarray, depth: float = INSET_DEPTH
) -> tuple[list[list[float]], list[list[float]]]:
    """Create an opening's outer ring (on facade) and inset ring (recessed).

    Returns (outer_ring, inner_ring) each as list of [x,y,z] coordinate lists.
    The outer ring lies on the wall plane, the inner ring is recessed by `depth`
    along the inward normal.
    """
    outer = corners_3d.tolist()
    outer.append(outer[0])  # close ring

    inward = -normal * depth
    inner_corners = corners_3d + inward
    inner = inner_corners.tolist()
    inner.append(inner[0])

    return outer, inner


def wall_polygon_2d_local(
    wall_coords_3d: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    origin: np.ndarray,
) -> Polygon:
    """Project wall 3D coordinates to 2D in the facade's local coordinate system."""
    diffs = wall_coords_3d - origin
    local_x = diffs @ x_axis
    local_y = diffs @ y_axis
    return Polygon(zip(local_x, local_y))


def cut_openings_in_wall(
    wall_coords_3d: np.ndarray,
    openings_corners_3d: list[np.ndarray],
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    origin: np.ndarray,
) -> list[list[list[float]]]:
    """Cut opening rectangles from a wall polygon, return modified wall rings.

    Works in 2D local coords, then reprojects to 3D.
    Returns list of rings (each ring is a list of [x,y,z] points, closed).
    """
    # Project wall to 2D
    wall_2d = wall_polygon_2d_local(wall_coords_3d, x_axis, y_axis, origin)

    # Project each opening to 2D and subtract
    result = wall_2d
    for corners_3d in openings_corners_3d:
        diffs = corners_3d - origin
        lx = diffs @ x_axis
        ly = diffs @ y_axis
        opening_2d = Polygon(zip(lx, ly))
        if opening_2d.is_valid and result.is_valid:
            result = result.difference(opening_2d)

    # Convert back to 3D
    rings_3d = []
    if result.is_empty:
        return rings_3d

    polys = [result] if result.geom_type == "Polygon" else list(result.geoms)
    for poly in polys:
        if poly.geom_type != "Polygon":
            continue
        for ring in [poly.exterior, *poly.interiors]:
            coords_2d = np.array(ring.coords)
            ring_3d = []
            for lx, ly in coords_2d:
                pt = origin + lx * x_axis + ly * y_axis
                ring_3d.append(pt.tolist())
            rings_3d.append(ring_3d)

    return rings_3d


GPKG_TO_CITYJSON_TYPE = {
    "WALLSURFACE": "WallSurface",
    "ROOFSURFACE": "RoofSurface",
    "GROUNDSURFACE": "GroundSurface",
}


def build_cityjson(
    facade_results: list[dict],
    output_path: str | Path,
    background_walls: list[dict] | None = None,
    other_surfaces: list[dict] | None = None,
) -> None:
    """Build a CityJSON 1.1 file from facade detection results.

    facade_results: list of dicts, each with keys:
        - busolid_id, wall_coords_3d, normal, x_axis, y_axis, z_axis,
          origin, detections (list of dicts with corners_3d, label, confidence)
    background_walls: optional list of dicts with busolid_id, wall_coords_3d
        for remaining walls not processed by DINO (plain WallSurface).
    other_surfaces: optional list of dicts with busolid_id, wall_coords_3d, type
        for non-wall surfaces (RoofSurface, GroundSurface).
    """
    output_path = Path(output_path)

    # CityJSON uses integer vertices with a transform (scale + translate)
    # We collect all vertices, then compute the transform
    all_vertices_float = []
    city_objects = {}

    # Group facades by building
    buildings: dict[str, list[int]] = {}
    for i, fr in enumerate(facade_results):
        bid = str(fr["busolid_id"])
        buildings.setdefault(bid, []).append(i)

    # Group background walls by building
    bg_buildings: dict[str, list[int]] = {}
    if background_walls:
        for i, bw in enumerate(background_walls):
            bid = str(bw["busolid_id"])
            bg_buildings.setdefault(bid, []).append(i)

    # Group other surfaces (roof, ground) by building
    other_buildings: dict[str, list[int]] = {}
    if other_surfaces:
        for i, os_ in enumerate(other_surfaces):
            bid = str(os_["busolid_id"])
            other_buildings.setdefault(bid, []).append(i)

    def add_vertex(pt: list[float]) -> int:
        """Add a 3D point, return its index."""
        all_vertices_float.append(pt)
        return len(all_vertices_float) - 1

    for bid, facade_indices in buildings.items():
        surfaces = []
        semantics_surfaces = []
        semantics_values = []

        surface_idx = 0
        for fi in facade_indices:
            fr = facade_results[fi]
            wall_coords = fr["wall_coords_3d"]
            normal = fr["normal"]
            x_axis = fr["x_axis"]
            y_axis = fr["y_axis"]
            origin = fr["origin"]
            detections = fr.get("detections", [])

            # Collect opening corners for wall cutting
            opening_corners = [d["corners_3d"] for d in detections]

            # Cut openings from wall
            if opening_corners:
                wall_rings = cut_openings_in_wall(
                    wall_coords, opening_corners, x_axis, y_axis, origin
                )
            else:
                # No openings: use original wall as-is
                coords = wall_coords.tolist()
                if not np.allclose(coords[0], coords[-1]):
                    coords.append(coords[0])
                wall_rings = [coords]

            if wall_rings:
                # First ring is exterior, rest are holes
                boundaries = []
                for ring in wall_rings:
                    ring_indices = [add_vertex(pt) for pt in ring]
                    boundaries.append(ring_indices)

                surfaces.append(boundaries)
                semantics_surfaces.append({"type": "WallSurface"})
                semantics_values.append(surface_idx)
                surface_idx += 1

            # Add opening surfaces
            for det in detections:
                corners = det["corners_3d"]
                outer_ring, inner_ring = build_opening_polygon_3d(corners, normal)

                # Outer face (on wall plane)
                outer_indices = [add_vertex(pt) for pt in outer_ring]
                surfaces.append([outer_indices])

                sem_type = "Window" if det["label"] == "window" else "Door"
                semantics_surfaces.append({"type": sem_type})
                semantics_values.append(surface_idx)
                surface_idx += 1

        # Add background walls (filtered-out facades with no openings)
        if bid in bg_buildings and background_walls:
            for bwi in bg_buildings[bid]:
                bw = background_walls[bwi]
                coords = bw["wall_coords_3d"]
                if isinstance(coords, np.ndarray):
                    coords = coords.tolist()
                if len(coords) >= 3:
                    if not np.allclose(coords[0], coords[-1]):
                        coords.append(coords[0])
                    ring_indices = [add_vertex(pt) for pt in coords]
                    surfaces.append([ring_indices])
                    semantics_surfaces.append({"type": "WallSurface"})
                    semantics_values.append(surface_idx)
                    surface_idx += 1

        # Add other surfaces (roof, ground)
        if bid in other_buildings and other_surfaces:
            for osi in other_buildings[bid]:
                os_ = other_surfaces[osi]
                coords = os_["wall_coords_3d"]
                if isinstance(coords, np.ndarray):
                    coords = coords.tolist()
                sem_type = GPKG_TO_CITYJSON_TYPE.get(os_["type"], "WallSurface")
                if len(coords) >= 3:
                    if not np.allclose(coords[0], coords[-1]):
                        coords.append(coords[0])
                    ring_indices = [add_vertex(pt) for pt in coords]
                    surfaces.append([ring_indices])
                    semantics_surfaces.append({"type": sem_type})
                    semantics_values.append(surface_idx)
                    surface_idx += 1

        if not surfaces:
            continue

        # Build geometry
        geometry = {
            "type": "Solid",
            "lod": "3",
            "boundaries": [surfaces],  # Solid → Shell → Surfaces → Rings
            "semantics": {
                "surfaces": semantics_surfaces,
                "values": [semantics_values],
            },
        }

        obj_id = bid.rsplit("/", 1)[-1].replace(":", "_")
        city_objects[obj_id] = {
            "type": "Building",
            "attributes": {"busolid_id": bid},
            "geometry": [geometry],
        }

    # Add buildings that only have background walls / other surfaces (no DINO facades)
    all_extra_bids = set(bg_buildings.keys()) | set(other_buildings.keys())
    for bid in all_extra_bids:
        if bid in buildings:
            continue  # already handled above
        surfaces = []
        semantics_surfaces = []
        semantics_values = []
        surface_idx = 0
        # Background walls
        if bid in bg_buildings and background_walls:
            for bwi in bg_buildings[bid]:
                bw = background_walls[bwi]
                coords = bw["wall_coords_3d"]
                if isinstance(coords, np.ndarray):
                    coords = coords.tolist()
                if len(coords) >= 3:
                    if not np.allclose(coords[0], coords[-1]):
                        coords.append(coords[0])
                    ring_indices = [add_vertex(pt) for pt in coords]
                    surfaces.append([ring_indices])
                    semantics_surfaces.append({"type": "WallSurface"})
                    semantics_values.append(surface_idx)
                    surface_idx += 1
        # Other surfaces (roof, ground)
        if bid in other_buildings and other_surfaces:
            for osi in other_buildings[bid]:
                os_ = other_surfaces[osi]
                coords = os_["wall_coords_3d"]
                if isinstance(coords, np.ndarray):
                    coords = coords.tolist()
                sem_type = GPKG_TO_CITYJSON_TYPE.get(os_["type"], "WallSurface")
                if len(coords) >= 3:
                    if not np.allclose(coords[0], coords[-1]):
                        coords.append(coords[0])
                    ring_indices = [add_vertex(pt) for pt in coords]
                    surfaces.append([ring_indices])
                    semantics_surfaces.append({"type": sem_type})
                    semantics_values.append(surface_idx)
                    surface_idx += 1
        if surfaces:
            geometry = {
                "type": "Solid",
                "lod": "3",
                "boundaries": [surfaces],
                "semantics": {
                    "surfaces": semantics_surfaces,
                    "values": [semantics_values],
                },
            }
            obj_id = bid.rsplit("/", 1)[-1].replace(":", "_")
            city_objects[obj_id] = {
                "type": "Building",
                "attributes": {"busolid_id": bid},
                "geometry": [geometry],
            }

    # Compute transform: translate to reduce coordinate magnitude
    if not all_vertices_float:
        print("No vertices to write.")
        return

    verts = np.array(all_vertices_float)
    translate = verts.min(axis=0).tolist()
    scale = [0.001, 0.001, 0.001]  # millimetre precision

    # Convert to integer vertices
    vertices_int = []
    for v in all_vertices_float:
        vertices_int.append([
            round((v[0] - translate[0]) / scale[0]),
            round((v[1] - translate[1]) / scale[1]),
            round((v[2] - translate[2]) / scale[2]),
        ])

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "transform": {
            "scale": scale,
            "translate": translate,
        },
        "CityObjects": city_objects,
        "vertices": vertices_int,
        "metadata": {
            "referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/31370",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(cityjson, f, indent=2)

    n_buildings = len(city_objects)
    n_openings = sum(
        1 for fr in facade_results for d in fr.get("detections", [])
    )
    n_bg_walls = len(background_walls) if background_walls else 0
    n_other = len(other_surfaces) if other_surfaces else 0
    print(f"CityJSON written to {output_path}")
    print(f"  {n_buildings} buildings, {n_openings} openings, "
          f"{n_bg_walls} background walls, {n_other} other surfaces, "
          f"{len(vertices_int)} vertices")
