"""3D Alignment Viewer: LoD2.2 building faces + mobile LiDAR point cloud.

Filters both datasets to their 2D bounding-box intersection so only the
overlapping region is loaded into the viewer. Removes internal (party) walls.
"""

import numpy as np
import laspy
import pyvista as pv
import shapely

from preprocess import (
    filter_internal_walls,
    filter_walls_to_extent,
    filter_walls_without_lidar_support,
    load_wall_surfaces,
)

# ── Configuration ──────────────────────────────────────────────────────────
GPKG_PATH = "gpkg/UrbISBuildings3D_21009.gpkg"
LAZ_PATH = "Tulipe_Merged.laz"
POINT_SUBSAMPLE = 10  # keep every Nth point
BBOX_PADDING = 1.0  # metres of padding around the intersection box
WALL_COLOR = [0.87, 0.81, 0.70]  # beige

# ── Load point cloud ─────────────────────────────────────────────────────
print(f"Loading point cloud from {LAZ_PATH} (subsample 1/{POINT_SUBSAMPLE})...")
las = laspy.read(LAZ_PATH)
idx = np.arange(0, len(las.points), POINT_SUBSAMPLE)
xyz = np.column_stack([las.x[idx], las.y[idx], las.z[idx]])
print(f"  {len(xyz)} points after subsampling")

# ── Load and filter walls using shared module ─────────────────────────────
walls = load_wall_surfaces(GPKG_PATH)
walls = filter_walls_to_extent(walls, xyz)
walls = filter_internal_walls(walls)
#walls = filter_walls_without_lidar_support(walls, xyz)

# ── Compute filtered faces 2D extent and filter points ────────────────────
all_face_coords = [w["coords_3d"] for w in walls if len(w["coords_3d"]) >= 3]

laz_xmin, laz_ymin = xyz[:, 0].min(), xyz[:, 1].min()
laz_xmax, laz_ymax = xyz[:, 0].max(), xyz[:, 1].max()

if all_face_coords:
    face_pts = np.vstack(all_face_coords)
    face_xmin, face_ymin = face_pts[:, 0].min(), face_pts[:, 1].min()
    face_xmax, face_ymax = face_pts[:, 0].max(), face_pts[:, 1].max()

    # Intersection bbox
    int_xmin = max(laz_xmin, face_xmin) - BBOX_PADDING
    int_ymin = max(laz_ymin, face_ymin) - BBOX_PADDING
    int_xmax = min(laz_xmax, face_xmax) + BBOX_PADDING
    int_ymax = min(laz_ymax, face_ymax) + BBOX_PADDING

    print(f"  Intersection bbox: X[{int_xmin:.1f}, {int_xmax:.1f}] Y[{int_ymin:.1f}, {int_ymax:.1f}]")

    pt_mask = (
        (xyz[:, 0] >= int_xmin) & (xyz[:, 0] <= int_xmax) &
        (xyz[:, 1] >= int_ymin) & (xyz[:, 1] <= int_ymax)
    )
    xyz = xyz[pt_mask]
    idx_filtered = idx[pt_mask]  # for RGB lookup
    print(f"  {len(xyz)} points within intersection bbox")
else:
    idx_filtered = idx

# ── Convert faces to pyvista meshes ───────────────────────────────────────
print("Converting faces to meshes...")

mesh_points: list[np.ndarray] = []
mesh_faces: list[list[int]] = []
v_offset = 0

for w in walls:
    poly = w["polygon"]
    coords = shapely.get_coordinates(poly.exterior, include_z=True)
    if len(coords) < 3:
        continue
    if np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    n = len(coords)
    if n < 3:
        continue

    for i in range(1, n - 1):
        mesh_faces.append([3, v_offset, v_offset + i, v_offset + i + 1])
    mesh_points.append(coords)
    v_offset += n

if mesh_points:
    pts = np.vstack(mesh_points)
    fcs = np.hstack(mesh_faces).astype(np.int64)
    wall_mesh = pv.PolyData(pts, fcs)
    print(f"  {wall_mesh.n_cells} triangles")
else:
    wall_mesh = None

# ── Build point cloud with RGB ────────────────────────────────────────────
has_rgb = hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue")
if has_rgb:
    r = las.red[idx_filtered].astype(np.float32)
    g = las.green[idx_filtered].astype(np.float32)
    b = las.blue[idx_filtered].astype(np.float32)
    max_val = max(r.max(), g.max(), b.max(), 1.0)
    rgb = np.column_stack([r, g, b]) / max_val
    print("  Using RGB colours from point cloud")
else:
    rgb = None
    print("  No RGB; will colour by elevation")

cloud = pv.PolyData(xyz)
if rgb is not None:
    cloud["RGB"] = (rgb * 255).astype(np.uint8)
else:
    cloud["Elevation"] = xyz[:, 2]

# ── Visualise ─────────────────────────────────────────────────────────────
print("Opening 3D viewer...")
plotter = pv.Plotter()
plotter.set_background("white")

if wall_mesh is not None:
    plotter.add_mesh(wall_mesh, color=WALL_COLOR, opacity=0.7, label="External Walls")

if rgb is not None:
    plotter.add_mesh(cloud, scalars="RGB", rgb=True, point_size=1.5,
                     render_points_as_spheres=False, label="Point Cloud")
else:
    plotter.add_mesh(cloud, scalars="Elevation", cmap="viridis", point_size=1.5,
                     render_points_as_spheres=False, label="Point Cloud")

plotter.add_legend()
plotter.show()
