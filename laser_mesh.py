import numpy as np
import open3d as o3d
from pathlib import Path

# ---------------- Configuration ----------------
IN_NPY =  Path("visual-hull-godot/laser_points/laser_points.npy")
OUT_DIR = Path("visual-hull-godot/laser_points")
OUT_OBJ = OUT_DIR / "laser_mesh.obj"

OUTLIER_NEIGHBORS = 20        # statistical outlier removal
OUTLIER_STD_RATIO = 2.0       # lower = removes more
NORMAL_RADIUS = 0.01          # metres; neighbourhood used to estimate normals
NORMAL_MAX_NN = 30
POISSON_DEPTH = 8             # higher = more detail, slower (8-10 is typical)
TRIM_QUANTILE = 0.0           # drop this fraction of the least-supported vertices (0 = keep mesh closed)
# ------------------------------------------------

points = np.load(IN_NPY)
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
print(f"Loaded {len(points)} points")

# Remove stray points (reflections, noise).
pcd, _ = pcd.remove_statistical_outlier(OUTLIER_NEIGHBORS, OUTLIER_STD_RATIO)
print(f"{len(pcd.points)} points after outlier removal")

# Estimate normals, then point them away from the centroid.
pcd.estimate_normals(
    o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN)
)
pts = np.asarray(pcd.points)
normals = np.asarray(pcd.normals)
outward = pts - pts.mean(axis=0)
flip = np.einsum("ij,ij->i", normals, outward) < 0
normals[flip] *= -1
pcd.normals = o3d.utility.Vector3dVector(normals)

# Poisson reconstruction.
mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=POISSON_DEPTH
)

if TRIM_QUANTILE > 0:
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, TRIM_QUANTILE))

mesh.compute_vertex_normals()
mesh.triangle_normals = o3d.utility.Vector3dVector()   # OBJ can't store these; avoids the warning
print("Watertight:", mesh.is_watertight())

OUT_DIR.mkdir(parents=True, exist_ok=True)
o3d.io.write_triangle_mesh(str(OUT_OBJ), mesh)
print(f"Saved {len(mesh.vertices)} verts, {len(mesh.triangles)} tris to {OUT_OBJ}")
