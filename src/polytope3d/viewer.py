"""3D laptop viewer helpers (Open3D) for inspecting point clouds, polytopes, and safety hits."""

import numpy as np
from scipy.spatial import ConvexHull

from polytope3d.polytope import Polytope

# Distinct RGB colours (0..1) cycled per obstacle; bright red is reserved for too-close hits.
OBSTACLE_COLORS = (
    (0.12, 0.47, 0.71),
    (0.17, 0.63, 0.17),
    (1.00, 0.50, 0.05),
    (0.58, 0.40, 0.74),
    (0.09, 0.75, 0.81),
    (0.89, 0.47, 0.76),
)
ALERT_COLOR = (0.95, 0.10, 0.10)
FLOOR_COLOR = (0.70, 0.70, 0.70)


def polytope_wireframe(poly: Polytope) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices (V, 3), edges (E, 2)) for drawing a clean polytope wireframe.

    Drops interior diagonals shared by coplanar triangles so flat faces have no diagonal clutter.
    Pure NumPy/SciPy so it can be unit-tested without a GUI display.
    """
    verts = poly.vertices()
    hull = ConvexHull(verts)
    normals = hull.equations[:, :3]
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(hull.simplices):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(min(u, v)), int(max(u, v)))
            edge_faces.setdefault(key, []).append(fi)
    edges = [
        e
        for e, faces in edge_faces.items()
        if len(faces) < 2 or float(normals[faces[0]] @ normals[faces[1]]) < 1.0 - 1e-4
    ]
    return verts, np.array(sorted(edges), dtype=np.int32)


def build_open3d_geometries(
    result,
    method: str,
    *,
    floor_points: np.ndarray | None = None,
    too_close_ids: set[tuple[int, int]] | None = None,
):
    """Build Open3D PointCloud and LineSet objects for one PipelineResult."""
    import open3d as o3d

    too_close_ids = too_close_ids or set()
    geoms = [o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)]

    if floor_points is not None and len(floor_points) > 0:
        pcd_floor = o3d.geometry.PointCloud()
        pcd_floor.points = o3d.utility.Vector3dVector(floor_points.astype(np.float64))
        pcd_floor.paint_uniform_color(FLOOR_COLOR)
        geoms.append(pcd_floor)

    for obs in result.obstacles:
        base_color = OBSTACLE_COLORS[obs.id % len(OBSTACLE_COLORS)]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(obs.points.astype(np.float64))
        pcd.paint_uniform_color(base_color)
        geoms.append(pcd)

        for poly in obs.polytopes.get(method, []):
            verts, edges = polytope_wireframe(poly)
            color = ALERT_COLOR if (poly.obstacle_id, poly.part_id) in too_close_ids else base_color
            ls = o3d.geometry.LineSet()
            ls.points = o3d.utility.Vector3dVector(verts)
            ls.lines = o3d.utility.Vector2iVector(edges)
            ls.paint_uniform_color(color)
            geoms.append(ls)

    return geoms
