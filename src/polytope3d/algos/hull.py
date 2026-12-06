"""Full convex hull via SciPy/Qhull: the tightest single convex enclosure of the points."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from polytope3d.polytope import DegenerateGeometry, Polytope, check_points


def _positively_span(normals, tol=1e-9):
    """True if the normals positively span R^3, i.e. the planes bound a finite region: the
    origin lies strictly inside the convex hull of the normals."""
    if len(normals) < 4:
        return False
    try:
        hull = ConvexHull(normals)
    except QhullError:
        return False
    return bool(np.all(hull.equations[:, 3] < -tol))


def fit_hull(points, obstacle_id=0, decimals=4):
    """Convex hull as a Polytope. Near-duplicate facet planes are merged, and every offset
    is recomputed from the points so containment holds exactly. For a very thin cluster the
    merge can leave planes that no longer bound it; then every Qhull facet is kept instead.

    Raises DegenerateGeometry for fewer than 4 points or points that are flat or collinear.
    """
    pts = check_points(points, min_count=4)
    try:
        hull = ConvexHull(pts)
    except QhullError as exc:
        raise DegenerateGeometry("points are flat, collinear or otherwise degenerate") from exc
    normals = hull.equations[:, :3]
    _, first = np.unique(np.round(normals, decimals), axis=0, return_index=True)
    A = normals[np.sort(first)]
    if not _positively_span(A):
        A = normals
    b = (pts @ A.T).max(axis=0)
    return Polytope(A, b, method="hull", obstacle_id=obstacle_id, n_points=len(pts))
