"""Algorithm 7 (bonus): V-HACD-style approximate convex decomposition for concave obstacles.

Unlike `split_obb` (which cuts only at the centroid and fits OBBs), this checks voxelised
concavity first, searches multiple quantile cut planes along each PCA axis to find the cut
that minimises total child hull volume, and fits each resulting part with a simplified hull.
"""

from dataclasses import replace

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from polytope3d.algos.hull_simple import fit_hull_simplified
from polytope3d.algos.obb import pca_axes
from polytope3d.polytope import DegenerateGeometry, check_points

_CUT_QUANTILES = (0.25, 0.4, 0.5, 0.6, 0.75)


def _hull_volume(pts: np.ndarray) -> float:
    try:
        return float(ConvexHull(pts).volume)
    except QhullError:
        return 0.0


def _voxel_concavity(pts: np.ndarray, hull_vol: float, voxel_size: float) -> float:
    """Estimate concavity in [0, 1] as 1 - (occupied voxel volume / convex hull volume)."""
    if hull_vol <= 1e-12:
        return 0.0
    cells = np.floor(pts / voxel_size).astype(np.int64)
    n_occ = len(np.unique(cells, axis=0))
    occ_vol = n_occ * (voxel_size**3)
    return max(0.0, 1.0 - occ_vol / hull_vol)


def _best_vhacd_cut(pts: np.ndarray, min_points: int):
    """Search quantile planes along the 3 PCA axes; return the cut with minimum child hull volume."""
    axes = pca_axes(pts)
    best = None
    for k in range(3):
        proj = pts @ axes[:, k]
        for q in _CUT_QUANTILES:
            thresh = float(np.quantile(proj, q))
            right_mask = proj > thresh
            left, right = pts[~right_mask], pts[right_mask]
            if len(left) < min_points or len(right) < min_points:
                continue
            v_left, v_right = _hull_volume(left), _hull_volume(right)
            if v_left <= 1e-12 or v_right <= 1e-12:
                continue
            total = v_left + v_right
            if best is None or total < best[0]:
                best = (total, left, right)
    return best


def _decompose(
    pts: np.ndarray,
    depth: int,
    max_depth: int,
    min_points: int,
    concavity_tol: float,
    improvement: float,
    voxel_size: float,
) -> list[np.ndarray]:
    hull_vol = _hull_volume(pts)
    if depth >= max_depth or len(pts) < 2 * min_points:
        return [pts]
    if _voxel_concavity(pts, hull_vol, voxel_size) <= concavity_tol:
        return [pts]
    best = _best_vhacd_cut(pts, min_points)
    if best is None or best[0] >= improvement * hull_vol:
        return [pts]
    _, left, right = best
    return _decompose(
        left, depth + 1, max_depth, min_points, concavity_tol, improvement, voxel_size
    ) + _decompose(
        right, depth + 1, max_depth, min_points, concavity_tol, improvement, voxel_size
    )


def fit_vhacd(
    points,
    obstacle_id: int = 0,
    max_depth: int = 3,
    min_points: int = 30,
    concavity_tol: float = 0.25,
    improvement: float = 0.85,
    voxel_size: float = 0.05,
    max_planes_per_part: int = 16,
):
    """V-HACD-style concave decomposition returning a list of simplified convex hulls."""
    if max_depth < 0 or min_points < 4 or not 0 < improvement <= 1 or voxel_size <= 0:
        raise ValueError("invalid V-HACD parameters")
    pts = check_points(points, min_count=4)
    chunks = _decompose(pts, 0, max_depth, min_points, concavity_tol, improvement, voxel_size)
    parts = []
    for idx, chunk in enumerate(chunks):
        try:
            poly = fit_hull_simplified(
                chunk, obstacle_id=obstacle_id, max_planes=max_planes_per_part
            )
            parts.append(replace(poly, method="vhacd", obstacle_id=obstacle_id, part_id=idx))
        except DegenerateGeometry:
            continue
    if not parts:
        raise DegenerateGeometry("all V-HACD parts were degenerate")
    return parts
