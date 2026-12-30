"""Point-cloud cleanup: depth-edge filter, workspace crop, voxel downsampling, outlier removal, floor/ceiling removal."""

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from polytope3d.contracts import DepthFrame, Plane
from polytope3d.polytope import Polytope


def filter_depth_edges(frame: DepthFrame, max_jump_m: float = 0.08) -> DepthFrame:
    """Mask pixels adjacent to a depth discontinuity > max_jump_m (metres) to NaN.

    Removes flying-pixel bridges between foreground and background objects in 2D image
    space before 3D projection. Works on both live frames and recorded .npz DepthFrames.
    """
    if max_jump_m <= 0:
        return frame
    d = frame.depth.astype(np.float32, copy=True)
    valid = np.isfinite(d) & (d > 0)
    edge = np.zeros(d.shape, dtype=bool)
    h_both = valid[:, :-1] & valid[:, 1:]
    h_jump = h_both & (np.abs(d[:, :-1] - d[:, 1:]) > max_jump_m)
    edge[:, :-1] |= h_jump
    edge[:, 1:] |= h_jump
    v_both = valid[:-1, :] & valid[1:, :]
    v_jump = v_both & (np.abs(d[:-1, :] - d[1:, :]) > max_jump_m)
    edge[:-1, :] |= v_jump
    edge[1:, :] |= v_jump
    d[edge] = np.nan
    return replace(frame, depth=d)


def crop_to_workspace(points, lo, hi):
    """Keep points inside the axis-aligned box [lo, hi] (camera frame, metres)."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if lo.shape != (3,) or hi.shape != (3,) or np.any(lo >= hi):
        raise ValueError("lo and hi must be 3-vectors with lo < hi")
    keep = np.all((points >= lo) & (points <= hi), axis=1)
    return points[keep]


def voxel_downsample(points, voxel_size, min_points=1):
    """Replace all points inside each cubic voxel by their centroid. Returns float32.

    Voxels with fewer than `min_points` raw points are dropped (kills isolated stereo speckles).
    """
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    if min_points < 1:
        raise ValueError("min_points must be >= 1")
    if len(points) == 0:
        return points
    cell = np.floor(points / voxel_size).astype(np.int64)
    cell -= cell.min(axis=0)
    dims = cell.max(axis=0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) > 2.0**62:
        raise ValueError("voxel_size too small for the extent of the cloud")
    flat = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.stack(
        [np.bincount(inverse, weights=points[:, k], minlength=len(counts)) for k in range(3)],
        axis=1,
    )
    centroids = (sums / counts[:, None]).astype(np.float32)
    if min_points > 1:
        centroids = centroids[counts >= min_points]
    return centroids


def remove_statistical_outliers(points, k=16, std_ratio=2.0, range_normalized=False):
    """Drop points whose mean distance to their k nearest neighbours is unusually large."""
    if k < 1 or std_ratio <= 0:
        raise ValueError("k must be >= 1 and std_ratio > 0")
    if len(points) <= k:
        return points
    dist, _ = cKDTree(points).query(points, k=k + 1)
    mean_dist = dist[:, 1:].mean(axis=1)
    if range_normalized:
        mean_dist = mean_dist / np.maximum(np.linalg.norm(points, axis=1), 1e-6)
    limit = mean_dist.mean() + std_ratio * mean_dist.std()
    return points[mean_dist <= limit]


def _tolerance(points, threshold, threshold_per_z2):
    return threshold + threshold_per_z2 * points[:, 2].astype(np.float64) ** 2


def _least_squares_plane(points, up):
    """Best-fit plane through points: normal = direction of least variance."""
    centroid = points.mean(axis=0)
    centred = points - centroid
    _, vectors = np.linalg.eigh(centred.T @ centred)
    normal = vectors[:, 0]
    if normal @ up < 0:
        normal = -normal
    return Plane(normal=normal, d=float(-normal @ centroid))


def fit_floor_plane(
    points,
    threshold=0.02,
    threshold_per_z2=0.0,
    iterations=200,
    max_tilt_deg=30.0,
    up=(0.0, -1.0, 0.0),
    seed=0,
):
    """Fit a plane with RANSAC whose normal is within max_tilt_deg of `up`, refined by least squares."""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    if len(points) < 3:
        raise ValueError("need at least 3 points")
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    cos_limit = np.cos(np.radians(max_tilt_deg))
    rng = np.random.default_rng(seed)
    pts = points.astype(np.float64)
    tol = _tolerance(points, threshold, threshold_per_z2)

    best_mask, best_count = None, 2
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), size=3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9 or abs(normal @ up) / length < cos_limit:
            continue
        normal /= length
        mask = np.abs(pts @ normal - normal @ a) <= tol
        count = int(mask.sum())
        if count > best_count:
            best_mask, best_count = mask, count
    if best_mask is None:
        raise ValueError("no acceptable floor plane found")

    return _least_squares_plane(pts[best_mask], up)


def split_by_plane(points, plane, threshold=0.02, threshold_per_z2=0.0):
    """Split points into (above, on_plane, below) using signed distance to the plane."""
    dist = plane.signed_distance(points.astype(np.float64))
    tol = _tolerance(points, threshold, threshold_per_z2)
    return points[dist > tol], points[np.abs(dist) <= tol], points[dist < -tol]


def plane_slab_polytope(
    plane: Plane, inliers: np.ndarray, obstacle_id: int, thickness: float = 0.02
) -> Polytope:
    """Build a thin 6-plane box polytope aligned to `plane`, bounded to the sensed `inliers`."""
    n = np.asarray(plane.normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    pts = inliers.astype(np.float64)
    pu = pts @ u
    pv = pts @ v
    n_mid = -float(plane.d)
    half = max(thickness * 0.5, 0.005)

    A = np.vstack([n, -n, u, -u, v, -v])
    b = np.array(
        [
            n_mid + half,
            -(n_mid - half),
            float(pu.max()),
            -float(pu.min()),
            float(pv.max()),
            -float(pv.min()),
        ],
        dtype=np.float64,
    )
    return Polytope(A=A, b=b, method="plane_slab", obstacle_id=obstacle_id, part_id=0)
