"""IRIS-style convex free-space polytope around a seed point, avoiding obstacle polytopes.

Given a seed point `seed` (e.g. the drone's position), a workspace bounding box [lo, hi],
and a list of convex obstacle Polytopes, iteratively computes a convex obstacle-free region
F = {x : C x <= d} by:
  1. Finding separating hyperplanes from the current ball centre to each obstacle polytope.
  2. Finding the maximum-radius inscribed ball (Chebyshev centre) of the free-space polytope.
"""

import numpy as np

from polytope3d.polytope import DegenerateGeometry, Polytope
from polytope3d.safety import point_to_polytope_distance


def _obstacle_already_separated(
    obs: Polytope, planes_a: list[np.ndarray], planes_b: list[float]
) -> bool:
    """True if every vertex of `obs` already lies on the outside of at least one existing plane."""
    if not planes_a:
        return False
    verts = obs.vertices()
    for a, b in zip(planes_a, planes_b):
        if np.all(verts @ a >= b - 1e-6):
            return True
    return False


def inflate_free_space(
    seed,
    obstacles: list[Polytope],
    bounds_lo=(-3.0, -2.0, 0.0),
    bounds_hi=(3.0, 2.0, 6.0),
    max_iters: int = 5,
    tol: float = 1e-3,
) -> Polytope:
    """Compute a convex obstacle-free polytope containing `seed` inside [bounds_lo, bounds_hi].

    Raises ValueError if `seed` is outside the bounds or inside an obstacle.
    """
    seed_arr = np.asarray(seed, dtype=np.float64)
    centre = seed_arr.copy()
    lo = np.asarray(bounds_lo, dtype=np.float64)
    hi = np.asarray(bounds_hi, dtype=np.float64)
    if centre.shape != (3,) or lo.shape != (3,) or hi.shape != (3,) or np.any(lo >= hi):
        raise ValueError("seed, bounds_lo, bounds_hi must be 3-vectors with bounds_lo < bounds_hi")
    if np.any(centre <= lo) or np.any(centre >= hi):
        raise ValueError("seed must lie strictly inside [bounds_lo, bounds_hi]")

    for obs in obstacles:
        if obs.distance_lower_bound(centre) <= 1e-6:
            raise ValueError("seed lies inside or on the boundary of an obstacle")

    box_a = np.vstack([np.eye(3), -np.eye(3)])
    box_b = np.concatenate([hi, -lo])

    best_poly = None
    best_radius = -1.0

    for _ in range(max_iters):
        dists_and_pts = []
        for obs in obstacles:
            d, closest = point_to_polytope_distance(centre, obs)
            dists_and_pts.append((d, closest, obs))
        dists_and_pts.sort(key=lambda item: item[0])

        sep_a: list[np.ndarray] = []
        sep_b: list[float] = []
        for d, closest, obs in dists_and_pts:
            if d <= 1e-9:
                continue
            if _obstacle_already_separated(obs, sep_a, sep_b):
                continue
            normal = (closest - centre) / d
            offset = float(normal @ closest)
            if normal @ seed_arr > offset - 1e-6:
                # Fall back to separating from `seed` directly so `seed` stays inside AND `obs` stays excluded.
                d_s, closest_s = point_to_polytope_distance(seed_arr, obs)
                normal = (closest_s - seed_arr) / d_s
                offset = float(normal @ closest_s)
            sep_a.append(normal)
            sep_b.append(offset)

        A = np.vstack([box_a, *sep_a]) if sep_a else box_a.copy()
        b = np.concatenate([box_b, sep_b]) if sep_b else box_b.copy()
        poly = Polytope(A, b, method="iris")
        try:
            new_centre, radius = poly.interior_point()
        except DegenerateGeometry:
            break
        if radius > best_radius:
            best_radius = radius
            best_poly = poly
        if radius - best_radius < tol and np.linalg.norm(new_centre - centre) < tol:
            break
        centre = new_centre

    if best_poly is None:
        raise DegenerateGeometry("could not inflate a non-degenerate free-space polytope")
    return best_poly
