"""Too-close check: exact Euclidean distance from a reference point to each convex polytope."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from polytope3d.polytope import Polytope


@dataclass(frozen=True, eq=False)
class SafetyHit:
    """One polytope that came within the warning threshold."""

    obstacle_id: int
    part_id: int
    method: str
    distance: float
    clearance: float
    closest_point: np.ndarray


@dataclass(frozen=True, eq=False)
class SafetyReport:
    """Result of checking a set of polytopes against a distance threshold.

    `min_distance` and `min_clearance` are exact whenever at least one polytope is within
    the lower-bound cutoff; if every polytope was skipped as safely far, they hold the
    conservative lower bound from the skipped polytopes (or inf if there are none).
    """

    too_close: bool
    min_distance: float
    min_clearance: float
    hits: tuple[SafetyHit, ...]
    exact_checks: int
    skipped_by_bound: int


def point_to_polytope_distance(point, poly: Polytope) -> tuple[float, np.ndarray]:
    """Exact Euclidean distance from `point` to convex polytope {x : A x <= b}.

    Returns (distance_m, closest_point). If `point` is inside the polytope, returns (0.0, point).
    Solves the 3-variable convex QP: min 0.5 * ||x - p||^2  subject to  A x <= b.
    """
    p = np.asarray(point, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("point must be a finite 3-vector")

    if poly.distance_lower_bound(p) <= 1e-9:
        return 0.0, p.copy()

    x0, _ = poly.interior_point()
    A, b = poly.A, poly.b

    def objective(x):
        diff = x - p
        return 0.5 * float(diff @ diff)

    def gradient(x):
        return x - p

    res = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda _: -A},
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not res.success and np.max(A @ res.x - b) > 1e-5:
        raise RuntimeError(f"distance solver failed: {res.message}")
    closest = res.x
    return float(np.linalg.norm(closest - p)), closest


def check_too_close(
    polytopes,
    threshold: float,
    *,
    origin=(0.0, 0.0, 0.0),
    body_radius: float = 0.0,
) -> SafetyReport:
    """Check whether any polytope comes within `threshold` metres of a sphere of radius
    `body_radius` centred at `origin` (default: the camera origin).

    Uses the cheap half-space lower bound first: a polytope whose lower bound already exceeds
    `threshold + body_radius` is guaranteed safe and skips the exact QP. Hits are sorted
    nearest-first. Polytopes are checked as given (including any margin already applied).
    """
    if threshold < 0 or body_radius < 0:
        raise ValueError("threshold and body_radius must be >= 0")
    p = np.asarray(origin, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("origin must be a finite 3-vector")

    cutoff = threshold + body_radius
    hits: list[SafetyHit] = []
    min_dist = float("inf")
    exact_checks = 0
    skipped = 0

    for poly in polytopes:
        lb = poly.distance_lower_bound(p)
        if lb > cutoff:
            skipped += 1
            min_dist = min(min_dist, lb)
            continue
        exact_checks += 1
        dist, closest = point_to_polytope_distance(p, poly)
        min_dist = min(min_dist, dist)
        clearance = max(0.0, dist - body_radius)
        if clearance <= threshold:
            hits.append(
                SafetyHit(
                    obstacle_id=poly.obstacle_id,
                    part_id=poly.part_id,
                    method=poly.method,
                    distance=dist,
                    clearance=clearance,
                    closest_point=closest,
                )
            )

    hits.sort(key=lambda h: h.distance)
    min_clearance = max(0.0, min_dist - body_radius) if np.isfinite(min_dist) else float("inf")
    return SafetyReport(
        too_close=bool(hits),
        min_distance=min_dist,
        min_clearance=min_clearance,
        hits=tuple(hits),
        exact_checks=exact_checks,
        skipped_by_bound=skipped,
    )
