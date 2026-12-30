"""End-to-end pipeline: DepthFrame -> edge filter -> floor/ceiling -> downsample -> outliers -> clusters -> polytopes."""

import time
from contextlib import contextmanager
from dataclasses import dataclass

from polytope3d.algos import ALGORITHMS, MULTI_ALGORITHMS
from polytope3d.clustering import (
    CLUSTER_METHODS,
    adaptive_dbscan_labels,
    cluster_indices,
    dbscan_labels,
    depth_cc_labels,
    euclidean_labels,
    hdbscan_labels,
    propagate_labels,
)
from polytope3d.polytope import DegenerateGeometry
from polytope3d.preprocessing import (
    filter_depth_edges,
    fit_floor_plane,
    plane_slab_polytope,
    remove_statistical_outliers,
    split_by_plane,
    voxel_downsample,
)
from polytope3d.reconstruction import depth_to_points

DEFAULT_ALGORITHMS = ("aabb", "obb", "kdop14", "kdop26", "hull", "hull_simple")

_POINT_CLUSTER_FNS = {
    "euclidean": euclidean_labels,
    "dbscan": dbscan_labels,
    "adaptive_dbscan": adaptive_dbscan_labels,
    "hdbscan": hdbscan_labels,
}


@dataclass(frozen=True)
class PipelineConfig:
    """All tunable settings in one place."""

    min_range: float = 0.3
    max_range: float = 6.0
    depth_edge_m: float = 0.0
    voxel_size: float = 0.03
    min_voxel_points: int = 1
    outlier_k: int = 16
    outlier_std_ratio: float = 2.0
    outlier_range_normalized: bool = False
    remove_floor: bool = True
    include_plane_slabs: bool = False
    floor_threshold: float = 0.02
    floor_threshold_per_z2: float = 0.0
    cluster_method: str = "euclidean"
    eps: float = 0.06
    min_points: int = 10
    algorithms: tuple = DEFAULT_ALGORITHMS
    margin: float = 0.0

    floor_up: tuple[float, float, float] = (0.0, -1.0, 0.0)
    floor_max_tilt_deg: float = 30.0

    def __post_init__(self):
        if not 0 < self.min_range < self.max_range:
            raise ValueError("need 0 < min_range < max_range")
        if (
            self.depth_edge_m < 0
            or self.voxel_size < 0
            or self.min_voxel_points < 1
            or self.eps <= 0
            or self.min_points < 1
            or self.margin < 0
        ):
            raise ValueError(
                "depth_edge_m >= 0, voxel_size >= 0, min_voxel_points >= 1, eps > 0, min_points >= 1 and margin >= 0 required"
            )
        if self.cluster_method not in CLUSTER_METHODS:
            raise ValueError(f"cluster_method must be one of {CLUSTER_METHODS}")
        unknown = set(self.algorithms) - set(ALGORITHMS) - set(MULTI_ALGORITHMS)
        if unknown:
            raise ValueError(f"unknown algorithms: {sorted(unknown)}")


@dataclass(frozen=True, eq=False)
class Obstacle:
    """One obstacle: its points and, per algorithm, a list of polytopes (or the failure reason)."""

    id: int
    points: object
    polytopes: dict
    failures: dict


@dataclass(frozen=True, eq=False)
class PipelineResult:
    floor: object
    obstacles: list
    timings_ms: dict
    counts: dict
    warnings: list


@contextmanager
def _timed(store, name):
    start = time.perf_counter()
    try:
        yield
    finally:
        store[name] = store.get(name, 0.0) + (time.perf_counter() - start) * 1000


def _fit(name, points, obstacle_id):
    if name in MULTI_ALGORITHMS:
        return MULTI_ALGORITHMS[name](points, obstacle_id=obstacle_id)
    return [ALGORITHMS[name](points, obstacle_id=obstacle_id)]


def run_pipeline(frame, config=None):
    """Run every stage on one DepthFrame."""
    config = config or PipelineConfig()
    timings, counts, warnings = {}, {}, []
    plane_slabs = []

    with _timed(timings, "reconstruct"):
        if config.depth_edge_m > 0:
            frame = filter_depth_edges(frame, config.depth_edge_m)
        points = depth_to_points(frame, config.min_range, config.max_range)
    counts["points"] = len(points)
    if len(points) < 3:
        warnings.append("too few valid points in range")
        return PipelineResult(None, [], timings, counts, warnings)

    if not config.remove_floor:
        floor, above = None, points
    else:
        with _timed(timings, "floor"):
            try:
                floor = fit_floor_plane(
                    points,
                    config.floor_threshold,
                    config.floor_threshold_per_z2,
                    max_tilt_deg=config.floor_max_tilt_deg,
                    up=config.floor_up,
                )
                above, on_floor, _ = split_by_plane(
                    points, floor, config.floor_threshold, config.floor_threshold_per_z2
                )
                if config.include_plane_slabs and len(on_floor) >= 50:
                    plane_slabs.append((floor, on_floor))
            except ValueError as exc:
                floor, above = None, points
                warnings.append(
                    f"no floor plane ({exc}); all points treated as obstacle candidates"
                )

            # Also detect a sensed ceiling when slab insertion is enabled
            if config.include_plane_slabs and len(above) >= 50:
                down = tuple(-v for v in config.floor_up)
                try:
                    ceiling = fit_floor_plane(
                        above,
                        config.floor_threshold,
                        config.floor_threshold_per_z2,
                        max_tilt_deg=config.floor_max_tilt_deg,
                        up=down,
                    )
                    if ceiling.d > 0:  # camera origin is below the ceiling plane
                        below_ceil, on_ceil, _ = split_by_plane(
                            above, ceiling, config.floor_threshold, config.floor_threshold_per_z2
                        )
                        if len(on_ceil) >= 50:
                            plane_slabs.append((ceiling, on_ceil))
                            above = below_ceil
                except ValueError:
                    pass
    counts["above_floor"] = len(above)

    with _timed(timings, "downsample"):
        coarse = (
            voxel_downsample(above, config.voxel_size, min_points=config.min_voxel_points)
            if config.voxel_size > 0
            else above
        )
    counts["downsampled"] = len(coarse)

    with _timed(timings, "outliers"):
        coarse = remove_statistical_outliers(
            coarse, config.outlier_k, config.outlier_std_ratio, config.outlier_range_normalized
        )
    counts["after_outliers"] = len(coarse)

    with _timed(timings, "cluster"):
        if config.cluster_method == "depth_cc":
            coarse_labels = depth_cc_labels(
                frame,
                coarse,
                config.min_range,
                config.max_range,
                eps=config.eps,
                min_points=config.min_points,
            )
        else:
            label_fn = _POINT_CLUSTER_FNS[config.cluster_method]
            coarse_labels = label_fn(coarse, config.eps, config.min_points)
        prop_r = max(config.voxel_size, 0.01) if config.voxel_size > 0 else config.eps
        labels = propagate_labels(coarse, coarse_labels, above, prop_r)
    clusters = cluster_indices(labels)
    counts["clusters"] = len(clusters)

    obstacles = []
    for k, idx in enumerate(clusters):
        cluster = above[idx]
        fits, failures = {}, {}
        for name in config.algorithms:
            with _timed(timings, f"fit_{name}"):
                try:
                    parts = _fit(name, cluster, k)
                    fits[name] = [
                        p.inflated(config.margin) if config.margin > 0 else p for p in parts
                    ]
                except DegenerateGeometry as exc:
                    failures[name] = str(exc)
        obstacles.append(Obstacle(id=k, points=cluster, polytopes=fits, failures=failures))

    # Append sensed floor / ceiling thin slab polytopes
    for plane, inliers in plane_slabs:
        oid = len(obstacles)
        slab = plane_slab_polytope(plane, inliers, obstacle_id=oid)
        if config.margin > 0:
            slab = slab.inflated(config.margin)
        fits = {name: [slab] for name in config.algorithms}
        obstacles.append(Obstacle(id=oid, points=inliers, polytopes=fits, failures={}))

    return PipelineResult(floor, obstacles, timings, counts, warnings)
