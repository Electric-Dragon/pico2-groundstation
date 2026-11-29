import numpy as np
import pytest
from scipy.spatial import ConvexHull

from polytope3d.algos.vhacd import fit_vhacd
from polytope3d.iris import inflate_free_space
from polytope3d.polytope import Polytope


def _l_shape_points(seed=0):
    rng = np.random.default_rng(seed)
    leg1 = rng.uniform([0.0, 0.0, 2.0], [1.0, 0.2, 2.2], size=(300, 3))
    leg2 = rng.uniform([0.0, 0.0, 2.0], [0.2, 1.0, 2.2], size=(300, 3))
    return np.vstack([leg1, leg2])


def _box_poly(lo, hi, oid=0):
    A = np.vstack([np.eye(3), -np.eye(3)])
    b = np.concatenate([np.asarray(hi, float), -np.asarray(lo, float)])
    return Polytope(A, b, method="aabb", obstacle_id=oid)


def test_vhacd_splits_l_shape_and_beats_single_hull():
    pts = _l_shape_points()
    parts = fit_vhacd(pts, obstacle_id=2)
    assert len(parts) >= 2
    assert all(p.method == "vhacd" and p.obstacle_id == 2 for p in parts)
    assert [p.part_id for p in parts] == list(range(len(parts)))
    inside = np.zeros(len(pts), dtype=bool)
    for p in parts:
        inside |= p.contains(pts)
    assert inside.all()
    assert sum(p.volume() for p in parts) < 0.75 * ConvexHull(pts).volume


def test_vhacd_keeps_convex_box_as_single_part():
    rng = np.random.default_rng(1)
    pts = rng.uniform([0.0, 0.0, 2.0], [0.5, 0.5, 2.5], size=(400, 3))
    parts = fit_vhacd(pts)
    assert len(parts) == 1


def test_iris_free_space_contains_seed_and_excludes_obstacles():
    obs1 = _box_poly((-1.0, -1.0, 2.0), (-0.4, 1.0, 3.0), oid=0)
    obs2 = _box_poly((0.4, -1.0, 2.0), (1.0, 1.0, 3.0), oid=1)
    seed = (0.0, 0.0, 2.5)
    free = inflate_free_space(seed, [obs1, obs2], bounds_lo=(-2, -2, 0), bounds_hi=(2, 2, 5))
    assert free.method == "iris"
    assert free.contains([seed]).all()
    for obs in (obs1, obs2):
        c, _ = obs.interior_point()
        assert not free.contains([c], tol=-1e-5).any()
    _, r = free.interior_point()
    assert r >= 0.35


def test_iris_rejects_seed_inside_obstacle():
    obs = _box_poly((-0.5, -0.5, 1.0), (0.5, 0.5, 2.0))
    with pytest.raises(ValueError, match="inside"):
        inflate_free_space((0.0, 0.0, 1.5), [obs])
