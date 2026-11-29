import numpy as np
import pytest

from polytope3d.polytope import Polytope
from polytope3d.safety import check_too_close, point_to_polytope_distance


def cube(lo=(1.0, 1.0, 1.0), hi=(2.0, 2.0, 2.0), obstacle_id=0):
    A = np.vstack([np.eye(3), -np.eye(3)])
    b = np.concatenate([np.asarray(hi, float), -np.asarray(lo, float)])
    return Polytope(A, b, method="aabb", obstacle_id=obstacle_id)


def test_distance_inside_face_edge_corner():
    c = cube()
    d, pt = point_to_polytope_distance([1.5, 1.5, 1.5], c)
    assert d == 0.0 and np.allclose(pt, [1.5, 1.5, 1.5])

    d, pt = point_to_polytope_distance([0.0, 1.5, 1.5], c)
    assert d == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(pt, [1.0, 1.5, 1.5], atol=1e-6)

    d, pt = point_to_polytope_distance([0.0, 0.0, 1.5], c)
    assert d == pytest.approx(np.sqrt(2), abs=1e-6)
    np.testing.assert_allclose(pt, [1.0, 1.0, 1.5], atol=1e-6)

    d, pt = point_to_polytope_distance([0.0, 0.0, 0.0], c)
    assert d == pytest.approx(np.sqrt(3), abs=1e-6)
    np.testing.assert_allclose(pt, [1.0, 1.0, 1.0], atol=1e-6)


def test_check_too_close_skips_far_and_sorts_hits():
    near = cube((0.0, 0.0, 0.8), (1.0, 1.0, 1.8), obstacle_id=1)
    mid = cube((0.0, 0.0, 1.2), (1.0, 1.0, 2.2), obstacle_id=2)
    far = cube((0.0, 0.0, 5.0), (1.0, 1.0, 6.0), obstacle_id=3)
    report = check_too_close([far, mid, near], threshold=1.5)
    assert report.too_close is True
    assert report.skipped_by_bound == 1
    assert report.exact_checks == 2
    assert [h.obstacle_id for h in report.hits] == [1, 2]
    assert report.min_distance == pytest.approx(0.8, abs=1e-6)


def test_corner_case_lower_bound_triggers_exact_check_but_is_safe():
    # Cube [1,2]^3: lower bound from origin is 1.0 <= 1.5, but true distance is sqrt(3) ~ 1.732 > 1.5
    report = check_too_close([cube()], threshold=1.5)
    assert report.too_close is False
    assert report.exact_checks == 1 and report.skipped_by_bound == 0
    assert report.min_distance == pytest.approx(np.sqrt(3), abs=1e-6)


def test_body_radius_reduces_clearance():
    near = cube((0.0, 0.0, 1.2), (1.0, 1.0, 2.2), obstacle_id=1)
    assert not check_too_close([near], threshold=1.0, body_radius=0.0).too_close
    report = check_too_close([near], threshold=1.0, body_radius=0.3)
    assert report.too_close is True
    assert report.min_clearance == pytest.approx(0.9, abs=1e-6)


def test_empty_and_bad_args():
    report = check_too_close([], threshold=1.0)
    assert report.too_close is False and np.isinf(report.min_distance)
    with pytest.raises(ValueError):
        check_too_close([], threshold=-0.1)
    with pytest.raises(ValueError):
        point_to_polytope_distance([0.0, np.nan, 0.0], cube())
