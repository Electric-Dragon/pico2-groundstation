import numpy as np
import pytest

from polytope3d.synthetic import (
    Box,
    Cylinder,
    OrientedBox,
    Sphere,
    render_depth,
    rotation_matrix,
)


def test_rotation_matrix_is_proper():
    r = rotation_matrix("y", 35)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        rotation_matrix("w", 10)


def test_unturned_oriented_box_matches_axis_aligned_box(intrinsics):
    a = render_depth(intrinsics, 1.0, [Box((-0.5, 0.5, 2.0), (0.5, 1.0, 3.0))]).depth
    b = render_depth(
        intrinsics, 1.0, [OrientedBox((0.0, 0.75, 2.5), (1.0, 0.5, 1.0), np.eye(3))]
    ).depth
    np.testing.assert_allclose(a, b, equal_nan=True, atol=1e-5)


def test_turned_box_front_corner_is_nearer_than_flat_face(intrinsics):
    flat = OrientedBox((0.0, 0.75, 3.0), (1.0, 0.5, 1.0), np.eye(3))
    turned = OrientedBox((0.0, 0.75, 3.0), (1.0, 0.5, 1.0), rotation_matrix("y", 45))
    d_flat = render_depth(intrinsics, 1.0, [flat]).depth[232, 160]
    d_turned = render_depth(intrinsics, 1.0, [turned]).depth[232, 160]
    assert d_flat == pytest.approx(2.5, rel=1e-3)
    assert d_turned == pytest.approx(3.0 - 0.5 * np.sqrt(2), rel=1e-3)


def test_sphere_front_point(intrinsics):
    frame = render_depth(intrinsics, 1.0, [Sphere((0.0, 0.0, 3.0), 0.5)])
    assert frame.depth[120, 160] == pytest.approx(2.5, rel=1e-4)
    assert np.isnan(frame.depth[0, 0])


def test_cylinder_side_and_top_cap(intrinsics):
    tall = Cylinder((0.0, 1.0, 3.0), (0, -1, 0), 0.2, 2.0)
    assert render_depth(intrinsics, 1.0, [tall]).depth[120, 160] == pytest.approx(2.8, rel=1e-4)
    short = Cylinder((0.0, 1.0, 3.0), (0, -1, 0), 0.2, 0.3)
    assert render_depth(intrinsics, 1.0, [short]).depth[190, 160] == pytest.approx(3.0, rel=1e-4)


def test_tilted_cylinder_is_hit(intrinsics):
    leaning = Cylinder((0.0, 1.0, 3.0), (0.5, -1, 0), 0.1, 1.0)
    assert np.isfinite(render_depth(intrinsics, 1.0, [leaning]).depth[150:230, 150:200]).any()


def test_nearest_object_wins(intrinsics):
    near = Sphere((0.0, 0.0, 2.0), 0.3)
    far = Sphere((0.0, 0.0, 4.0), 0.3)
    depth = render_depth(intrinsics, 1.0, [far, near]).depth[120, 160]
    assert depth == pytest.approx(1.7, rel=1e-4)


def test_shape_validation():
    with pytest.raises(ValueError):
        OrientedBox((0, 0, 0), (1, 1, 1), np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError):
        OrientedBox((0, 0, 0), (1, 0, 1), np.eye(3))
    with pytest.raises(ValueError):
        Sphere((0, 0, 0), -1.0)
    with pytest.raises(ValueError):
        Cylinder((0, 0, 0), (0, 0, 0), 0.1, 1.0)
    with pytest.raises(ValueError):
        Cylinder((0, 0, 0), (0, 1, 0), 0.1, 0.0)
