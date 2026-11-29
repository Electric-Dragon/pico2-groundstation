import numpy as np

from polytope3d.polytope import Polytope
from polytope3d.viewer import polytope_wireframe


def test_cube_wireframe_drops_face_diagonals():
    A = np.vstack([np.eye(3), -np.eye(3)])
    b = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    cube = Polytope(A, b, method="aabb")
    verts, edges = polytope_wireframe(cube)
    assert verts.shape == (8, 3)
    assert edges.shape == (12, 2)
    assert (edges[:, 0] < edges[:, 1]).all()
    assert len({tuple(e) for e in edges}) == 12
