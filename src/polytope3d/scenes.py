"""Named synthetic scenes, so scripts can pick one from the command line."""

from dataclasses import dataclass, field

import numpy as np

from polytope3d.contracts import Intrinsics
from polytope3d.synthetic import Box, Cylinder, OrientedBox, Sphere, render_depth, rotation_matrix

CAMERA = Intrinsics(fx=300.0, fy=300.0, cx=160.0, cy=120.0, width=320, height=240)
CAM_HEIGHT = 1.0


@dataclass(frozen=True)
class Scene:
    """A synthetic world plus the sensor imperfections and suggested pipeline settings."""

    name: str
    description: str
    objects: tuple
    noise_k: float = 0.0
    dropout: float = 0.0
    max_depth: float = 10.0
    pipeline: dict = field(default_factory=dict)
    intrinsics: Intrinsics = CAMERA
    cam_height: float = CAM_HEIGHT

    def render(self, seed=1):
        return render_depth(
            self.intrinsics,
            self.cam_height,
            self.objects,
            noise_k=self.noise_k,
            dropout=self.dropout,
            seed=seed,
            max_depth=self.max_depth,
        )


def _rotation_between(v, target):
    """Rotation matrix that turns direction v into direction target (Rodrigues' formula)."""
    v = np.asarray(v, dtype=float) / np.linalg.norm(v)
    t = np.asarray(target, dtype=float) / np.linalg.norm(target)
    axis = np.cross(v, t)
    s, c = np.linalg.norm(axis), float(v @ t)
    if s < 1e-12:
        return np.eye(3)
    axis /= s
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def _l_shape(floor_point, yaw_degrees, arm=0.9, width=0.18, height=0.35):
    """Two joined boxes forming an L (a non-convex object), standing on the floor."""
    r = rotation_matrix("y", yaw_degrees)
    origin = np.asarray(floor_point, dtype=float)
    pieces = []
    for size, local in (
        ((arm, height, width), (arm / 2, -height / 2, width / 2)),
        ((width, height, arm), (width / 2, -height / 2, arm / 2)),
    ):
        pieces.append(OrientedBox(tuple(origin + r @ np.array(local)), size, r))
    return tuple(pieces)


def _simple():
    return Scene(
        name="simple",
        description="Two axis-aligned boxes on a flat floor, mild noise.",
        objects=(
            Box((-0.5, 0.5, 2.0), (0.5, 1.0, 3.0)),
            Box((1.0, 0.6, 3.5), (1.6, 1.0, 4.0)),
        ),
        noise_k=0.002,
        dropout=0.02,
        pipeline={"floor_threshold_per_z2": 0.006, "eps": 0.08},
    )


def _stress():
    cube_on_corner = OrientedBox(
        center=(0.1, 1.0 - 0.4 * np.sqrt(3) / 2, 3.9),
        size=(0.4, 0.4, 0.4),
        rotation=_rotation_between((1, 1, 1), (0, -1, 0)),
    )
    leaning_plank = OrientedBox(
        center=(-0.8, 0.509, 4.4),
        size=(1.2, 0.04, 0.3),
        rotation=rotation_matrix("z", -55),
    )
    return Scene(
        name="stress",
        description=(
            "L-shaped (non-convex) object turned 25 degrees, a box turned -35 degrees, a sphere, "
            "a thin vertical pole, a cube balanced on its corner, a plank leaning at 55 degrees, "
            "and two small boxes only 5 cm apart. Stronger noise and more dropout."
        ),
        objects=(
            *_l_shape((-1.7, 1.0, 3.6), 25),
            OrientedBox(
                center=(-0.15, 0.75, 3.1), size=(0.7, 0.5, 0.4), rotation=rotation_matrix("y", -35)
            ),
            Sphere(center=(0.75, 0.7, 2.8), radius=0.3),
            Cylinder(base=(1.45, 1.0, 3.3), axis=(0, -1, 0), radius=0.05, height=1.3),
            cube_on_corner,
            leaning_plank,
            Box((1.70, 0.6, 4.3), (1.94, 1.0, 4.55)),
            Box((1.99, 0.6, 4.3), (2.2, 1.0, 4.55)),
        ),
        noise_k=0.0015,
        dropout=0.03,
        pipeline={"floor_threshold_per_z2": 0.005, "eps": 0.07},
    )


SCENES = {"simple": _simple, "stress": _stress}


def get_scene(name):
    """Build a scene by name. Raises KeyError listing the valid names."""
    if name not in SCENES:
        raise KeyError(f"unknown scene '{name}'; choose from {sorted(SCENES)}")
    return SCENES[name]()
