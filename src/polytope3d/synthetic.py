"""Synthetic test scenes with known ground truth: shapes, a ray-casting depth renderer, clouds."""

from dataclasses import dataclass

import numpy as np

from polytope3d.contracts import DepthFrame


def rotation_matrix(axis, degrees):
    """3x3 rotation about the camera-frame axis 'x', 'y' or 'z' (right-handed, degrees)."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError("axis must be 'x', 'y' or 'z'")


def _slab_entry(origin, d, lo, hi):
    """First positive t where origin + t*d enters the axis-aligned box [lo, hi] (inf = never)."""
    t_enter = np.full(d.shape[:-1], -np.inf)
    t_exit = np.full(d.shape[:-1], np.inf)
    for a in range(3):
        da = d[..., a]
        parallel = np.abs(da) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo[a] - origin[a]) / da, (hi[a] - origin[a]) / da
        t_min, t_max = np.minimum(t1, t2), np.maximum(t1, t2)
        inside = lo[a] <= origin[a] <= hi[a]
        t_min = np.where(parallel, -np.inf if inside else np.inf, t_min)
        t_max = np.where(parallel, np.inf if inside else -np.inf, t_max)
        t_enter, t_exit = np.maximum(t_enter, t_min), np.minimum(t_exit, t_max)
    hit = (t_enter <= t_exit) & (t_enter > 0)
    return np.where(hit, t_enter, np.inf)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box given by its min corner `lo` and max corner `hi`, (x, y, z) in metres."""

    lo: tuple
    hi: tuple

    def __post_init__(self):
        if len(self.lo) != 3 or len(self.hi) != 3:
            raise ValueError("lo and hi must each have 3 values")
        if not all(low < high for low, high in zip(self.lo, self.hi)):
            raise ValueError(f"need lo < hi on every axis, got lo={self.lo}, hi={self.hi}")

    def entry(self, rays):
        return _slab_entry(
            np.zeros(3), rays, np.asarray(self.lo, float), np.asarray(self.hi, float)
        )


@dataclass(frozen=True, eq=False)
class OrientedBox:
    """Box with side lengths `size`, centred at `center`, turned by `rotation` (3x3, columns are
    the box's own axes expressed in camera coordinates)."""

    center: tuple
    size: tuple
    rotation: np.ndarray

    def __post_init__(self):
        r = np.asarray(self.rotation, dtype=float)
        if (
            r.shape != (3, 3)
            or not np.allclose(r @ r.T, np.eye(3), atol=1e-6)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("rotation must be a proper 3x3 rotation matrix")
        if len(self.center) != 3 or len(self.size) != 3 or min(self.size) <= 0:
            raise ValueError("center needs 3 values and size 3 positive values")

    def entry(self, rays):
        r = np.asarray(self.rotation, dtype=float)
        origin = r.T @ (-np.asarray(self.center, dtype=float))
        half = np.asarray(self.size, dtype=float) / 2
        return _slab_entry(origin, rays @ r, -half, half)


@dataclass(frozen=True)
class Sphere:
    center: tuple
    radius: float

    def __post_init__(self):
        if len(self.center) != 3 or self.radius <= 0:
            raise ValueError("center needs 3 values and radius must be positive")

    def entry(self, rays):
        c = np.asarray(self.center, dtype=float)
        a = np.sum(rays * rays, axis=-1)
        b = -2.0 * (rays @ c)
        disc = b * b - 4.0 * a * (c @ c - self.radius**2)
        with np.errstate(invalid="ignore"):
            t = (-b - np.sqrt(np.where(disc >= 0, disc, np.nan))) / (2.0 * a)
        return np.where((disc >= 0) & (t > 0), t, np.inf)


@dataclass(frozen=True)
class Cylinder:
    """Capped cylinder: `base` is the centre of the bottom cap, `axis` the direction toward the
    top cap (any length), then `radius` and `height` in metres."""

    base: tuple
    axis: tuple
    radius: float
    height: float

    def __post_init__(self):
        if len(self.base) != 3 or len(self.axis) != 3 or np.linalg.norm(self.axis) == 0:
            raise ValueError("base and axis need 3 values and axis must be non-zero")
        if self.radius <= 0 or self.height <= 0:
            raise ValueError("radius and height must be positive")

    def entry(self, rays):
        w = np.asarray(self.axis, dtype=float)
        w = w / np.linalg.norm(w)
        helper = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(helper, w)
        u /= np.linalg.norm(u)
        frame = np.column_stack([u, np.cross(w, u), w])
        o = frame.T @ (-np.asarray(self.base, dtype=float))
        d = rays @ frame
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        r, h = self.radius, self.height
        best = np.full(dx.shape, np.inf)

        a = dx**2 + dy**2
        b = 2.0 * (o[0] * dx + o[1] * dy)
        c = o[0] ** 2 + o[1] ** 2 - r**2
        disc = b * b - 4.0 * a * c
        valid = (a > 1e-12) & (disc >= 0)
        safe_a = np.where(valid, a, 1.0)
        root = np.sqrt(np.where(valid, disc, 0.0))
        for sign in (-1.0, 1.0):
            t = (-b + sign * root) / (2.0 * safe_a)
            z = o[2] + t * dz
            ok = valid & (t > 0) & (z >= 0) & (z <= h)
            best = np.where(ok & (t < best), t, best)

        parallel = np.abs(dz) < 1e-12
        safe_dz = np.where(parallel, 1.0, dz)
        for z_cap in (0.0, h):
            t = (z_cap - o[2]) / safe_dz
            x, y = o[0] + t * dx, o[1] + t * dy
            ok = ~parallel & (t > 0) & (x * x + y * y <= r * r)
            best = np.where(ok & (t < best), t, best)
        return best


def make_box_surface_cloud(box, n_points, seed=0):
    """Random points on the surface of an axis-aligned Box. Returns (n_points, 3) float32."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(box.lo, dtype=float), np.asarray(box.hi, dtype=float)
    size = hi - lo
    area_per_axis = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
    face_prob = np.repeat(area_per_axis, 2) / (2 * area_per_axis.sum())
    points = rng.uniform(lo, hi, size=(n_points, 3))
    face = rng.choice(6, size=n_points, p=face_prob)
    axis, side = face // 2, face % 2
    points[np.arange(n_points), axis] = np.where(side == 0, lo[axis], hi[axis])
    return points.astype(np.float32)


def render_depth(
    intrinsics, cam_height, objects=(), noise_k=0.0, dropout=0.0, seed=0, max_depth=None
):
    """Render a DepthFrame of a flat floor plus shapes, seen by a level camera.

    Camera frame: X right, Y down, Z forward; the floor is the plane Y = cam_height.
    objects: any mix of Box, OrientedBox, Sphere and Cylinder.
    max_depth: pixels farther than this become NaN (a sensor range limit), applied before noise.
    noise_k: depth noise standard deviation is noise_k * Z**2 (metres), 0 = perfect.
    dropout: fraction of pixels randomly set to NaN (simulates stereo holes).
    Pixels that hit nothing are NaN.
    """
    rng = np.random.default_rng(seed)
    v, u = np.indices((intrinsics.height, intrinsics.width))
    dx = (u - intrinsics.cx) / intrinsics.fx
    dy = (v - intrinsics.cy) / intrinsics.fy
    depth = np.full(dx.shape, np.inf)

    below_horizon = dy > 1e-9
    depth[below_horizon] = cam_height / dy[below_horizon]

    rays = np.stack((dx, dy, np.ones_like(dx)), axis=-1)
    for obj in objects:
        depth = np.minimum(depth, obj.entry(rays))

    depth[~np.isfinite(depth)] = np.nan
    if max_depth is not None:
        depth[depth > max_depth] = np.nan
    if noise_k > 0:
        depth = depth + rng.normal(size=depth.shape) * noise_k * depth**2
    if dropout > 0:
        depth[rng.random(depth.shape) < dropout] = np.nan
    return DepthFrame(
        depth=depth.astype(np.float32),
        intrinsics=intrinsics,
        rig_id="synthetic",
        calibration_id="synthetic",
    )
