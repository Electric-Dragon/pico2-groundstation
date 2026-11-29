"""Bridge from stereo depth to obstacle polytopes (polytope3d).

  tracker = ObstacleTracker()                     # live stream only
  frame = to_depth_frame(disp, rect, pair.frame_id, pair.left.t_capture_us)
  result = inflate(run_pipeline(frame, pipeline_config()), rect)
  result = tracker.update(result, rect)
  draw(view, result, frame.intrinsics, "aabb")

The depth image is in the rectified left camera's frame, so its intrinsics come
from P1 (not K_l). Used by `python -m modules.depth --obstacles`.

Stereo-specific filtering around polytope3d's generic pipeline:
  - to_depth_frame drops "flying pixels" on depth edges, which otherwise smear
    points between an object and its background and join or stretch clusters.
  - pipeline_config normalizes outlier statistics by range, since point spacing
    grows with distance.
  - inflate() grows each polytope by a margin that follows the stereo depth error,
    which grows with Z².
  - ObstacleTracker reports an obstacle only once it persists over several frames.
"""

from collections import deque
from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np

from polytope3d.algos import ALGORITHMS, MULTI_ALGORITHMS
from polytope3d.contracts import DepthFrame, Intrinsics
from polytope3d.pipeline import PipelineConfig, PipelineResult, run_pipeline
from polytope3d.polytope import DegenerateGeometry
from polytope3d.reconstruction import project_points

from . import config
from .depth import depth_mm
from .rectify import Rectification

__all__ = [
    "FITTERS",
    "ObstacleTracker",
    "depth_error_m",
    "draw",
    "inflate",
    "pipeline_config",
    "remove_flying_pixels",
    "run_pipeline",
    "summary",
    "to_depth_frame",
]

## Names accepted by --obstacle-algo / GCS_OBSTACLE_ALGO.
FITTERS: list[str] = [*ALGORITHMS, *MULTI_ALGORITHMS]

## One BGR colour per obstacle, cycled.
COLORS = [(0, 0, 255), (255, 128, 0), (0, 200, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)]


def intrinsics(r: Rectification, width: int, height: int) -> Intrinsics:
    P = r.P1
    return Intrinsics(
        fx=float(P[0, 0]),
        fy=float(P[1, 1]),
        cx=float(P[0, 2]),
        cy=float(P[1, 2]),
        width=width,
        height=height,
    )


def remove_flying_pixels(
    disp: np.ndarray, max_step_px: float = config.OBSTACLE_EDGE_PX
) -> np.ndarray:
    """Copy of `disp` with NaN wherever a pixel's disparity differs from one of its 8
    neighbours' by more than max_step_px. Depth edges get pixels with depths between the
    object and the background; in 3D they form streaks that join an obstacle to the wall
    behind it, or stretch its polytope backwards. The check is in disparity (not depth),
    so it is equally strict near and far. Both sides of an edge lose about a pixel.
    0 = off. Holes (NaN) don't count as edges."""
    if max_step_px <= 0:
        return disp
    kernel = np.ones((3, 3), np.uint8)
    valid = np.isfinite(disp)
    hi = cv.dilate(np.where(valid, disp, -np.inf).astype(np.float32), kernel)
    lo = cv.erode(np.where(valid, disp, np.inf).astype(np.float32), kernel)
    out = disp.copy()
    out[(hi - disp > max_step_px) | (disp - lo > max_step_px)] = np.nan
    return out


def to_depth_frame(
    disp: np.ndarray,
    r: Rectification,
    frame_id: int = 0,
    t_capture_us: int = 0,
    edge_px: float = config.OBSTACLE_EDGE_PX,
    stride: int = config.OBSTACLE_STRIDE,
) -> DepthFrame:
    """Disparity (px, NaN = no match) -> DepthFrame in metres (float32, NaN = invalid),
    with flying pixels removed (see remove_flying_pixels; edge_px=0 keeps them).

    stride > 1 keeps every stride-th pixel in each direction, with the intrinsics scaled
    to match, so the point cloud has stride² fewer points. Unlike voxel downsampling,
    point spacing still grows with range, which the range-normalized outlier statistics
    rely on. The frame's intrinsics are then for the smaller image: draw on the full
    image with intrinsics(r, w, h)."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    disp = remove_flying_pixels(disp, edge_px)[::stride, ::stride]
    depth = (depth_mm(disp, r.focal_px, r.baseline_mm) / 1000).astype(np.float32)
    h, w = disp.shape
    k = intrinsics(r, w, h)
    if stride > 1:  # pixel u' of the strided image is pixel stride * u' of the full one
        k = replace(k, fx=k.fx / stride, fy=k.fy / stride, cx=k.cx / stride, cy=k.cy / stride)
    return DepthFrame(
        depth,
        k,
        frame_id=frame_id,
        timestamp=t_capture_us / 1e6,
        rig_id="pico-stereo",
    )


def pipeline_config(
    algo: str = config.OBSTACLE_ALGO,
    max_range: float = config.OBSTACLE_MAX_RANGE,
    remove_floor: bool = config.OBSTACLE_FLOOR,
) -> PipelineConfig:
    """Pipeline settings for live stereo: one fitter, outlier statistics normalized by
    range, and (if remove_floor) a floor tolerance that grows with Z² like stereo depth
    error does. Floor removal is off by default: on a drone the floor may be out of view
    and RANSAC would then remove some other plane, such as a wall. The margin is left at
    0; inflate() adds a distance-dependent one. Placeholders until tuned."""
    return PipelineConfig(
        max_range=max_range,
        remove_floor=remove_floor,
        floor_threshold=0.02,
        floor_threshold_per_z2=0.01,
        outlier_range_normalized=True,
        eps=0.08,
        algorithms=(algo,),
    )


def depth_error_m(
    z: float, r: Rectification, disp_err_px: float = config.OBSTACLE_DISP_ERR
) -> float:
    """Depth error at distance z (m) for a disparity error of disp_err_px:
    dZ = Z² * dd / (f * B). For this kind of rig it is millimetres at 0.5 m but
    tens of centimetres at 3-4 m."""
    return disp_err_px * z * z / (r.focal_px * r.baseline_mm / 1000)


def centre_m(obstacle) -> np.ndarray:
    """Robust centre of an obstacle's points (per-axis median)."""
    return np.median(obstacle.points, axis=0)


def inflate(
    result: PipelineResult,
    r: Rectification,
    margin: float = config.OBSTACLE_MARGIN,
    disp_err_px: float = config.OBSTACLE_DISP_ERR,
    max_margin: float = config.OBSTACLE_MAX_MARGIN,
) -> PipelineResult:
    """Copy of `result` with every polytope grown by margin + depth error at the obstacle's
    median Z, capped at max_margin. The error is mostly along the viewing ray, so growing
    in every direction is conservative sideways."""
    if margin < 0 or disp_err_px < 0 or max_margin < margin:
        raise ValueError("need margin >= 0, disp_err >= 0 and max_margin >= margin")
    obstacles = []
    for o in result.obstacles:
        m = min(margin + depth_error_m(float(centre_m(o)[2]), r, disp_err_px), max_margin)
        polys = {name: [p.inflated(m) for p in parts] for name, parts in o.polytopes.items()}
        obstacles.append(replace(o, polytopes=polys))
    return replace(result, obstacles=obstacles)


def parse_confirm(text: str) -> tuple[int, int]:
    """'N/M' -> (N, M), with 1 <= N <= M."""
    try:
        n, m = (int(v) for v in text.split("/"))
    except ValueError:
        raise ValueError(f"confirm must look like N/M (e.g. 3/5), got {text!r}") from None
    if not 1 <= n <= m:
        raise ValueError(f"confirm N/M needs 1 <= N <= M, got {text!r}")
    return n, m


@dataclass(eq=False)
class _Track:
    id: int
    obstacle: object
    centre: np.ndarray
    hits: deque
    misses: int = 0
    confirmed: bool = False


class ObstacleTracker:
    """Persistence filter over frames: matches each frame's obstacles to tracks and only
    reports a track once it was seen in N of its last M frames (`confirm` = "N/M"). A
    reported track that goes unseen is kept, at its last position, for `hold` frames,
    so one bad frame doesn't make an obstacle vanish.

    Obstacles match a track when their centres are within gate + 2x the depth error at
    that distance (greedy, nearest first). Reported obstacles carry the track id, so it
    (and the drawing colour) stays the same while the obstacle is tracked. Assumes the
    rig moves slowly compared to the frame rate; there's no motion model.
    """

    @property
    def active(self) -> bool:
        """False for confirm 1/1 with hold 0, where update() changes nothing but the ids."""
        return (self.n, self.m, self.hold) != (1, 1, 0)

    def __init__(
        self,
        confirm: str = config.OBSTACLE_CONFIRM,
        hold: int = config.OBSTACLE_HOLD,
        gate: float = config.OBSTACLE_GATE,
        disp_err_px: float = config.OBSTACLE_DISP_ERR,
    ):
        self.n, self.m = parse_confirm(confirm)
        if hold < 0 or gate <= 0:
            raise ValueError(f"need hold >= 0 and gate > 0, got {hold} and {gate}")
        self.hold, self.gate, self.disp_err_px = hold, gate, disp_err_px
        self.tracks: list[_Track] = []
        self._next_id = 0

    def update(self, result: PipelineResult, r: Rectification) -> PipelineResult:
        """Feed one frame's result; returns it with only the confirmed obstacles."""
        centres = [centre_m(o) for o in result.obstacles]
        pairs = []
        for ti, t in enumerate(self.tracks):
            gate = self.gate + 2 * depth_error_m(float(t.centre[2]), r, self.disp_err_px)
            for oi, c in enumerate(centres):
                d = float(np.linalg.norm(c - t.centre))
                if d <= gate:
                    pairs.append((d, ti, oi))
        matched_t, matched_o = set(), set()
        for _, ti, oi in sorted(pairs):
            if ti in matched_t or oi in matched_o:
                continue
            matched_t.add(ti)
            matched_o.add(oi)
            t = self.tracks[ti]
            t.obstacle, t.centre, t.misses = result.obstacles[oi], centres[oi], 0
            t.hits.append(True)

        ## unconfirmed tracks get enough slack to still reach N of M
        keep = []
        for ti, t in enumerate(self.tracks):
            if ti not in matched_t:
                t.misses += 1
                t.hits.append(False)
            limit = self.hold if t.confirmed else max(self.hold, self.m - self.n)
            if t.misses <= limit:
                keep.append(t)
        for oi, o in enumerate(result.obstacles):
            if oi not in matched_o:
                keep.append(_Track(self._next_id, o, centres[oi], deque([True], maxlen=self.m)))
                self._next_id += 1
        self.tracks = keep

        out = []
        for t in self.tracks:
            t.confirmed = t.confirmed or sum(t.hits) >= self.n
            if t.confirmed:
                out.append(replace(t.obstacle, id=t.id))
        counts = {**result.counts, "detected": len(result.obstacles), "tracks": len(self.tracks)}
        return replace(result, obstacles=out, counts=counts)


def nearest_m(obstacle) -> float:
    return float(obstacle.points[:, 2].min())


def total_ms(result: PipelineResult) -> float:
    return sum(result.timings_ms.values())


def summary(result: PipelineResult) -> str:
    """One line for the log: obstacle count, nearest distances, floor, time."""
    near = sorted(nearest_m(o) for o in result.obstacles)
    dists = " ".join(f"{z:.2f}" for z in near[:5]) + (" ..." if len(near) > 5 else "")
    text = f"{len(result.obstacles)} obstacles" + (f" (nearest m: {dists})" if near else "")
    if "detected" in result.counts:
        text += (
            f", {result.counts['detected']} detected this frame, {result.counts['tracks']} tracks"
        )
    if result.floor is not None or "floor" in result.timings_ms:
        text += f", floor {'found' if result.floor is not None else 'not found'}"
    return text + f", {total_ms(result):.0f} ms"


def draw(view: np.ndarray, result: PipelineResult, k: Intrinsics, algo: str) -> None:
    """Outline each obstacle's polytope(s) on the left half of `view` (in place), with
    the distance to its nearest point, and add an obstacle count line at the top left."""
    for o in result.obstacles:
        color = COLORS[o.id % len(COLORS)]
        outlines = []
        for poly in o.polytopes.get(algo, []):
            try:
                v = poly.vertices()
            except DegenerateGeometry:
                continue
            if (v[:, 2] <= 0.05).any():  # reaches behind the camera: projection is meaningless
                continue
            uv = project_points(v, k)
            outlines.append(cv.convexHull(np.round(uv).astype(np.int32)))
        if not outlines:
            continue
        cv.polylines(view[:, : k.width], outlines, True, color, 1, cv.LINE_AA)
        ## Label at the obstacle's nearest point: it was seen, so it is in the image even
        ## when the outline is bigger than the image (a wall, or an obstacle up close).
        u, v = project_points(o.points[[int(np.argmin(o.points[:, 2]))]], k)[0]
        cv.circle(view[:, : k.width], (round(float(u)), round(float(v))), 2, color, -1, cv.LINE_AA)
        org = (int(np.clip(u + 4, 0, k.width - 40)), int(np.clip(v - 4, 10, k.height - 3)))
        _text(view, f"{nearest_m(o):.2f}m", org, color)
    floor = "  no floor" if result.floor is None and "floor" in result.timings_ms else ""
    line = f"{len(result.obstacles)} obstacles ({algo}) {total_ms(result):.0f} ms{floor}"
    _text(view, line, (6, 48), (255, 255, 255))


def _text(view, text, org, color):
    ## Outline from 1 px offsets: a thicker stroke widens every glyph's advance in OpenCV,
    ## so a thick black copy drifts right of the text and leaves a ghost.
    x, y = org
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        cv.putText(view, text, (x + dx, y + dy), cv.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv.LINE_AA)
    cv.putText(view, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv.LINE_AA)
