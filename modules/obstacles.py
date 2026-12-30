"""Bridge from stereo depth to obstacle polytopes (polytope3d).

  stage = ObstacleStage(algo="aabb", tracker=ObstacleTracker())  # tracker: live only
  result, report = stage.run(disp, rect, pair.frame_id, pair.left.t_capture_us)
  draw(view, result, intrinsics(rect, w, h), "aabb", report)

ObstacleStage.run is, step by step:

  frame = to_depth_frame(disp, rect, pair.frame_id, pair.left.t_capture_us)
  result = inflate(run_pipeline(frame, pipeline_config()), rect)
  result = tracker.update(result, rect)
  report = check_safety(result, "aabb", too_close=1.0)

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
  - check_safety() flags polytopes (margin included) too close to the camera.

ObstacleStage is shared by `modules.depth --obstacles` and the cockpit (`modules/ui.py`),
so both show the same obstacles. The cockpit also runs it on synthetic scenes and
recordings (`run_frame`, no rectification).
"""

import logging
from collections import deque
from dataclasses import dataclass, field, fields, replace

import cv2 as cv
import numpy as np

from polytope3d.algos import ALGORITHMS, MULTI_ALGORITHMS
from polytope3d.contracts import DepthFrame, Intrinsics
from polytope3d.pipeline import PipelineConfig, PipelineResult, run_pipeline
from polytope3d.polytope import DegenerateGeometry
from polytope3d.reconstruction import depth_to_points, project_points
from polytope3d.safety import SafetyReport, check_too_close

from . import config
from .depth import depth_mm
from .rectify import Rectification

log = logging.getLogger(__name__)

__all__ = [
    "FITTERS",
    "ObstacleStage",
    "ObstacleTracker",
    "Viewer3D",
    "check_safety",
    "depth_error_m",
    "draw",
    "inflate",
    "pipeline_config",
    "remove_flying_pixels",
    "run_pipeline",
    "summary",
    "to_depth_frame",
    "top_down",
]

## Names accepted by --obstacle-algo / GCS_OBSTACLE_ALGO.
FITTERS: list[str] = [*ALGORITHMS, *MULTI_ALGORITHMS]

## Too-close text and the alarm-distance arc. Polytopes themselves are coloured by distance.
ALERT = (0, 0, 255)


def distance_colors(z, max_range: float) -> np.ndarray:
    """(N, 3) uint8 BGR for distances z (m): the disparity view's TURBO colour map, dark red
    at 0 m through yellow and green to dark blue at max_range (and beyond)."""
    v = np.clip(1 - np.asarray(z, np.float64).ravel() / max_range, 0, 1)
    lut = np.round(v * 255).astype(np.uint8).reshape(-1, 1)
    return cv.applyColorMap(lut, cv.COLORMAP_TURBO).reshape(-1, 3)


def distance_color(z: float, max_range: float) -> tuple[int, int, int]:
    return tuple(int(c) for c in distance_colors([z], max_range)[0])


def part_distance(poly, obstacle) -> float:
    """Distance (Z, m) of the nearest of the obstacle's points inside this polytope, so each
    part of a multi-part fit (split_obb, vhacd) gets its own colour."""
    inside = poly.contains(obstacle.points)
    return float(obstacle.points[inside, 2].min()) if inside.any() else nearest_m(obstacle)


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
    """ObstacleStage's pipeline settings with the other settings at their defaults."""
    return ObstacleStage(algo=algo, max_range=max_range, floor=remove_floor).pipeline()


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
    r: Rectification | None,
    margin: float = config.OBSTACLE_MARGIN,
    disp_err_px: float = config.OBSTACLE_DISP_ERR,
    max_margin: float = config.OBSTACLE_MAX_MARGIN,
) -> PipelineResult:
    """Copy of `result` with every polytope grown by margin + depth error at the obstacle's
    median Z, capped at max_margin. The error is mostly along the viewing ray, so growing
    in every direction is conservative sideways. Without a rectification (depth that
    didn't come from this rig, e.g. a synthetic scene) only the base margin is added."""
    if margin < 0 or disp_err_px < 0 or max_margin < margin:
        raise ValueError("need margin >= 0, disp_err >= 0 and max_margin >= margin")
    obstacles = []
    for o in result.obstacles:
        err = depth_error_m(float(centre_m(o)[2]), r, disp_err_px) if r is not None else 0.0
        m = min(margin + err, max_margin)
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
                ## polytopes carry the track id too, so too-close hits name the right one
                polys = {
                    name: [replace(p, obstacle_id=t.id) for p in parts]
                    for name, parts in t.obstacle.polytopes.items()
                }
                out.append(replace(t.obstacle, id=t.id, polytopes=polys))
        counts = {**result.counts, "detected": len(result.obstacles), "tracks": len(self.tracks)}
        return replace(result, obstacles=out, counts=counts)


def check_safety(
    result: PipelineResult,
    algo: str,
    too_close: float = config.OBSTACLE_TOO_CLOSE,
    body_radius: float = config.OBSTACLE_BODY_RADIUS,
) -> SafetyReport | None:
    """Too-close check on `algo`'s polytopes, as they are (margin included): exact distance
    from a sphere of body_radius around the camera origin. None if too_close is 0 (off).

    If the distance solver fails, the report says too close (with no hits) rather than
    clear: a false alarm is safer than a missed one."""
    if too_close <= 0:
        return None
    polys = [p for o in result.obstacles for p in o.polytopes.get(algo, [])]
    try:
        return check_too_close(polys, too_close, body_radius=body_radius)
    except RuntimeError as e:
        log.warning("too-close check failed, reporting too close: %s", e)
        return SafetyReport(True, 0.0, 0.0, (), 0, 0)


@dataclass
class ObstacleStage:
    """The obstacle stage on one disparity map: depth frame (flying pixels removed,
    strided) -> polytope3d with one fitter -> margin -> tracker (if any) -> too-close
    check. `algo` may be changed between runs; `replace(stage, ...)` gives a validated
    copy with other settings (and the same tracker).

    Pipeline settings for live stereo: outlier statistics normalized by range, and (if
    floor) a floor tolerance that grows with Z² like stereo depth error does. Floor
    removal is off by default: on a drone the floor may be out of view and RANSAC would
    then remove some other plane, such as a wall. The pipeline's margin is left at 0;
    inflate() adds a distance-dependent one. Placeholders until tuned."""

    algo: str = config.OBSTACLE_ALGO
    max_range: float = config.OBSTACLE_MAX_RANGE
    min_range: float = 0.3
    depth_edge_m: float = 0.0
    voxel_size: float = 0.03
    min_voxel_points: int = 1
    outlier_k: int = 16
    outlier_std_ratio: float = 2.0
    range_normalized: bool = True
    floor: bool = config.OBSTACLE_FLOOR
    include_plane_slabs: bool = False
    floor_threshold: float = 0.02
    floor_threshold_per_z2: float = 0.01
    floor_max_tilt_deg: float = 30.0
    cluster_method: str = "euclidean"
    eps: float = 0.08
    min_points: int = 10
    edge_px: float = config.OBSTACLE_EDGE_PX
    stride: int = config.OBSTACLE_STRIDE
    margin: float = config.OBSTACLE_MARGIN
    disp_err: float = config.OBSTACLE_DISP_ERR
    max_margin: float = config.OBSTACLE_MAX_MARGIN
    too_close: float = config.OBSTACLE_TOO_CLOSE  # m, 0 = off
    body_radius: float = config.OBSTACLE_BODY_RADIUS
    tracker: ObstacleTracker | None = field(default=None, repr=False)
    last_frame: DepthFrame | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.margin < 0 or self.disp_err < 0 or self.max_margin < self.margin:
            raise ValueError("need margin >= 0, disp_err >= 0 and max_margin >= margin")
        if self.too_close < 0 or self.body_radius < 0:
            raise ValueError("too-close distance and body radius must be >= 0")
        self.pipeline()  # unknown fitter, bad range

    def pipeline(self) -> PipelineConfig:
        return PipelineConfig(
            min_range=self.min_range,
            max_range=self.max_range,
            depth_edge_m=self.depth_edge_m,
            min_voxel_points=self.min_voxel_points,
            voxel_size=self.voxel_size,
            outlier_k=self.outlier_k,
            outlier_std_ratio=self.outlier_std_ratio,
            outlier_range_normalized=self.range_normalized,
            remove_floor=self.floor,
            include_plane_slabs=self.include_plane_slabs,
            floor_threshold=self.floor_threshold,
            floor_threshold_per_z2=self.floor_threshold_per_z2,
            floor_max_tilt_deg=self.floor_max_tilt_deg,
            cluster_method=self.cluster_method,
            eps=self.eps,
            min_points=self.min_points,
            algorithms=(self.algo,),
        )

    def settings(self) -> dict:
        """The plain settings (everything but the tracker and the last frame)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name in _STAGE_SETTINGS}

    def run(
        self, disp: np.ndarray, r: Rectification, frame_id: int = 0, t_capture_us: int = 0
    ) -> tuple[PipelineResult, SafetyReport | None]:
        frame = to_depth_frame(disp, r, frame_id, t_capture_us, self.edge_px, self.stride)
        return self.run_frame(frame, r)

    def run_frame(
        self, frame: DepthFrame, r: Rectification | None = None
    ) -> tuple[PipelineResult, SafetyReport | None]:
        """The stage from a depth frame on. With r None (a frame that didn't come from the
        rig, e.g. a synthetic scene) the margin has no depth-error term and the tracker
        is skipped."""
        self.last_frame = frame  # for viewers that show the whole scene
        result = run_pipeline(frame, self.pipeline())
        result = inflate(result, r, self.margin, self.disp_err, self.max_margin)
        if self.tracker is not None and r is not None:
            result = self.tracker.update(result, r)
        return result, check_safety(result, self.algo, self.too_close, self.body_radius)


_STAGE_SETTINGS = tuple(f.name for f in fields(ObstacleStage) if f.init and f.name != "tracker")


def alert_text(report: SafetyReport) -> str:
    if not report.hits:
        return "TOO CLOSE (distance check failed)"
    n = len(report.hits)
    return f"TOO CLOSE {report.hits[0].clearance:.2f} m" + (f" ({n} polytopes)" if n > 1 else "")


def nearest_m(obstacle) -> float:
    return float(obstacle.points[:, 2].min())


def total_ms(result: PipelineResult) -> float:
    return sum(result.timings_ms.values())


def summary(result: PipelineResult, report: SafetyReport | None = None) -> str:
    """One line for the log: obstacle count, nearest distances, floor, too close, time."""
    near = sorted(nearest_m(o) for o in result.obstacles)
    dists = " ".join(f"{z:.2f}" for z in near[:5]) + (" ..." if len(near) > 5 else "")
    text = f"{len(result.obstacles)} obstacles" + (f" (nearest m: {dists})" if near else "")
    if "detected" in result.counts:
        text += (
            f", {result.counts['detected']} detected this frame, {result.counts['tracks']} tracks"
        )
    if result.floor is not None or "floor" in result.timings_ms:
        text += f", floor {'found' if result.floor is not None else 'not found'}"
    if report is not None:
        text += ", " + (alert_text(report) if report.too_close else "none too close")
    return text + f", {total_ms(result):.0f} ms"


def draw(
    view: np.ndarray,
    result: PipelineResult,
    k: Intrinsics,
    algo: str,
    report: SafetyReport | None = None,
    max_range: float = config.OBSTACLE_MAX_RANGE,
) -> None:
    """Outline each obstacle's polytope(s) on the left half of `view` (in place), coloured
    by distance like the disparity view (red = near, blue = max_range), with the distance
    to its nearest point, and add an obstacle count line at the top left. Polytopes in
    `report.hits` are drawn thick, with a red TOO CLOSE line."""
    hit = {(h.obstacle_id, h.part_id) for h in report.hits} if report else set()
    for o in result.obstacles:
        color = distance_color(nearest_m(o), max_range)
        drawn = False
        for poly in o.polytopes.get(algo, []):
            try:
                v = poly.vertices()
            except DegenerateGeometry:
                continue
            if (v[:, 2] <= 0.05).any():  # reaches behind the camera: projection is meaningless
                continue
            uv = project_points(v, k)
            outline = cv.convexHull(np.round(uv).astype(np.int32))
            thick = 2 if (poly.obstacle_id, poly.part_id) in hit else 1
            c = distance_color(part_distance(poly, o), max_range)
            cv.polylines(view[:, : k.width], [outline], True, c, thick, cv.LINE_AA)
            drawn = True
        if not drawn:
            continue
        ## Label at the obstacle's nearest point: it was seen, so it is in the image even
        ## when the outline is bigger than the image (a wall, or an obstacle up close).
        u, v = project_points(o.points[[int(np.argmin(o.points[:, 2]))]], k)[0]
        cv.circle(view[:, : k.width], (round(float(u)), round(float(v))), 2, color, -1, cv.LINE_AA)
        org = (int(np.clip(u + 4, 0, k.width - 40)), int(np.clip(v - 4, 10, k.height - 3)))
        _text(view, f"{nearest_m(o):.2f}m", org, color)
    floor = "  no floor" if result.floor is None and "floor" in result.timings_ms else ""
    line = f"{len(result.obstacles)} obstacles ({algo}) {total_ms(result):.0f} ms{floor}"
    _text(view, line, (6, 48), (255, 255, 255))
    if report is not None and report.too_close:
        _text(view, alert_text(report), (6, 64), ALERT)


def _text(view, text, org, color, scale=0.42):
    ## Outline from 1 px offsets: a thicker stroke widens every glyph's advance in OpenCV,
    ## so a thick black copy drifts right of the text and leaves a ghost.
    x, y = org
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        cv.putText(
            view, text, (x + dx, y + dy), cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv.LINE_AA
        )
    cv.putText(view, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


def top_down(
    result: PipelineResult | None,
    report: SafetyReport | None,
    algo: str,
    k: Intrinsics,
    max_range: float,
    size: int,
    too_close: float = 0.0,
) -> np.ndarray:
    """Square BGR bird's-eye view (size x size px): X right, Z (forward) up, camera at the
    bottom centre. Shows the field of view, a ring per metre, the too-close distance (red,
    dashed), each obstacle's points and its polytope(s) seen from above, filled. Too-close
    polytopes are outlined thicker, with a white line from the camera to their nearest
    point. Polytopes and points are coloured by distance like the disparity view (scale on
    the right). Text, lines and points grow with `size` (drawn for 240 px)."""
    f = max(1.0, size / 240)  # size relative to the image-height panel
    font, line, dot = 0.42 * f**0.7, max(1, round(f * 0.75)), max(1, round(f * 0.75))
    img = np.full((size, size, 3), 24, np.uint8)
    cam = np.array([size / 2, size - 8 * f])
    scale = (size - 14 * f) / max_range  # px per metre; leaves room for the camera marker

    def px(xz: np.ndarray) -> np.ndarray:
        return np.round(cam + xz * [scale, -scale]).astype(np.int32)

    c0 = tuple(int(v) for v in cam)
    for z in np.arange(1.0, max_range + 1e-6, 1.0):
        cv.circle(img, c0, int(z * scale), (70, 70, 70), line, cv.LINE_AA)
        org = (c0[0] + int(3 * f), int(cam[1] - z * scale + 12 * f))
        _text(img, f"{z:g}m", org, (140, 140, 140), font)
    if too_close > 0:
        r_px = int(too_close * scale)
        for a in range(180, 360, 10):  # dashed half circle in front of the camera
            cv.ellipse(img, c0, (r_px, r_px), 0, a, a + 5, ALERT, line, cv.LINE_AA)
    for u in (0, k.width):  # field-of-view edges: x = (u - cx) / fx * z
        x = (u - k.cx) / k.fx * max_range
        end = tuple(px(np.array([x, max_range])))
        cv.line(img, c0, end, (90, 90, 90), line, cv.LINE_AA)

    ## distance scale on the right, aligned with Z: red at the camera, blue at max_range
    bar_x = size - int(10 * f)
    zs = np.linspace(0, max_range, 256)
    ys = np.round(cam[1] - zs * scale).astype(int)
    for z_c, y0, y1 in zip(distance_colors(zs, max_range), ys[:-1], ys[1:]):
        cv.rectangle(img, (bar_x, int(y1)), (size - int(3 * f), int(y0)), tuple(int(c) for c in z_c), -1)

    if result is not None:
        hit = {(h.obstacle_id, h.part_id) for h in report.hits} if report else set()
        overlay = img.copy()
        outlines = []
        for o in result.obstacles:
            for poly in o.polytopes.get(algo, []):
                try:
                    v = poly.vertices()
                except DegenerateGeometry:
                    continue
                c = distance_color(part_distance(poly, o), max_range)
                outline = cv.convexHull(px(v[:, [0, 2]]))
                cv.fillPoly(overlay, [outline], c)
                thick = 2 * line if (poly.obstacle_id, poly.part_id) in hit else line
                outlines.append((outline, c, thick))
        img = cv.addWeighted(overlay, 0.35, img, 0.65, 0)
        for outline, c, thick in outlines:
            cv.polylines(img, [outline], True, c, thick, cv.LINE_AA)
        for o in result.obstacles:
            pts = px(o.points[:, [0, 2]])
            colors = distance_colors(o.points[:, 2], max_range)
            for dy in range(dot):  # dot x dot squares, so points stay visible when large
                for dx in range(dot):
                    q = pts + [dx, dy]
                    ok = (q >= 0).all(1) & (q < size).all(1)
                    img[q[ok, 1], q[ok, 0]] = colors[ok]
        for h in report.hits if report else ():  # camera -> nearest point of each hit
            end = tuple(px(np.asarray(h.closest_point)[[0, 2]]))
            cv.line(img, c0, end, (255, 255, 255), line, cv.LINE_AA)
    cv.drawMarker(img, c0, (255, 255, 255), cv.MARKER_TRIANGLE_UP, int(8 * f), line)
    _text(img, "top-down", (int(6 * f), int(16 * f)), (255, 255, 255), font)
    return img


def parse_size(text: str) -> tuple[int, int]:
    """'WxH' -> (W, H), both > 0."""
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"size must look like WxH (e.g. 1280x800), got {text!r}") from None
    if w <= 0 or h <= 0:
        raise ValueError(f"size needs W, H > 0, got {text!r}")
    return w, h


class Viewer3D:
    """Open3D window for the live obstacle stage: the whole scene's points in grey, each
    obstacle's points and polytope wireframes coloured by distance like the disparity view
    (red = near), and a white line from the camera to the nearest point of each too-close
    polytope. Viewed from behind the camera (Y down, Z forward) until you move it. Needs a
    display."""

    def __init__(
        self, max_range: float, size: str = config.OBSTACLE_3D_SIZE, title: str = "obstacles 3D"
    ):
        import open3d as o3d

        self.o3d, self.max_range = o3d, max_range
        self.vis = o3d.visualization.Visualizer()
        w, h = parse_size(size)
        if not self.vis.create_window(title, w, h):
            raise RuntimeError("could not open the 3D window (no display?)")
        opt = self.vis.get_render_option()
        opt.point_size = 2.0
        opt.background_color = np.array([0.1, 0.1, 0.1])
        self._placed = False

    def show(self, result: PipelineResult, report: SafetyReport | None, algo: str, frame=None):
        from polytope3d.viewer import polytope_wireframe

        o3d, vec3 = self.o3d, self.o3d.utility.Vector3dVector

        def rgb(bgr: np.ndarray) -> np.ndarray:
            return bgr[..., ::-1].astype(np.float64) / 255

        def lines(points, edges, color) -> object:
            ls = o3d.geometry.LineSet()
            ls.points = vec3(np.asarray(points, np.float64))
            ls.lines = o3d.utility.Vector2iVector(np.asarray(edges, np.int32))
            ls.paint_uniform_color(color)
            return ls

        geoms = [o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)]
        for o in result.obstacles:
            pcd = o3d.geometry.PointCloud()
            pcd.points = vec3(o.points.astype(np.float64))
            pcd.colors = vec3(rgb(distance_colors(o.points[:, 2], self.max_range)))
            geoms.append(pcd)
            for poly in o.polytopes.get(algo, []):
                try:
                    verts, edges = polytope_wireframe(poly)
                except (DegenerateGeometry, RuntimeError):  # RuntimeError: Qhull
                    continue
                c = rgb(np.array(distance_color(part_distance(poly, o), self.max_range)))
                geoms.append(lines(verts, edges, c))
        for h in report.hits if report else ():
            geoms.append(lines([np.zeros(3), h.closest_point], [[0, 1]], (1.0, 1.0, 1.0)))
        if frame is not None:
            pts = depth_to_points(frame, 0.1, self.max_range)
            if len(pts):
                scene = self.o3d.geometry.PointCloud()
                scene.points = self.o3d.utility.Vector3dVector(pts.astype(np.float64))
                scene.paint_uniform_color((0.6, 0.6, 0.6))
                geoms.insert(0, scene)  # first, so obstacle points draw on top
        self.vis.clear_geometries()
        for g in geoms:
            self.vis.add_geometry(g, reset_bounding_box=not self._placed)
        if not self._placed:  # first frame: fit the scene, seen from behind and above the camera
            ctr = self.vis.get_view_control()
            ctr.set_front([0.0, -0.5, -1.0])
            ctr.set_up([0.0, -1.0, 0.0])
            ctr.set_zoom(0.7)
            self._placed = True

    def poll(self) -> bool:
        """Handle window events and redraw; False once the window was closed."""
        alive = self.vis.poll_events()
        self.vis.update_renderer()
        return alive

    def close(self) -> None:
        self.vis.destroy_window()
