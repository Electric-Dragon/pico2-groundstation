"""Unified single-window browser cockpit for pico2-groundstation + polytope3d.

Serves a zero-dependency, 100%-offline local web app (http://127.0.0.1:8080) showing:
  - Interactive 3D point cloud + polytopes + too-close lines (drag orbit, scroll zoom, shift-drag pan)
  - Top-down bird's-eye obstacle map
  - Raw Left | Right stereo camera footage
  - Rectified Left + 2D polytope outlines & distances
  - Colour-coded depth / disparity map
Right sidebar exposes every depth, preprocessing, floor, clustering, polytope, margin, tracker,
and safety parameter live without relaunching. Errors are caught per-frame and auto-recover.
"""

import json
import threading
import time
import traceback
import webbrowser
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2 as cv
import numpy as np

from polytope3d.algos import ALL_ALGORITHMS
from polytope3d.contracts import DepthFrame
from polytope3d.io import list_sequence, load_frame, save_frame
from polytope3d.pipeline import PipelineConfig, PipelineResult, run_pipeline
from polytope3d.polytope import DegenerateGeometry
from polytope3d.reconstruction import depth_to_points
from polytope3d.safety import SafetyReport
from polytope3d.scenes import get_scene
from polytope3d.viewer import polytope_wireframe

from . import config, obstacles
from .depth import ALGORITHMS as DEPTH_ALGOS
from .depth import create as create_matcher
from .depth.cli import colorize as colorize_disp
from .depth.wls import WLS
from .receiver import Receiver
from .rectify import DEFAULT_CALIB, Rectification, Rectifier


@dataclass
class LiveParams:
    # Depth matcher
    depth_algo: str = config.DEPTH_ALGO
    num_disparities: int = config.NUM_DISPARITIES
    wls: bool = config.WLS
    wls_lambda: float = config.WLS_LAMBDA
    wls_sigma: float = config.WLS_SIGMA
    wls_fill: bool = config.WLS_FILL
    # Polytope3D pipeline
    algo: str = config.OBSTACLE_ALGO
    cluster_method: str = "euclidean"
    min_range: float = 0.3
    max_range: float = config.OBSTACLE_MAX_RANGE
    voxel_size: float = 0.03
    eps: float = 0.08
    min_points: int = 10
    outlier_k: int = 16
    outlier_std_ratio: float = 2.0
    range_normalized: bool = True
    remove_floor: bool = config.OBSTACLE_FLOOR
    floor_threshold: float = 0.02
    floor_threshold_per_z2: float = 0.01
    floor_max_tilt_deg: float = 30.0
    # Stereo filtering, inflation, tracking & safety
    edge_px: float = config.OBSTACLE_EDGE_PX
    stride: int = config.OBSTACLE_STRIDE
    margin: float = config.OBSTACLE_MARGIN
    disp_err: float = config.OBSTACLE_DISP_ERR
    max_margin: float = config.OBSTACLE_MAX_MARGIN
    too_close: float = config.OBSTACLE_TOO_CLOSE
    body_radius: float = config.OBSTACLE_BODY_RADIUS
    tracker_confirm: str = config.OBSTACLE_CONFIRM
    tracker_hold: int = config.OBSTACLE_HOLD

    def to_pipeline_config(self) -> PipelineConfig:
        max_r = max(0.2, float(self.max_range))
        min_r = max(0.05, min(float(self.min_range), max_r - 0.1))
        algo = self.algo if self.algo in ALL_ALGORITHMS else ALL_ALGORITHMS[0]
        cm = self.cluster_method if self.cluster_method in ("euclidean", "dbscan") else "euclidean"
        return PipelineConfig(
            min_range=min_r,
            max_range=max_r,
            voxel_size=max(0.0, float(self.voxel_size)),
            outlier_k=max(1, int(self.outlier_k)),
            outlier_std_ratio=max(0.1, float(self.outlier_std_ratio)),
            outlier_range_normalized=bool(self.range_normalized),
            remove_floor=bool(self.remove_floor),
            floor_threshold=max(0.001, float(self.floor_threshold)),
            floor_threshold_per_z2=max(0.0, float(self.floor_threshold_per_z2)),
            floor_max_tilt_deg=float(np.clip(self.floor_max_tilt_deg, 1.0, 89.0)),
            cluster_method=cm,
            eps=max(0.005, float(self.eps)),
            min_points=max(1, int(self.min_points)),
            algorithms=(algo,),
            margin=0.0,
        )


def _colorize_depth(depth: np.ndarray, max_range: float) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if valid.any():
        out[valid] = obstacles.distance_colors(depth[valid], max_range)
    return out


def _encode_jpg(bgr: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv.imencode(".jpg", bgr, [int(cv.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def _placeholder_bgr(text: str, w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    cv.putText(img, text, (16, h // 2), cv.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv.LINE_AA)
    return img


class CockpitEngine:
    """Background stereo + polytope3d worker with per-frame error recovery."""

    def __init__(
        self,
        *,
        mode: str,
        params: LiveParams,
        scene_name: str = "stress",
        seed: int = 1,
        recording_dir: Path | None = None,
        images: tuple[Path, Path] | None = None,
        calib_path: Path = DEFAULT_CALIB,
        port: int = config.PORT,
        record_dir: Path | None = None,
    ):
        self.mode = mode
        self.params = params
        self.scene_name = scene_name
        self.seed = seed
        self.recording_dir = recording_dir
        self.images = images
        self.calib_path = calib_path
        self.port = port

        self._lock = threading.Lock()
        self._dirty = threading.Event()
        self._dirty.set()
        self._stop = threading.Event()
        self._paused = False
        self._recording = record_dir is not None
        self._record_dir = record_dir
        self._frame_idx = 0
        self._n_frames = 1
        self._seq = 0
        self._matcher_key = None
        self._tracker_key = None
        self._tracker = None

        self._last_frame: DepthFrame | None = None
        self._last_left: np.ndarray | None = None
        self._last_right: np.ndarray | None = None
        self._last_disp: np.ndarray | None = None
        self._last_rect: Rectification | None = None
        self._offline_frames: list[DepthFrame] = []

        self.jpegs: dict[str, bytes] = {
            "raw": _encode_jpg(_placeholder_bgr("Waiting for stereo pair...", 640, 240)),
            "cam": _encode_jpg(_placeholder_bgr("Waiting for camera...")),
            "depth": _encode_jpg(_placeholder_bgr("Waiting for depth...")),
            "top": _encode_jpg(_placeholder_bgr("Waiting for top-down...", 360, 360)),
        }
        self.state_payload: dict = {
            "seq": 0,
            "mode": mode,
            "status": f"Starting ({mode})...",
            "alert": "",
            "too_close": False,
            "paused": False,
            "recording": self._recording,
            "frame_idx": 0,
            "n_frames": 1,
            "scene3d": {"pts": [], "lines": [], "hits": []},
        }

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._dirty.set()

    def _report_error(self, exc: Exception, where: str = "") -> None:
        traceback.print_exc()
        prefix = f"{where}: " if where else ""
        with self._lock:
            self._seq += 1
            self.state_payload["seq"] = self._seq
            self.state_payload["status"] = f"Error ({prefix}{exc}) — waiting to recover..."

    def get_config_meta(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "params": asdict(self.params),
                "algos": list(ALL_ALGORITHMS),
                "depth_algos": list(DEPTH_ALGOS),
                "paused": self._paused,
                "recording": self._recording,
                "n_frames": self._n_frames,
            }

    def update_params(self, updates: dict) -> dict:
        with self._lock:
            for k, v in updates.items():
                if not hasattr(self.params, k):
                    continue
                cur = getattr(self.params, k)
                try:
                    if isinstance(cur, bool):
                        setattr(self.params, k, bool(v))
                    elif isinstance(cur, int):
                        setattr(self.params, k, int(round(float(v))))
                    elif isinstance(cur, float):
                        setattr(self.params, k, float(v))
                    else:
                        setattr(self.params, k, str(v))
                except (TypeError, ValueError):
                    continue
            # Safeguard clamps so no slider combination can ever crash the pipeline
            self.params.stride = max(1, int(self.params.stride))
            self.params.num_disparities = max(
                16, min(128, int(round(self.params.num_disparities / 16)) * 16)
            )
            self.params.max_range = max(0.3, float(self.params.max_range))
            self.params.min_range = max(
                0.05, min(float(self.params.min_range), self.params.max_range - 0.1)
            )
            self.params.voxel_size = max(0.0, float(self.params.voxel_size))
            self.params.eps = max(0.005, float(self.params.eps))
            self.params.min_points = max(1, int(self.params.min_points))
            self.params.outlier_k = max(1, int(self.params.outlier_k))
            self.params.outlier_std_ratio = max(0.1, float(self.params.outlier_std_ratio))
            self.params.edge_px = max(0.0, float(self.params.edge_px))
            self.params.margin = max(0.0, float(self.params.margin))
            self.params.disp_err = max(0.0, float(self.params.disp_err))
            self.params.max_margin = max(self.params.margin, float(self.params.max_margin))
            self.params.too_close = max(0.0, float(self.params.too_close))
            self.params.body_radius = max(0.0, float(self.params.body_radius))
            self.params.tracker_hold = max(0, int(self.params.tracker_hold))
            out = asdict(self.params)
        self._dirty.set()
        return out

    def action(self, name: str) -> dict:
        with self._lock:
            if name == "pause":
                self._paused = not self._paused
            elif name == "record":
                self._recording = not self._recording
                if self._recording and self._record_dir is None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self._record_dir = config.DATA_DIR / f"rec_{stamp}"
                print(
                    f"[ui] recording {'STARTED -> ' + str(self._record_dir) if self._recording else 'STOPPED'}"
                )
            elif name == "prev" and self._n_frames > 0:
                self._frame_idx = (self._frame_idx - 1) % self._n_frames
                self._dirty.set()
            elif name == "next" and self._n_frames > 0:
                self._frame_idx = (self._frame_idx + 1) % self._n_frames
                self._dirty.set()
            elif name == "print":
                p = replace(self.params)
                print("\n--- Tuned PipelineConfig ---")
                print(p.to_pipeline_config())
                print(
                    f"depth_algo={p.depth_algo!r}, num_disparities={p.num_disparities}, wls={p.wls}\n"
                    f"edge_px={p.edge_px:.1f}, stride={p.stride}, margin={p.margin:.3f}, "
                    f"disp_err={p.disp_err:.2f}, max_margin={p.max_margin:.2f}, "
                    f"too_close={p.too_close:.2f}, body_radius={p.body_radius:.2f}\n"
                )
            self.state_payload["paused"] = self._paused
            self.state_payload["recording"] = self._recording
            return {"paused": self._paused, "recording": self._recording}

    def _make_matcher(self, p: LiveParams):
        nd = max(16, int(round(p.num_disparities / 16)) * 16)
        m = create_matcher(p.depth_algo, num_disparities=nd)
        if p.wls:
            m = WLS(m, p.wls_lambda, p.wls_sigma, p.wls_fill)
        return m

    def _get_tracker(self, p: LiveParams):
        key = (p.tracker_confirm, p.tracker_hold, p.disp_err)
        if key != self._tracker_key:
            self._tracker_key = key
            try:
                t = obstacles.ObstacleTracker(
                    p.tracker_confirm, p.tracker_hold, config.OBSTACLE_GATE, p.disp_err
                )
                self._tracker = t if t.active else None
            except ValueError as exc:
                self._report_error(exc, "tracker")
                self._tracker = None
        return self._tracker

    def _process(
        self,
        frame: DepthFrame,
        p: LiveParams,
        left_gray: np.ndarray | None = None,
        right_gray: np.ndarray | None = None,
        disp: np.ndarray | None = None,
        rect: Rectification | None = None,
        num_disp: int = config.NUM_DISPARITIES,
        use_tracker: bool = False,
    ):
        cfg = p.to_pipeline_config()
        result = run_pipeline(frame, cfg)
        if rect is not None:
            result = obstacles.inflate(
                result, rect, p.margin, p.disp_err, max(p.margin, p.max_margin)
            )
            if use_tracker:
                tracker = self._get_tracker(p)
                if tracker is not None:
                    result = tracker.update(result, rect)
        elif p.margin > 0:
            obs_inf = [
                replace(
                    o,
                    polytopes={
                        k: [poly.inflated(p.margin) for poly in parts]
                        for k, parts in o.polytopes.items()
                    },
                )
                for o in result.obstacles
            ]
            result = replace(result, obstacles=obs_inf)

        report = obstacles.check_safety(result, p.algo, p.too_close, p.body_radius)

        depth_bgr = (
            colorize_disp(disp, num_disp)
            if disp is not None
            else _colorize_depth(frame.depth, p.max_range)
        )
        if left_gray is not None and rect is not None:
            cam_bgr = cv.cvtColor(left_gray, cv.COLOR_GRAY2BGR)
            draw_k = obstacles.intrinsics(rect, left_gray.shape[1], left_gray.shape[0])
            if right_gray is not None:
                raw_bgr = np.hstack([cam_bgr, cv.cvtColor(right_gray, cv.COLOR_GRAY2BGR)])
            else:
                raw_bgr = cam_bgr.copy()
        else:
            cam_bgr = (depth_bgr.astype(np.float32) * 0.45).astype(np.uint8)
            draw_k = frame.intrinsics
            raw_bgr = _placeholder_bgr("Raw L|R available in live / --images mode", 640, 240)

        obstacles.draw(cam_bgr, result, draw_k, p.algo, report, p.max_range)
        top_bgr = obstacles.top_down(
            result, report, p.algo, draw_k, p.max_range, 360, p.too_close
        )

        scene3d = self._pack_3d(frame, result, report, p)
        ms = obstacles.total_ms(result)
        idx_txt = f" [{self._frame_idx + 1}/{self._n_frames}]" if self.mode == "recording" else ""
        status = f"{self.mode}{idx_txt} | {p.algo} | {len(result.obstacles)} obs | {ms:.0f} ms"
        if report and report.too_close:
            alert = obstacles.alert_text(report)
            too_close = True
        else:
            clr = (
                f"{report.min_clearance:.2f} m"
                if report and np.isfinite(report.min_clearance)
                else "clear"
            )
            alert = f"Clearance: {clr}"
            too_close = False

        j_raw = _encode_jpg(raw_bgr)
        j_cam = _encode_jpg(cam_bgr)
        j_depth = _encode_jpg(depth_bgr)
        j_top = _encode_jpg(top_bgr)

        with self._lock:
            self._seq += 1
            self.jpegs = {"raw": j_raw, "cam": j_cam, "depth": j_depth, "top": j_top}
            self.state_payload = {
                "seq": self._seq,
                "mode": self.mode,
                "status": status,
                "alert": alert,
                "too_close": too_close,
                "paused": self._paused,
                "recording": self._recording,
                "frame_idx": self._frame_idx,
                "n_frames": self._n_frames,
                "scene3d": scene3d,
            }

    def _pack_3d(
        self, frame: DepthFrame, result: PipelineResult, report: SafetyReport | None, p: LiveParams
    ) -> dict:
        pts_out = []
        bg = depth_to_points(frame, max(0.1, p.min_range), p.max_range)
        if len(bg):
            step = max(1, len(bg) // 2500)
            for x, y, z in bg[::step]:
                pts_out.append([round(float(x), 3), round(float(y), 3), round(float(z), 3), 120, 120, 125])

        for o in result.obstacles:
            step = max(1, len(o.points) // 600)
            sub = o.points[::step]
            cols = obstacles.distance_colors(sub[:, 2], p.max_range)
            for (x, y, z), (b, g, r) in zip(sub, cols):
                pts_out.append([round(float(x), 3), round(float(y), 3), round(float(z), 3), int(r), int(g), int(b)])

        hit_ids = {(h.obstacle_id, h.part_id) for h in report.hits} if report else set()
        lines_out = []
        for o in result.obstacles:
            for poly in o.polytopes.get(p.algo, []):
                try:
                    verts, edges = polytope_wireframe(poly)
                except (DegenerateGeometry, RuntimeError):
                    continue
                is_hit = (poly.obstacle_id, poly.part_id) in hit_ids
                if is_hit:
                    rgb = [255, 40, 40]
                else:
                    b, g, r = obstacles.distance_color(obstacles.part_distance(poly, o), p.max_range)
                    rgb = [int(r), int(g), int(b)]
                vlist = [[round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)] for v in verts]
                elist = [[int(e[0]), int(e[1])] for e in edges]
                lines_out.append({"v": vlist, "e": elist, "c": rgb, "hit": is_hit})

        hits_out = (
            [[round(float(c), 3) for c in h.closest_point] for h in report.hits] if report else []
        )
        return {"pts": pts_out, "lines": lines_out, "hits": hits_out}

    def _loop(self):
        # Outer restart loop: even a setup/socket error auto-recovers instead of freezing forever
        while not self._stop.is_set():
            try:
                self._loop_impl()
                return
            except Exception as exc:
                self._report_error(exc, "worker")
                self._stop.wait(timeout=0.5)

    def _ensure_matcher(self, matcher, p: LiveParams):
        mkey = (p.depth_algo, p.num_disparities, p.wls, p.wls_lambda, p.wls_sigma, p.wls_fill)
        if matcher is None or mkey != self._matcher_key:
            try:
                matcher = self._make_matcher(p)
                self._matcher_key = mkey
            except Exception as exc:
                self._report_error(exc, "matcher")
                self._matcher_key = mkey  # avoid spinning on the same broken setting until changed
        return matcher

    def _loop_impl(self):
        if self.mode == "scene":
            scene = get_scene(self.scene_name)
            self._last_frame = scene.render(seed=self.seed)
            while not self._stop.is_set():
                if self._dirty.wait(timeout=0.1):
                    self._dirty.clear()
                    with self._lock:
                        p = replace(self.params)
                    try:
                        self._process(self._last_frame, p)
                    except Exception as exc:
                        self._report_error(exc, "scene")
        elif self.mode == "recording":
            files = list_sequence(self.recording_dir)
            if not files:
                raise FileNotFoundError(f"No .npz files in {self.recording_dir}")
            self._offline_frames = [load_frame(f) for f in files]
            self._n_frames = len(self._offline_frames)
            while not self._stop.is_set():
                with self._lock:
                    paused, idx, p = self._paused, self._frame_idx, replace(self.params)
                if self._dirty.is_set():
                    self._dirty.clear()
                    try:
                        self._process(self._offline_frames[idx], p)
                    except Exception as exc:
                        self._report_error(exc, "recording")
                elif not paused and self._n_frames > 1:
                    time.sleep(0.15)
                    with self._lock:
                        self._frame_idx = (self._frame_idx + 1) % self._n_frames
                    self._dirty.set()
                else:
                    time.sleep(0.05)
        elif self.mode == "images":
            left_raw, right_raw = (cv.imread(str(p), cv.IMREAD_GRAYSCALE) for p in self.images)
            if left_raw is None or right_raw is None:
                raise FileNotFoundError(f"Could not read images: {self.images}")
            rect = Rectifier.from_file(self.calib_path, config.ALPHA).at(left_raw.shape[::-1])
            left, right = rect.rectify(left_raw, right_raw)
            matcher = None
            while not self._stop.is_set():
                if self._dirty.wait(timeout=0.1):
                    self._dirty.clear()
                    with self._lock:
                        p = replace(self.params)
                    matcher = self._ensure_matcher(matcher, p)
                    if matcher is None:
                        continue
                    try:
                        disp = matcher.compute(left, right)
                        frame = obstacles.to_depth_frame(disp, rect, edge_px=p.edge_px, stride=p.stride)
                        self._process(frame, p, left, right, disp, rect, matcher.num_disparities)
                    except Exception as exc:
                        self._report_error(exc, "images")
        else:  # live UDP stream
            rectifier = Rectifier.from_file(self.calib_path, config.ALPHA)
            matcher = None
            with Receiver(self.port, config.HOST, config.SOURCE) as rx:
                while not self._stop.is_set():
                    with self._lock:
                        paused = self._paused
                        rec_on, rec_dir = self._recording, self._record_dir
                        p = replace(self.params)
                    matcher = self._ensure_matcher(matcher, p)
                    if matcher is None:
                        time.sleep(0.1)
                        continue
                    if paused:
                        if self._dirty.is_set() and self._last_disp is not None and self._last_rect is not None:
                            self._dirty.clear()
                            try:
                                frame = obstacles.to_depth_frame(
                                    self._last_disp, self._last_rect, edge_px=p.edge_px, stride=p.stride
                                )
                                self._process(
                                    frame, p, self._last_left, self._last_right,
                                    self._last_disp, self._last_rect, matcher.num_disparities,
                                )
                            except Exception as exc:
                                self._report_error(exc, "paused")
                        else:
                            time.sleep(0.05)
                        continue
                    pair = rx.get(timeout=0.05)
                    if pair is None:
                        continue
                    try:
                        r = rectifier.at(pair.left.image.shape[::-1])
                        left, right = r.rectify(pair.left.image, pair.right.image)
                        missing = r.rectify_missing(pair.left.missing, pair.right.missing)
                        disp = matcher.compute(left, right, missing)
                        self._last_left, self._last_right, self._last_disp, self._last_rect = left, right, disp, r
                        if rec_on and rec_dir is not None:
                            rec_frame = obstacles.to_depth_frame(
                                disp, r, pair.frame_id, pair.left.t_capture_us, edge_px=0.0, stride=1
                            )
                            save_frame(rec_dir / f"{pair.frame_id:06d}.npz", rec_frame)
                        frame = obstacles.to_depth_frame(
                            disp, r, pair.frame_id, pair.left.t_capture_us, edge_px=p.edge_px, stride=p.stride
                        )
                        self._dirty.clear()
                        self._process(
                            frame, p, left, right, disp, r, matcher.num_disparities, use_tracker=True
                        )
                    except Exception as exc:
                        self._report_error(exc, "frame")


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>pico2-groundstation — Unified 3D Cockpit</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { background: #111317; color: #e6e8ec; height: 100vh; display: flex; overflow: hidden; }
  #main { flex: 1; display: grid; grid-template-columns: 1.35fr 1fr; grid-template-rows: 1.15fr 0.9fr 0.72fr; gap: 6px; padding: 6px; min-width: 0; }
  .card { background: #181b21; border: 1px solid #2a2f3a; border-radius: 6px; display: flex; flex-direction: column; overflow: hidden; min-height: 0; }
  .card-hdr { font-size: 11px; font-weight: 600; letter-spacing: 0.4px; text-transform: uppercase; color: #9aa4b2; padding: 4px 8px; background: #1f242d; border-bottom: 1px solid #2a2f3a; display: flex; justify-content: space-between; }
  .card-body { flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden; background: #0e1014; position: relative; min-height: 0; }
  .card-body img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
  #c3d { width: 100%; height: 100%; display: block; cursor: grab; }
  #c3d:active { cursor: grabbing; }
  #raw-card { grid-column: 1 / span 2; }
  #sidebar { width: 325px; background: #181b21; border-left: 1px solid #2a2f3a; display: flex; flex-direction: column; overflow-y: auto; padding: 10px; gap: 8px; font-size: 12px; }
  #status { font-weight: 600; color: #cbd5e1; font-size: 12px; word-break: break-word; }
  #alert { padding: 6px 8px; border-radius: 5px; font-weight: 700; text-align: center; background: #153522; color: #4ade80; }
  #alert.danger { background: #4c1111; color: #ff5c5c; }
  .btn-row { display: flex; gap: 6px; }
  button { flex: 1; background: #262c38; color: #e6e8ec; border: 1px solid #384152; border-radius: 5px; padding: 6px 8px; font-size: 12px; cursor: pointer; }
  button:hover { background: #323a4a; }
  button.active { background: #b91c1c; border-color: #ef4444; color: #fff; }
  details { border: 1px solid #2a2f3a; border-radius: 6px; padding: 6px 8px; background: #14171d; }
  summary { font-weight: 700; color: #93c5fd; cursor: pointer; user-select: none; margin-bottom: 4px; }
  .ctrl { display: flex; flex-direction: column; gap: 2px; margin: 6px 0; }
  .ctrl label { display: flex; justify-content: space-between; color: #cbd5e1; font-size: 11px; }
  .ctrl input[type=range] { width: 100%; accent-color: #3b82f6; }
  .ctrl select, .ctrl input[type=text] { background: #222733; color: #e6e8ec; border: 1px solid #384152; border-radius: 4px; padding: 4px; font-size: 12px; }
  .chk { display: flex; align-items: center; gap: 6px; margin: 5px 0; cursor: pointer; font-size: 11.5px; }
</style>
</head>
<body>
<div id="main">
  <div class="card">
    <div class="card-hdr"><span>Interactive 3D (drag orbit &middot; scroll zoom &middot; shift-drag pan &middot; dblclick reset)</span><span id="pts-info"></span></div>
    <div class="card-body"><canvas id="c3d"></canvas></div>
  </div>
  <div class="card">
    <div class="card-hdr"><span>Top-Down Bird's-Eye</span></div>
    <div class="card-body"><img id="img-top" alt="top-down"></div>
  </div>
  <div class="card">
    <div class="card-hdr"><span>Camera + 2D Polytopes</span></div>
    <div class="card-body"><img id="img-cam" alt="camera"></div>
  </div>
  <div class="card">
    <div class="card-hdr"><span>Colour Depth / Disparity</span></div>
    <div class="card-body"><img id="img-depth" alt="depth"></div>
  </div>
  <div class="card" id="raw-card">
    <div class="card-hdr"><span>Raw Stereo Footage (Left | Right)</span></div>
    <div class="card-body"><img id="img-raw" alt="raw"></div>
  </div>
</div>

<div id="sidebar">
  <div id="status">Connecting...</div>
  <div id="alert">Clearance: --</div>
  <div class="btn-row">
    <button id="btn-pause" onclick="sendAction('pause')">Pause</button>
    <button id="btn-record" onclick="sendAction('record')">Record</button>
  </div>
  <div class="btn-row" id="row-step" style="display:none">
    <button onclick="sendAction('prev')">&laquo; Prev</button>
    <button onclick="sendAction('next')">Next &raquo;</button>
  </div>
  <div class="btn-row">
    <button onclick="resetCam()">Reset 3D View</button>
    <button onclick="sendAction('print')">Print Config</button>
  </div>

  <details open>
    <summary>Depth Matcher</summary>
    <div class="ctrl"><label>Depth algorithm</label><select id="p-depth_algo"></select></div>
    <div class="ctrl"><label><span>Num disparities (px)</span><span id="v-num_disparities"></span></label><input type="range" id="p-num_disparities" min="16" max="128" step="16"></div>
    <label class="chk"><input type="checkbox" id="p-wls"> WLS edge-aware filter</label>
    <div class="ctrl"><label><span>WLS lambda</span><span id="v-wls_lambda"></span></label><input type="range" id="p-wls_lambda" min="1000" max="20000" step="500"></div>
    <div class="ctrl"><label><span>WLS sigma</span><span id="v-wls_sigma"></span></label><input type="range" id="p-wls_sigma" min="0.5" max="3.0" step="0.1"></div>
    <label class="chk"><input type="checkbox" id="p-wls_fill"> WLS fill holes</label>
  </details>

  <details open>
    <summary>Polytope &amp; Pipeline</summary>
    <div class="ctrl"><label>Polytope algorithm</label><select id="p-algo"></select></div>
    <div class="ctrl"><label>Clustering method</label><select id="p-cluster_method"><option value="euclidean">euclidean</option><option value="dbscan">dbscan</option></select></div>
    <div class="ctrl"><label><span>Min range (m)</span><span id="v-min_range"></span></label><input type="range" id="p-min_range" min="0.1" max="2.0" step="0.05"></div>
    <div class="ctrl"><label><span>Max range (m)</span><span id="v-max_range"></span></label><input type="range" id="p-max_range" min="0.5" max="10.0" step="0.1"></div>
    <div class="ctrl"><label><span>Voxel size (m)</span><span id="v-voxel_size"></span></label><input type="range" id="p-voxel_size" min="0.0" max="0.10" step="0.005"></div>
    <div class="ctrl"><label><span>Cluster eps (m)</span><span id="v-eps"></span></label><input type="range" id="p-eps" min="0.02" max="0.30" step="0.005"></div>
    <div class="ctrl"><label><span>Min cluster points</span><span id="v-min_points"></span></label><input type="range" id="p-min_points" min="3" max="60" step="1"></div>
    <div class="ctrl"><label><span>Outlier k</span><span id="v-outlier_k"></span></label><input type="range" id="p-outlier_k" min="4" max="40" step="2"></div>
    <div class="ctrl"><label><span>Outlier std ratio</span><span id="v-outlier_std_ratio"></span></label><input type="range" id="p-outlier_std_ratio" min="0.5" max="4.0" step="0.1"></div>
    <label class="chk"><input type="checkbox" id="p-range_normalized"> Range-normalized outliers</label>
  </details>

  <details>
    <summary>Floor Removal</summary>
    <label class="chk"><input type="checkbox" id="p-remove_floor"> Remove floor (RANSAC)</label>
    <div class="ctrl"><label><span>Floor threshold (m)</span><span id="v-floor_threshold"></span></label><input type="range" id="p-floor_threshold" min="0.005" max="0.10" step="0.005"></div>
    <div class="ctrl"><label><span>Floor thresh / Z&sup2;</span><span id="v-floor_threshold_per_z2"></span></label><input type="range" id="p-floor_threshold_per_z2" min="0.0" max="0.05" step="0.002"></div>
    <div class="ctrl"><label><span>Max tilt (deg)</span><span id="v-floor_max_tilt_deg"></span></label><input type="range" id="p-floor_max_tilt_deg" min="5" max="60" step="5"></div>
  </details>

  <details open>
    <summary>Stereo, Margin &amp; Safety</summary>
    <div class="ctrl"><label><span>Flying-px edge (px)</span><span id="v-edge_px"></span></label><input type="range" id="p-edge_px" min="0.0" max="8.0" step="0.5"></div>
    <div class="ctrl"><label><span>Pixel stride</span><span id="v-stride"></span></label><input type="range" id="p-stride" min="1" max="4" step="1"></div>
    <div class="ctrl"><label><span>Base margin (m)</span><span id="v-margin"></span></label><input type="range" id="p-margin" min="0.0" max="0.30" step="0.01"></div>
    <div class="ctrl"><label><span>Disp error (px)</span><span id="v-disp_err"></span></label><input type="range" id="p-disp_err" min="0.0" max="2.0" step="0.1"></div>
    <div class="ctrl"><label><span>Max margin (m)</span><span id="v-max_margin"></span></label><input type="range" id="p-max_margin" min="0.05" max="1.0" step="0.05"></div>
    <div class="ctrl"><label><span>Too-close alarm (m)</span><span id="v-too_close"></span></label><input type="range" id="p-too_close" min="0.0" max="5.0" step="0.1"></div>
    <div class="ctrl"><label><span>Body radius (m)</span><span id="v-body_radius"></span></label><input type="range" id="p-body_radius" min="0.0" max="1.0" step="0.05"></div>
    <div class="ctrl"><label>Tracker confirm (N/M)</label><input type="text" id="p-tracker_confirm" value="1/1"></div>
    <div class="ctrl"><label><span>Tracker hold (frames)</span><span id="v-tracker_hold"></span></label><input type="range" id="p-tracker_hold" min="0" max="10" step="1"></div>
  </details>
</div>

<script>
const canvas = document.getElementById('c3d');
const ctx = canvas.getContext('2d');
let scene3d = {pts: [], lines: [], hits: []};
let lastSeq = -1;

// Simple 3D orbit camera in OpenCV camera coordinates (X right, Y down, Z forward)
let cam = {yaw: 0.0, pitch: 0.35, dist: 4.5, tx: 0.0, ty: 0.0, tz: 2.2};
function resetCam() { cam = {yaw: 0.0, pitch: 0.35, dist: 4.5, tx: 0.0, ty: 0.0, tz: 2.2}; draw3d(); }

let drag = null;
canvas.addEventListener('mousedown', e => { drag = {x: e.clientX, y: e.clientY, shift: e.shiftKey}; });
window.addEventListener('mouseup', () => { drag = null; });
window.addEventListener('mousemove', e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.shift) {
    const s = cam.dist * 0.002;
    cam.tx -= dx * s * Math.cos(cam.yaw);
    cam.tz += dx * s * Math.sin(cam.yaw);
    cam.ty -= dy * s;
  }
  else {
    cam.yaw -= dx * 0.007;    // drag right -> front of scene rotates right
    cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch + dy * 0.007));  // drag down -> tilts down
  }
  draw3d();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.dist = Math.max(0.4, Math.min(25.0, cam.dist * (1 + e.deltaY * 0.0012)));
  draw3d();
}, {passive: false});
canvas.addEventListener('dblclick', resetCam);

function project(x, y, z, w, h) {
  let px = x - cam.tx, py = y - cam.ty, pz = z - cam.tz;
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  let rx = px * cy + pz * sy;
  let rz = -px * sy + pz * cy;
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  let ry = py * cp - rz * sp;
  rz = py * sp + rz * cp + cam.dist;
  if (rz <= 0.05) return null;
  const f = Math.min(w, h) * 0.9;
  return [w * 0.5 + (rx / rz) * f, h * 0.5 + (ry / rz) * f, rz];
}

function draw3d() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ctx.fillStyle = '#0e1014';
  ctx.fillRect(0, 0, w, h);

  // Origin axes (0.4 m): X red, Y green, Z blue
  const o = project(0, 0, 0, w, h);
  if (o) {
    const axes = [[[0.4,0,0],'#ef4444'], [[0,0.4,0],'#22c55e'], [[0,0,0.4],'#3b82f6']];
    ctx.lineWidth = 2 * dpr;
    for (const [end, col] of axes) {
      const p = project(end[0], end[1], end[2], w, h);
      if (!p) continue;
      ctx.strokeStyle = col;
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
    }
  }

  // Point cloud
  const sz = Math.max(1.5, 2.0 * dpr);
  for (const pt of scene3d.pts) {
    const p = project(pt[0], pt[1], pt[2], w, h);
    if (!p) continue;
    ctx.fillStyle = `rgb(${pt[3]},${pt[4]},${pt[5]})`;
    ctx.fillRect(p[0], p[1], sz, sz);
  }

  // Polytope wireframes
  for (const poly of scene3d.lines) {
    const proj = poly.v.map(v => project(v[0], v[1], v[2], w, h));
    ctx.strokeStyle = `rgb(${poly.c[0]},${poly.c[1]},${poly.c[2]})`;
    ctx.lineWidth = (poly.hit ? 2.4 : 1.3) * dpr;
    ctx.beginPath();
    for (const [a, b] of poly.e) {
      const pa = proj[a], pb = proj[b];
      if (!pa || !pb) continue;
      ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]);
    }
    ctx.stroke();
  }

  // White lines from camera origin to too-close closest points
  if (o && scene3d.hits.length) {
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    for (const hp of scene3d.hits) {
      const p = project(hp[0], hp[1], hp[2], w, h);
      if (!p) continue;
      ctx.moveTo(o[0], o[1]); ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();
  }
}

async function sendParam(key, val) {
  try {
    await fetch('/api/params', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({[key]: val}),
    });
  } catch (e) { console.error(e); }
}

async function sendAction(name) {
  try {
    const r = await fetch('/api/action', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: name}),
    });
    const d = await r.json();
    updateButtons(d);
  } catch (e) { console.error(e); }
}

function updateButtons(d) {
  const bp = document.getElementById('btn-pause');
  bp.textContent = d.paused ? 'Resume' : 'Pause';
  bp.classList.toggle('active', !!d.paused);
  const br = document.getElementById('btn-record');
  br.textContent = d.recording ? 'Stop Rec' : 'Record';
  br.classList.toggle('active', !!d.recording);
}

async function init() {
  const res = await fetch('/api/meta');
  const meta = await res.json();
  if (meta.mode === 'recording') document.getElementById('row-step').style.display = 'flex';
  const fillSel = (id, items, cur) => {
    const el = document.getElementById(id);
    el.innerHTML = '';
    for (const it of items) {
      const o = document.createElement('option');
      o.value = it; o.textContent = it;
      if (it === cur) o.selected = true;
      el.appendChild(o);
    }
  };
  fillSel('p-algo', meta.algos, meta.params.algo);
  fillSel('p-depth_algo', meta.depth_algos, meta.params.depth_algo);
  updateButtons(meta);

  for (const [k, v] of Object.entries(meta.params)) {
    const el = document.getElementById('p-' + k);
    if (!el) continue;
    if (el.type === 'checkbox') {
      el.checked = !!v;
      el.addEventListener('change', () => sendParam(k, el.checked));
    } else if (el.tagName === 'SELECT') {
      el.value = v;
      el.addEventListener('change', () => sendParam(k, el.value));
    } else if (el.type === 'text') {
      el.value = v;
      el.addEventListener('change', () => sendParam(k, el.value));
    } else {
      el.value = v;
      const lbl = document.getElementById('v-' + k);
      if (lbl) lbl.textContent = v;
      el.addEventListener('input', () => {
        if (lbl) lbl.textContent = el.value;
        sendParam(k, parseFloat(el.value));
      });
    }
  }
  poll();
}

async function poll() {
  try {
    const r = await fetch('/api/state');
    if (r.ok) {
      const d = await r.json();
      document.getElementById('status').textContent = d.status;
      const al = document.getElementById('alert');
      al.textContent = d.alert || 'Clearance: --';
      al.classList.toggle('danger', !!d.too_close);
      updateButtons(d);
      if (d.seq !== lastSeq) {
        lastSeq = d.seq;
        scene3d = d.scene3d || {pts: [], lines: [], hits: []};
        document.getElementById('pts-info').textContent = `${scene3d.pts.length} pts`;
        draw3d();
        document.getElementById('img-top').src = '/img/top?s=' + d.seq;
        document.getElementById('img-cam').src = '/img/cam?s=' + d.seq;
        document.getElementById('img-depth').src = '/img/depth?s=' + d.seq;
        document.getElementById('img-raw').src = '/img/raw?s=' + d.seq;
      }
    }
  } catch (e) {
    document.getElementById('status').textContent = 'Reconnecting to groundstation...';
  } finally {
    setTimeout(poll, 70);
  }
}

window.addEventListener('resize', draw3d);
init();
</script>
</body>
</html>
"""


def run_ui(http_port: int = 8080, open_browser: bool = True, **kwargs) -> None:
    engine = CockpitEngine(**kwargs)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return  # keep terminal clean

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send_bytes(_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/meta":
                self._send_bytes(
                    json.dumps(engine.get_config_meta()).encode("utf-8"), "application/json"
                )
            elif path == "/api/state":
                with engine._lock:
                    payload = json.dumps(engine.state_payload).encode("utf-8")
                self._send_bytes(payload, "application/json")
            elif path.startswith("/img/"):
                key = path[5:]
                with engine._lock:
                    jpg = engine.jpegs.get(key)
                if jpg is None:
                    self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                else:
                    self._send_bytes(jpg, "image/jpeg")
            else:
                self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_bytes(b'{"error":"bad json"}', "application/json", HTTPStatus.BAD_REQUEST)
                return
            if self.path == "/api/params":
                out = engine.update_params(body)
                self._send_bytes(json.dumps(out).encode("utf-8"), "application/json")
            elif self.path == "/api/action":
                out = engine.action(str(body.get("action", "")))
                self._send_bytes(json.dumps(out).encode("utf-8"), "application/json")
            else:
                self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer(("127.0.0.1", http_port), Handler)
    url = f"http://127.0.0.1:{http_port}"
    print(f"[ui] unified 3D cockpit running at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()
