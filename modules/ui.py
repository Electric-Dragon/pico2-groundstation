"""Unified single-window browser cockpit for pico2-groundstation + polytope3d.

Serves a zero-dependency, 100%-offline local web app (http://127.0.0.1:8080) showing:
  - Interactive 3D point cloud + polytopes + too-close lines (drag orbit, scroll zoom, shift-drag pan)
  - Top-down bird's-eye obstacle map
  - Raw Left | Right stereo camera footage
  - Rectified Left + 2D polytope outlines & distances
  - Colour-coded depth / disparity map
  - Toggleable live Pico UDP link / packet log (pairs/s, drops, incomplete/partial/unpaired/skewed)
Right sidebar dynamically exposes EVERY per-matcher depth parameter from modules/depth/tune.py
(sgbm, census-sgm, elas, hitnet, crestereo + WLS) alongside EVERY polytope3d preprocessing,
floor, clustering, polytope, margin, tracker, and safety parameter live without relaunching.
"""

import json
import threading
import time
import traceback
import webbrowser
from collections import deque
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
from .depth import tune
from .depth.cli import colorize as colorize_disp
from .receiver import Receiver, link_report
from .rectify import DEFAULT_CALIB, Rectification, Rectifier


@dataclass
class LiveParams:
    depth_algo: str = config.DEPTH_ALGO
    wls: bool = config.WLS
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


def _depth_controls_meta() -> dict[str, list[dict]]:
    """Serialize tune.controls(algo) for every depth matcher so the browser builds exact controls."""
    out: dict[str, list[dict]] = {}
    for algo in DEPTH_ALGOS:
        items = []
        for p in tune.controls(algo):
            is_bool = len(p.values) == 2 and all(isinstance(v, bool) for v in p.values)
            is_str = any(isinstance(v, str) for v in p.values)
            kind = "bool" if is_bool else "select" if is_str else "slider"
            items.append(
                {
                    "key": p.key,
                    "env": p.env,
                    "label": tune.LABELS.get(p.key, p.key),
                    "help": tune.HELP.get(p.key, ""),
                    "kind": kind,
                    "values": list(p.values),
                }
            )
        out[algo] = items
    return out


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

        self.depth_settings: dict[str, dict] = tune.default_settings()
        if params.depth_algo in self.depth_settings:
            self.depth_settings[params.depth_algo]["wls"] = params.wls
        self._matcher_cache: dict = {}

        self._lock = threading.Lock()
        self._dirty = threading.Event()
        self._dirty.set()
        self._depth_dirty = threading.Event()
        self._depth_dirty.set()
        self._stop = threading.Event()
        self._paused = False
        self._recording = record_dir is not None
        self._record_dir = record_dir
        self._frame_idx = 0
        self._n_frames = 1
        self._seq = 0
        self._tracker_key = None
        self._tracker = None

        # Continuous Pico UDP packet log (1 line/s in live mode)
        self._link_logs: deque[str] = deque(maxlen=200)
        self._link_streaming = False
        if mode == "live":
            self._link_logs.append(
                f"[{time.strftime('%H:%M:%S')}] Listening for Pico UDP chunks on {config.HOST}:{port}..."
            )
        else:
            self._link_logs.append(
                f"[{time.strftime('%H:%M:%S')}] Running in '{mode}' mode (UDP Pico receiver inactive)."
            )

        self._last_frame: DepthFrame | None = None
        self._last_left: np.ndarray | None = None
        self._last_right: np.ndarray | None = None
        self._last_missing = None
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

    def _set_error(self, exc: Exception, where: str = ""):
        traceback.print_exc()
        prefix = f"{where}: " if where else ""
        with self._lock:
            self._seq += 1
            self.state_payload["seq"] = self._seq
            self.state_payload["status"] = f"Error ({prefix}{exc}) — waiting to recover..."
            self._link_logs.append(f"[{time.strftime('%H:%M:%S')}] ERROR ({prefix}{exc})")

    def get_logs(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "streaming": self._link_streaming,
                "lines": list(self._link_logs),
            }

    def get_config_meta(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "params": asdict(self.params),
                "algos": list(ALL_ALGORITHMS),
                "depth_algos": list(DEPTH_ALGOS),
                "depth_controls": _depth_controls_meta(),
                "depth_settings": {k: dict(v) for k, v in self.depth_settings.items()},
                "paused": self._paused,
                "recording": self._recording,
                "n_frames": self._n_frames,
            }

    def update_params(self, updates: dict) -> dict:
        depth_changed = False
        with self._lock:
            ds = updates.get("depth_setting")
            if isinstance(ds, dict):
                algo = str(ds.get("algo", self.params.depth_algo))
                key = str(ds.get("key", ""))
                if algo in self.depth_settings and key in self.depth_settings[algo]:
                    cur = self.depth_settings[algo][key]
                    val = ds.get("value")
                    try:
                        if isinstance(cur, bool):
                            val = bool(val)
                        elif isinstance(cur, int):
                            val = int(round(float(val)))
                        elif isinstance(cur, float):
                            val = float(val)
                        else:
                            val = str(val)
                        self.depth_settings[algo][key] = val
                        if key == "wls" and algo == self.params.depth_algo:
                            self.params.wls = bool(val)
                        depth_changed = True
                    except (TypeError, ValueError):
                        pass

            for k, v in updates.items():
                if k == "depth_setting" or not hasattr(self.params, k):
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
                    if k == "depth_algo":
                        depth_changed = True
                except (TypeError, ValueError):
                    continue

            self.params.stride = max(1, int(self.params.stride))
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

            out = {
                "params": asdict(self.params),
                "depth_settings": {k: dict(v) for k, v in self.depth_settings.items()},
            }
        if depth_changed:
            self._depth_dirty.set()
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
            elif name == "clear_logs":
                self._link_logs.clear()
            elif name == "reset_depth":
                self.depth_settings[self.params.depth_algo] = tune.default_settings()[
                    self.params.depth_algo
                ]
                self._depth_dirty.set()
                self._dirty.set()
            elif name == "print":
                p = replace(self.params)
                ds = dict(self.depth_settings[p.depth_algo])
                print("\n--- Tuned PipelineConfig ---")
                print(p.to_pipeline_config())
                print("\n--- Paste into .env ---")
                for line in tune.env_lines(p.depth_algo, ds):
                    print(line)
                print(f"GCS_OBSTACLE_ALGO={p.algo}")
                print(f"GCS_OBSTACLE_MAX_RANGE={p.max_range:.2f}")
                print(f"GCS_OBSTACLE_FLOOR={'true' if p.remove_floor else 'false'}")
                print(f"GCS_OBSTACLE_EDGE_PX={p.edge_px:.1f}")
                print(f"GCS_OBSTACLE_STRIDE={p.stride}")
                print(f"GCS_OBSTACLE_MARGIN={p.margin:.3f}")
                print(f"GCS_OBSTACLE_DISP_ERR={p.disp_err:.2f}")
                print(f"GCS_OBSTACLE_MAX_MARGIN={p.max_margin:.2f}")
                print(f"GCS_OBSTACLE_TOO_CLOSE={p.too_close:.2f}")
                print(f"GCS_OBSTACLE_BODY_RADIUS={p.body_radius:.2f}")
                print(f"GCS_OBSTACLE_CONFIRM={p.tracker_confirm}")
                print(f"GCS_OBSTACLE_HOLD={p.tracker_hold}\n")
            self.state_payload["paused"] = self._paused
            self.state_payload["recording"] = self._recording
            return {
                "paused": self._paused,
                "recording": self._recording,
                "depth_settings": {k: dict(v) for k, v in self.depth_settings.items()},
            }

    def _get_matcher(self, algo: str, ds: dict):
        return tune.build_matcher(algo, ds, self._matcher_cache)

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
                self._set_error(exc, "tracker")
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
        status = (
            f"{self.mode}{idx_txt} | {p.depth_algo} -> {p.algo} | "
            f"{len(result.obstacles)} obs | {ms:.0f} ms"
        )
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
        bg = depth_to_points(frame, max(0.05, min(p.min_range, p.max_range - 0.1)), p.max_range)
        if len(bg):
            step = max(1, len(bg) // 2500)
            for x, y, z in bg[::step]:
                pts_out.append(
                    [round(float(x), 3), round(float(y), 3), round(float(z), 3), 165, 170, 180]
                )

        for o in result.obstacles:
            step = max(1, len(o.points) // 600)
            sub = o.points[::step]
            cols = obstacles.distance_colors(sub[:, 2], p.max_range)
            for (x, y, z), (b, g, r) in zip(sub, cols):
                pts_out.append(
                    [
                        round(float(x), 3),
                        round(float(y), 3),
                        round(float(z), 3),
                        int(r),
                        int(g),
                        int(b),
                    ]
                )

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
                vlist = [
                    [round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)]
                    for v in verts
                ]
                elist = [[int(e[0]), int(e[1])] for e in edges]
                lines_out.append({"v": vlist, "e": elist, "c": rgb, "hit": is_hit})

        hits_out = (
            [[round(float(c), 3) for c in h.closest_point] for h in report.hits] if report else []
        )
        return {"pts": pts_out, "lines": lines_out, "hits": hits_out}

    def _loop(self):
        while not self._stop.is_set():
            try:
                self._loop_impl()
                return
            except Exception as exc:
                self._set_error(exc, "worker")
                self._stop.wait(timeout=0.5)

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
                        self._set_error(exc, "scene")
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
                        self._set_error(exc, "recording")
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
            while not self._stop.is_set():
                if self._dirty.wait(timeout=0.1):
                    self._dirty.clear()
                    with self._lock:
                        p = replace(self.params)
                        ds = dict(self.depth_settings[p.depth_algo])
                    try:
                        matcher = self._get_matcher(p.depth_algo, ds)
                        disp = matcher.compute(left, right)
                        frame = obstacles.to_depth_frame(
                            disp, rect, edge_px=p.edge_px, stride=p.stride
                        )
                        self._process(frame, p, left, right, disp, rect, matcher.num_disparities)
                    except Exception as exc:
                        self._set_error(exc, "images")
        else:  # live UDP stream
            rectifier = Rectifier.from_file(self.calib_path, config.ALPHA)
            with Receiver(self.port, config.HOST, config.SOURCE) as rx:
                prev_stats = replace(rx.asm.stats)
                last_log = time.monotonic()
                pair_count = 0
                while not self._stop.is_set():
                    now = time.monotonic()
                    if now - last_log >= 1.0:
                        dt = now - last_log
                        cur_stats = replace(rx.asm.stats)
                        rate = pair_count / dt
                        tag = "STREAMING" if pair_count > 0 else "NO FRAMES"
                        lrep = link_report(cur_stats, prev_stats, dt)
                        line = (
                            f"[{time.strftime('%H:%M:%S')}] {tag:9s} {rate:4.1f} pairs/s | "
                            f"consumer-drop={rx.dropped} | {cur_stats} | {lrep}"
                        )
                        with self._lock:
                            self._link_streaming = pair_count > 0
                            self._link_logs.append(line)
                        prev_stats = cur_stats
                        pair_count = 0
                        last_log = now

                    try:
                        with self._lock:
                            paused = self._paused
                            rec_on, rec_dir = self._recording, self._record_dir
                            p = replace(self.params)
                            ds = dict(self.depth_settings[p.depth_algo])
                        matcher = self._get_matcher(p.depth_algo, ds)
                        if paused:
                            if (
                                self._dirty.is_set()
                                and self._last_left is not None
                                and self._last_right is not None
                                and self._last_rect is not None
                            ):
                                self._dirty.clear()
                                if self._depth_dirty.is_set() or self._last_disp is None:
                                    self._depth_dirty.clear()
                                    self._last_disp = matcher.compute(
                                        self._last_left, self._last_right, self._last_missing
                                    )
                                frame = obstacles.to_depth_frame(
                                    self._last_disp,
                                    self._last_rect,
                                    edge_px=p.edge_px,
                                    stride=p.stride,
                                )
                                self._process(
                                    frame,
                                    p,
                                    self._last_left,
                                    self._last_right,
                                    self._last_disp,
                                    self._last_rect,
                                    matcher.num_disparities,
                                )
                            else:
                                time.sleep(0.05)
                            continue
                        pair = rx.get(timeout=0.05)
                        if pair is None:
                            continue
                        pair_count += 1
                        r = rectifier.at(pair.left.image.shape[::-1])
                        left, right = r.rectify(pair.left.image, pair.right.image)
                        missing = r.rectify_missing(pair.left.missing, pair.right.missing)
                        disp = matcher.compute(left, right, missing)
                        self._depth_dirty.clear()
                        self._last_left, self._last_right, self._last_missing = left, right, missing
                        self._last_disp, self._last_rect = disp, r
                        if rec_on and rec_dir is not None:
                            rec_frame = obstacles.to_depth_frame(
                                disp, r, pair.frame_id, pair.left.t_capture_us, edge_px=0.0, stride=1
                            )
                            save_frame(rec_dir / f"{pair.frame_id:06d}.npz", rec_frame)
                        frame = obstacles.to_depth_frame(
                            disp,
                            r,
                            pair.frame_id,
                            pair.left.t_capture_us,
                            edge_px=p.edge_px,
                            stride=p.stride,
                        )
                        self._dirty.clear()
                        self._process(
                            frame, p, left, right, disp, r, matcher.num_disparities, use_tracker=True
                        )
                    except Exception as exc:
                        self._set_error(exc, "frame")
                        time.sleep(0.1)


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>pico2-groundstation — Unified 3D Cockpit</title>
<style>
  :root {
    --bg: #0c0e13;
    --panel: #141720;
    --card: #171b24;
    --card-hdr: #1c212c;
    --border: #272e3d;
    --text: #e6eaf2;
    --muted: #8b95a8;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; }
  body { background: var(--bg); color: var(--text); height: 100vh; width: 100vw; display: flex; overflow: hidden; }

  #main-wrap { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  #main {
    flex: 1;
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    grid-template-rows: 1.2fr 0.9fr 0.72fr;
    gap: 8px;
    padding: 8px;
    min-width: 0;
    min-height: 0;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    min-height: 0;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
  }
  .card-hdr {
    flex: 0 0 auto;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: var(--muted);
    padding: 6px 10px;
    background: var(--card-hdr);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .card-body {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    background: #0a0c10;
    position: relative;
    min-height: 0;
  }
  .card-body img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
  #c3d { width: 100%; height: 100%; display: block; cursor: grab; }
  #c3d:active { cursor: grabbing; }
  #raw-card { grid-column: 1 / span 2; }

  /* Collapsible live Pico UDP packet log drawer */
  #log-drawer {
    display: none;
    flex: 0 0 185px;
    height: 185px;
    margin: 0 8px 8px 8px;
    background: #0b0e14;
    border: 1px solid var(--border);
    border-radius: 8px;
    flex-direction: column;
    overflow: hidden;
  }
  #log-drawer.open { display: flex; }
  #log-hdr {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 10px;
    background: var(--card-hdr);
    border-bottom: 1px solid var(--border);
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
  }
  #log-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    margin-left: 8px;
    background: rgba(239, 68, 68, 0.18);
    color: #ff6b6b;
  }
  #log-badge.ok { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
  #log-body {
    flex: 1;
    overflow-y: auto;
    padding: 8px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    line-height: 1.45;
    color: #cbd5e1;
    white-space: pre;
  }
  #log-body::-webkit-scrollbar { width: 6px; }
  #log-body::-webkit-scrollbar-thumb { background: #2d3546; border-radius: 3px; }
  .log-hdr-btns { display: flex; gap: 6px; }
  .log-hdr-btns button { height: 22px; padding: 0 8px; font-size: 10.5px; width: auto; }

  #sidebar {
    flex: 0 0 350px;
    width: 350px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
    font-size: 12px;
  }
  #sb-top {
    flex: 0 0 auto;
    padding: 12px;
    border-bottom: 1px solid var(--border);
    background: #11141c;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  #sb-scroll {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 10px 12px 18px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  #sb-scroll > * { flex: 0 0 auto; }
  #sb-scroll::-webkit-scrollbar { width: 6px; }
  #sb-scroll::-webkit-scrollbar-thumb { background: #2d3546; border-radius: 3px; }

  #status {
    font-weight: 600;
    color: #cbd5e1;
    font-size: 11.5px;
    line-height: 1.35;
    padding: 6px 8px;
    background: #181c26;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
    word-break: break-word;
  }
  #alert {
    padding: 7px 10px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 12px;
    text-align: center;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.35);
    color: #4ade80;
    font-variant-numeric: tabular-nums;
  }
  #alert.danger {
    background: rgba(239, 68, 68, 0.18);
    border-color: rgba(239, 68, 68, 0.55);
    color: #ff6b6b;
  }

  .btn-row { display: flex; gap: 6px; flex: 0 0 auto; }
  button {
    flex: 0 0 auto;
    height: 32px;
    width: 100%;
    background: #232a38;
    color: var(--text);
    border: 1px solid #343e52;
    border-radius: 6px;
    padding: 0 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  .btn-row button { flex: 1 1 0; width: auto; }
  button:hover { background: #2d3648; border-color: #4a5772; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:hover { background: var(--accent-hover); }
  button.active { background: #b91c1c; border-color: #ef4444; color: #fff; }
  button.subtle { height: 28px; font-size: 11px; color: var(--muted); background: #1a1f2b; }

  details {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    background: #171b24;
  }
  summary {
    font-weight: 700;
    font-size: 11.5px;
    letter-spacing: 0.3px;
    color: #93c5fd;
    cursor: pointer;
    user-select: none;
    list-style: none;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  summary::after { content: "▾"; font-size: 11px; color: var(--muted); transition: transform 0.15s; }
  details:not([open]) summary::after { transform: rotate(-90deg); }
  details[open] summary { margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #232937; }

  .ctrl { display: flex; flex-direction: column; gap: 3px; margin: 7px 0; }
  .ctrl label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #cbd5e1;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
  }
  .ctrl label span:last-child { color: #93c5fd; font-weight: 600; }
  .ctrl input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .ctrl select, .ctrl input[type=text] {
    background: #11141c;
    color: var(--text);
    border: 1px solid #343e52;
    border-radius: 5px;
    padding: 5px 7px;
    font-size: 12px;
    height: 30px;
  }
  .chk {
    display: flex;
    align-items: center;
    gap: 7px;
    margin: 6px 0;
    cursor: pointer;
    font-size: 11.5px;
    color: #d6dce8;
  }
  .chk input { accent-color: var(--accent); cursor: pointer; }
  .hint { color: #7a8599; font-size: 10px; line-height: 1.25; }
  .disabled { opacity: 0.38; pointer-events: none; }
</style>
</head>
<body>
<div id="main-wrap">
  <div id="main">
    <div class="card">
      <div class="card-hdr"><span>Interactive 3D &middot; Drag Orbit &middot; Scroll Zoom &middot; Shift-Drag Pan &middot; DblClick Reset</span><span id="pts-info">0 pts</span></div>
      <div class="card-body"><canvas id="c3d"></canvas></div>
    </div>
    <div class="card">
      <div class="card-hdr"><span>Top-Down Bird's-Eye</span></div>
      <div class="card-body"><img id="img-top" alt="top-down"></div>
    </div>
    <div class="card">
      <div class="card-hdr"><span>Camera + 2D Polytopes</span></div>
      <div class="card-body"><img id="img-cam" alt="cam"></div>
    </div>
    <div class="card">
      <div class="card-hdr"><span>Colour Depth / Disparity</span></div>
      <div class="card-body"><img id="img-depth" alt="depth"></div>
    </div>
    <div class="card" id="raw-card">
      <div class="card-hdr"><span>Raw Stereo Pair (Left | Right)</span></div>
      <div class="card-body"><img id="img-raw" alt="raw"></div>
    </div>
  </div>

  <div id="log-drawer">
    <div id="log-hdr">
      <div>PICO UDP PACKET LOG <span id="log-badge">NO FRAMES</span></div>
      <div class="log-hdr-btns">
        <button onclick="doAction('clear_logs')">Clear</button>
        <button onclick="toggleLogs()">Hide</button>
      </div>
    </div>
    <div id="log-body"></div>
  </div>
</div>

<div id="sidebar">
  <div id="sb-top">
    <div id="status">Connecting...</div>
    <div id="alert">Waiting...</div>
    <div class="btn-row">
      <button id="btn-pause" onclick="doAction('pause')">Pause</button>
      <button id="btn-rec" onclick="doAction('record')">Record</button>
    </div>
    <div class="btn-row" id="step-row" style="display:none;">
      <button onclick="doAction('prev')">&lt;&lt; Prev</button>
      <button onclick="doAction('next')">Next &gt;&gt;</button>
    </div>
    <div class="btn-row">
      <button class="primary" onclick="doAction('print')">Print .env</button>
      <button id="btn-logs" onclick="toggleLogs()">Pico Link Log</button>
    </div>
  </div>

  <div id="sb-scroll">
    <details open>
      <summary>Depth Matcher (Per-Algo)</summary>
      <div class="ctrl">
        <label><span>Depth matcher</span></label>
        <select id="sel-depth-algo"></select>
      </div>
      <div id="depth-dynamic-controls"></div>
      <button class="subtle" style="margin-top:6px;" onclick="resetDepth()">Reset Matcher to .env Defaults</button>
    </details>

    <details open>
      <summary>Polytope &amp; Clustering</summary>
      <div class="ctrl">
        <label><span>Polytope algorithm</span></label>
        <select id="sel-algo"></select>
      </div>
      <div class="ctrl">
        <label><span>Cluster method</span></label>
        <select id="sel-cluster">
          <option value="euclidean">euclidean</option>
          <option value="dbscan">dbscan</option>
        </select>
      </div>
      <div id="poly-sliders"></div>
    </details>

    <details open>
      <summary>Floor &amp; Outliers</summary>
      <div id="floor-sliders"></div>
    </details>

    <details open>
      <summary>Stereo Margin, Tracker &amp; Safety</summary>
      <div id="safety-sliders"></div>
    </details>
  </div>
</div>

<script>
let meta = null;
let lastSeq = -1;
let logsOpen = false;
let scene3d = { pts: [], lines: [], hits: [] };

// OpenCV camera frame (X right, Y down, Z forward)
let cam = { yaw: 0.0, pitch: 0.35, dist: 4.5, tx: 0.0, ty: 0.0, tz: 2.2 };
function resetCam() { cam = { yaw: 0.0, pitch: 0.35, dist: 4.5, tx: 0.0, ty: 0.0, tz: 2.2 }; draw3d(); }

function toggleLogs() {
  logsOpen = !logsOpen;
  document.getElementById("log-drawer").classList.toggle("open", logsOpen);
  document.getElementById("btn-logs").classList.toggle("active", logsOpen);
  if (logsOpen) refreshLogs();
  setTimeout(draw3d, 30);
}

async function refreshLogs() {
  try {
    const d = await (await fetch("/api/logs")).json();
    const badge = document.getElementById("log-badge");
    badge.textContent = d.mode !== "live" ? d.mode.toUpperCase() : (d.streaming ? "STREAMING" : "NO FRAMES");
    badge.classList.toggle("ok", !!d.streaming);
    const body = document.getElementById("log-body");
    const atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 30;
    body.textContent = (d.lines || []).join("\n");
    if (atBottom) body.scrollTop = body.scrollHeight;
  } catch (_) {}
}

async function postJSON(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return r.json();
}

async function setParam(key, val) {
  const res = await postJSON("/api/params", { [key]: val });
  if (meta && res.params) meta.params = res.params;
  if (meta && res.depth_settings) meta.depth_settings = res.depth_settings;
}

async function setDepthSetting(algo, key, val) {
  const res = await postJSON("/api/params", { depth_setting: { algo, key, value: val } });
  if (meta && res.depth_settings) meta.depth_settings = res.depth_settings;
  if (key === "wls") renderDepthControls();
}

async function doAction(name) {
  const res = await postJSON("/api/action", { name });
  if (res.paused !== undefined) {
    const b = document.getElementById("btn-pause");
    b.textContent = res.paused ? "Resume" : "Pause";
    b.classList.toggle("active", res.paused);
  }
  if (res.recording !== undefined) {
    const b = document.getElementById("btn-rec");
    b.textContent = res.recording ? "Stop Rec" : "Record";
    b.classList.toggle("active", res.recording);
  }
  if (res.depth_settings && meta) {
    meta.depth_settings = res.depth_settings;
    renderDepthControls();
  }
  if (name === "clear_logs") refreshLogs();
}

async function resetDepth() { await doAction("reset_depth"); }

function formatDepthVal(algo, p, v) {
  if (typeof v === "boolean") return v ? "on" : "off";
  if (algo === "sgbm" && (p.key === "P1" || p.key === "P2") && v === 0) {
    const bs = meta.depth_settings[algo].block_size || 5;
    return `auto (${(p.key === "P1" ? 8 : 32) * bs * bs})`;
  }
  if ((p.key === "lr_max_diff" && v < 0) || ((p.key === "uniqueness" || p.key === "speckle_size") && v === 0)) {
    return "off";
  }
  return String(v);
}

function renderDepthControls() {
  const box = document.getElementById("depth-dynamic-controls");
  box.innerHTML = "";
  const algo = meta.params.depth_algo;
  const ctrls = meta.depth_controls[algo] || [];
  const cur = meta.depth_settings[algo] || {};
  const wlsOn = !!cur.wls;

  for (const p of ctrls) {
    const disabled = p.key.startsWith("wls_") && !wlsOn;
    const val = cur[p.key];
    if (p.kind === "bool") {
      const wrap = document.createElement("label");
      wrap.className = "chk" + (disabled ? " disabled" : "");
      wrap.title = p.help || "";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = !!val;
      cb.onchange = () => setDepthSetting(algo, p.key, cb.checked);
      wrap.append(cb, document.createTextNode(p.label));
      box.append(wrap);
    } else if (p.kind === "select") {
      const div = document.createElement("div");
      div.className = "ctrl" + (disabled ? " disabled" : "");
      div.title = p.help || "";
      const lbl = document.createElement("label");
      lbl.innerHTML = `<span>${p.label}</span><span>${val}</span>`;
      const sel = document.createElement("select");
      for (const opt of p.values) {
        const o = document.createElement("option");
        o.value = opt; o.textContent = opt;
        if (opt === val) o.selected = true;
        sel.append(o);
      }
      sel.onchange = () => {
        lbl.lastChild.textContent = sel.value;
        setDepthSetting(algo, p.key, sel.value);
      };
      div.append(lbl, sel);
      box.append(div);
    } else {
      const idx = Math.max(0, p.values.indexOf(val));
      const div = document.createElement("div");
      div.className = "ctrl" + (disabled ? " disabled" : "");
      div.title = p.help || "";
      const lbl = document.createElement("label");
      const nameSpan = document.createElement("span");
      nameSpan.textContent = p.label;
      const valSpan = document.createElement("span");
      valSpan.textContent = formatDepthVal(algo, p, p.values[idx]);
      lbl.append(nameSpan, valSpan);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.min = 0; inp.max = Math.max(0, p.values.length - 1); inp.step = 1; inp.value = idx;
      inp.oninput = () => {
        const chosen = p.values[Number(inp.value)];
        valSpan.textContent = formatDepthVal(algo, p, chosen);
        setDepthSetting(algo, p.key, chosen);
      };
      div.append(lbl, inp);
      if (p.help) {
        const h = document.createElement("div");
        h.className = "hint";
        h.textContent = p.help;
        div.append(h);
      }
      box.append(div);
    }
  }
}

function addSlider(parent, label, key, min, max, step, val) {
  const div = document.createElement("div");
  div.className = "ctrl";
  const lbl = document.createElement("label");
  const sp = document.createElement("span");
  sp.textContent = Number(val).toFixed(step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);
  lbl.innerHTML = `<span>${label}</span>`;
  lbl.append(sp);
  const inp = document.createElement("input");
  inp.type = "range";
  inp.min = min; inp.max = max; inp.step = step; inp.value = val;
  inp.oninput = () => {
    sp.textContent = Number(inp.value).toFixed(step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);
    setParam(key, Number(inp.value));
  };
  div.append(lbl, inp);
  parent.append(div);
}

function addCheck(parent, label, key, val) {
  const lbl = document.createElement("label");
  lbl.className = "chk";
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = !!val;
  cb.onchange = () => setParam(key, cb.checked);
  lbl.append(cb, document.createTextNode(label));
  parent.append(lbl);
}

function addText(parent, label, key, val) {
  const div = document.createElement("div");
  div.className = "ctrl";
  const lbl = document.createElement("label");
  lbl.innerHTML = `<span>${label}</span>`;
  const inp = document.createElement("input");
  inp.type = "text";
  inp.value = val;
  inp.onchange = () => setParam(key, inp.value);
  div.append(lbl, inp);
  parent.append(div);
}

async function init() {
  meta = await (await fetch("/api/config")).json();
  const p = meta.params;
  if (meta.mode === "recording") document.getElementById("step-row").style.display = "flex";

  const selD = document.getElementById("sel-depth-algo");
  for (const a of meta.depth_algos) {
    const o = document.createElement("option");
    o.value = a; o.textContent = a;
    if (a === p.depth_algo) o.selected = true;
    selD.append(o);
  }
  selD.onchange = async () => {
    meta.params.depth_algo = selD.value;
    renderDepthControls();
    await setParam("depth_algo", selD.value);
  };
  renderDepthControls();

  const selA = document.getElementById("sel-algo");
  for (const a of meta.algos) {
    const o = document.createElement("option");
    o.value = a; o.textContent = a;
    if (a === p.algo) o.selected = true;
    selA.append(o);
  }
  selA.onchange = () => setParam("algo", selA.value);

  const selC = document.getElementById("sel-cluster");
  selC.value = p.cluster_method;
  selC.onchange = () => setParam("cluster_method", selC.value);

  const polyBox = document.getElementById("poly-sliders");
  addSlider(polyBox, "Min range (m)", "min_range", 0.05, 2.0, 0.05, p.min_range);
  addSlider(polyBox, "Max range (m)", "max_range", 0.5, 10.0, 0.1, p.max_range);
  addSlider(polyBox, "Voxel size (m)", "voxel_size", 0.0, 0.10, 0.005, p.voxel_size);
  addSlider(polyBox, "Cluster eps (m)", "eps", 0.01, 0.30, 0.005, p.eps);
  addSlider(polyBox, "Min cluster points", "min_points", 3, 60, 1, p.min_points);

  const floorBox = document.getElementById("floor-sliders");
  addCheck(floorBox, "Remove floor (RANSAC)", "remove_floor", p.remove_floor);
  addSlider(floorBox, "Floor threshold (m)", "floor_threshold", 0.005, 0.10, 0.005, p.floor_threshold);
  addSlider(floorBox, "Floor thresh / Z²", "floor_threshold_per_z2", 0.0, 0.05, 0.002, p.floor_threshold_per_z2);
  addSlider(floorBox, "Max floor tilt (deg)", "floor_max_tilt_deg", 5, 60, 5, p.floor_max_tilt_deg);
  addCheck(floorBox, "Range-normalized outliers", "range_normalized", p.range_normalized);
  addSlider(floorBox, "Outlier k", "outlier_k", 4, 40, 2, p.outlier_k);
  addSlider(floorBox, "Outlier std ratio", "outlier_std_ratio", 0.5, 4.0, 0.1, p.outlier_std_ratio);

  const safeBox = document.getElementById("safety-sliders");
  addSlider(safeBox, "Flying-px edge (px)", "edge_px", 0.0, 8.0, 0.5, p.edge_px);
  addSlider(safeBox, "Pixel stride", "stride", 1, 4, 1, p.stride);
  addSlider(safeBox, "Base margin (m)", "margin", 0.0, 0.30, 0.01, p.margin);
  addSlider(safeBox, "Disp error (px)", "disp_err", 0.0, 2.0, 0.1, p.disp_err);
  addSlider(safeBox, "Max margin (m)", "max_margin", 0.05, 1.0, 0.05, p.max_margin);
  addSlider(safeBox, "Too-close alarm (m)", "too_close", 0.0, 5.0, 0.1, p.too_close);
  addSlider(safeBox, "Body radius (m)", "body_radius", 0.0, 1.0, 0.05, p.body_radius);
  addText(safeBox, "Tracker confirm (N/M)", "tracker_confirm", p.tracker_confirm);
  addSlider(safeBox, "Tracker hold (frames)", "tracker_hold", 0, 10, 1, p.tracker_hold);

  pollLoop();
  setInterval(() => { if (logsOpen) refreshLogs(); }, 1000);
}

async function pollLoop() {
  while (true) {
    try {
      const s = await (await fetch("/api/state")).json();
      if (s.seq !== lastSeq) {
        lastSeq = s.seq;
        scene3d = s.scene3d || { pts: [], lines: [], hits: [] };
        document.getElementById("status").textContent = s.status;
        const al = document.getElementById("alert");
        al.textContent = s.alert || "OK";
        al.classList.toggle("danger", !!s.too_close);
        document.getElementById("pts-info").textContent = `${scene3d.pts.length} pts`;
        const q = `?s=${s.seq}`;
        document.getElementById("img-top").src = "/img/top" + q;
        document.getElementById("img-cam").src = "/img/cam" + q;
        document.getElementById("img-depth").src = "/img/depth" + q;
        document.getElementById("img-raw").src = "/img/raw" + q;
        draw3d();
      }
    } catch (_) {}
    await new Promise(r => setTimeout(r, 70));
  }
}

const canvas = document.getElementById("c3d");
const ctx = canvas.getContext("2d");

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
  const W = Math.max(1, Math.round(rect.width * dpr));
  const H = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  ctx.fillStyle = "#0a0c10";
  ctx.fillRect(0, 0, W, H);

  const o = project(0, 0, 0, W, H);
  if (o) {
    for (const [ax, col] of [[[0.4, 0, 0], "#ef4444"], [[0, 0.4, 0], "#22c55e"], [[0, 0, 0.4], "#3b82f6"]]) {
      const q = project(ax[0], ax[1], ax[2], W, H);
      if (q) {
        ctx.strokeStyle = col; ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
      }
    }
  }

  const sz = Math.max(1.5, 2.0 * dpr);
  for (const pt of scene3d.pts) {
    const q = project(pt[0], pt[1], pt[2], W, H);
    if (!q) continue;
    ctx.fillStyle = `rgb(${pt[3]},${pt[4]},${pt[5]})`;
    ctx.fillRect(q[0], q[1], sz, sz);
  }

  for (const poly of scene3d.lines) {
    const pv = poly.v.map(v => project(v[0], v[1], v[2], W, H));
    ctx.strokeStyle = `rgb(${poly.c[0]},${poly.c[1]},${poly.c[2]})`;
    ctx.lineWidth = (poly.hit ? 2.4 : 1.3) * dpr;
    ctx.beginPath();
    for (const [i, j] of poly.e) {
      const a = pv[i], b = pv[j];
      if (a && b) { ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }
    }
    ctx.stroke();
  }

  if (o && scene3d.hits.length) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.0 * dpr;
    ctx.beginPath();
    for (const h of scene3d.hits) {
      const q = project(h[0], h[1], h[2], W, H);
      if (q) { ctx.moveTo(o[0], o[1]); ctx.lineTo(q[0], q[1]); }
    }
    ctx.stroke();
  }
}

let drag = null;
canvas.addEventListener("mousedown", e => { drag = { x: e.clientX, y: e.clientY, shift: e.shiftKey }; });
window.addEventListener("mouseup", () => { drag = null; });
window.addEventListener("mousemove", e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.shift) {
    const s = cam.dist * 0.002;
    cam.tx -= dx * s * Math.cos(cam.yaw);
    cam.tz += dx * s * Math.sin(cam.yaw);
    cam.ty -= dy * s;
  } else {
    cam.yaw -= dx * 0.007;
    cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch + dy * 0.007));
  }
  draw3d();
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  cam.dist = Math.max(0.4, Math.min(25.0, cam.dist * (1 + e.deltaY * 0.0012)));
  draw3d();
}, { passive: false });
canvas.addEventListener("dblclick", resetCam);
window.addEventListener("resize", draw3d);

init();
</script>
</body>
</html>
"""


def run_ui(host: str = "127.0.0.1", http_port: int = 8080, open_browser: bool = True, **kwargs) -> None:
    engine = CockpitEngine(**kwargs)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, status, ctype, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", _HTML.encode("utf-8"))
            elif path == "/api/config":
                self._send(
                    HTTPStatus.OK, "application/json", json.dumps(engine.get_config_meta()).encode()
                )
            elif path == "/api/state":
                with engine._lock:
                    payload = json.dumps(engine.state_payload).encode()
                self._send(HTTPStatus.OK, "application/json", payload)
            elif path == "/api/logs":
                self._send(
                    HTTPStatus.OK, "application/json", json.dumps(engine.get_logs()).encode()
                )
            elif path.startswith("/img/"):
                key = path[5:]
                with engine._lock:
                    jpg = engine.jpegs.get(key)
                if jpg is None:
                    self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")
                else:
                    self._send(HTTPStatus.OK, "image/jpeg", jpg)
            else:
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            if self.path == "/api/params":
                out = engine.update_params(body)
                self._send(HTTPStatus.OK, "application/json", json.dumps(out).encode())
            elif self.path == "/api/action":
                out = engine.action(str(body.get("name", "")))
                self._send(HTTPStatus.OK, "application/json", json.dumps(out).encode())
            else:
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")

    server = ThreadingHTTPServer((host, http_port), Handler)
    url = f"http://{host}:{http_port}"
    print(f"[ui] Unified 3D Cockpit running at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()
