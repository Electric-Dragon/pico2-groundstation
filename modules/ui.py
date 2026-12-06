"""Unified single-window Open3D GUI cockpit for pico2-groundstation + polytope3d.

Layout (1 native macOS window, 3 proper Open3D GUI containers):
  - Top-left:     Interactive 3D point cloud + polytopes + too-close lines (orbit/zoom)
  - Bottom-left:  Composite 2D strip (Camera + 2D Polytopes | Colour Depth | Top-Down)
  - Right panel:  Scrollable sidebar (Status, Pause, Record, Prev/Next, Algorithms, Live Sliders)
"""

import threading
import time
import traceback
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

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
    depth_algo: str = config.DEPTH_ALGO
    wls: bool = config.WLS
    algo: str = config.OBSTACLE_ALGO
    max_range: float = config.OBSTACLE_MAX_RANGE
    eps: float = 0.08
    voxel_size: float = 0.03
    outlier_std_ratio: float = 2.0
    edge_px: float = config.OBSTACLE_EDGE_PX
    stride: int = config.OBSTACLE_STRIDE
    margin: float = config.OBSTACLE_MARGIN
    too_close: float = config.OBSTACLE_TOO_CLOSE
    body_radius: float = config.OBSTACLE_BODY_RADIUS
    remove_floor: bool = config.OBSTACLE_FLOOR
    range_normalized: bool = True

    def to_pipeline_config(self) -> PipelineConfig:
        return PipelineConfig(
            max_range=self.max_range,
            voxel_size=self.voxel_size,
            outlier_std_ratio=self.outlier_std_ratio,
            outlier_range_normalized=self.range_normalized,
            remove_floor=self.remove_floor,
            floor_threshold=0.02,
            floor_threshold_per_z2=0.01,
            eps=self.eps,
            algorithms=(self.algo,),
            margin=0.0,
        )


def _colorize_depth(depth: np.ndarray, max_range: float) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if valid.any():
        out[valid] = obstacles.distance_colors(depth[valid], max_range)
    return out


def _fit_height(bgr: np.ndarray, height: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if h == height:
        return bgr
    new_w = max(1, round(w * height / h))
    return cv.resize(bgr, (new_w, height), interpolation=cv.INTER_AREA)


def _compose_2d_strip(
    cam_bgr: np.ndarray, depth_bgr: np.ndarray, top_bgr: np.ndarray, height: int = 300
) -> np.ndarray:
    """Tile Camera+Polytopes | Depth/Disparity | Top-Down into one clean BGR strip."""
    panels = [_fit_height(cam_bgr, height), _fit_height(depth_bgr, height), _fit_height(top_bgr, height)]
    sep = np.full((height, 4, 3), 50, dtype=np.uint8)
    return np.hstack([panels[0], sep, panels[1], sep, panels[2]])


class GroundstationApp:
    """Single-window interactive cockpit driven by a background worker + main-thread tick."""

    SIDEBAR_W = 310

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
        self.mode = mode  # "live" | "scene" | "recording" | "images"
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
        self._placed_3d = False
        self._worker_started = False
        self._matcher_key = (params.depth_algo, params.wls)

        # Single latest-frame handoff slot (worker writes NumPy data; main thread renders)
        self._pending: dict | None = None
        self._pending_error: str | None = None

        self._last_frame: DepthFrame | None = None
        self._last_left: np.ndarray | None = None
        self._last_disp: np.ndarray | None = None
        self._last_rect: Rectification | None = None
        self._offline_frames: list[DepthFrame] = []

        self._build_ui()

    def _build_ui(self):
        app = gui.Application.instance
        self.window = app.create_window("pico2-groundstation — Unified 3D Cockpit", 1520, 900)
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_close(self._on_close)
        self.window.set_on_tick_event(self._on_tick)

        # 1. Top-left: 3D SceneWidget
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.08, 0.08, 0.09, 1.0])

        self._mat_pts = rendering.MaterialRecord()
        self._mat_pts.shader = "defaultUnlit"
        self._mat_pts.point_size = 3.0
        self._mat_lines = rendering.MaterialRecord()
        self._mat_lines.shader = "unlitLine"
        self._mat_lines.line_width = 2.0

        # 2. Bottom-left: 2D strip wrapped inside a proper opaque gui.Vert container
        self.panel_2d = gui.Vert(0, gui.Margins(4, 4, 4, 4))
        self.panel_2d.background_color = gui.Color(0.10, 0.10, 0.11, 1.0)
        blank = o3d.geometry.Image(np.full((300, 1100, 3), 24, dtype=np.uint8))
        self.strip_widget = gui.ImageWidget(blank)
        self.panel_2d.add_child(self.strip_widget)

        # 3. Right sidebar: ScrollableVert with opaque background
        em = self.window.theme.font_size
        self.panel = gui.ScrollableVert(
            0.3 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em)
        )
        self.panel.background_color = gui.Color(0.14, 0.14, 0.15, 1.0)

        self.status_lbl = gui.Label(f"Mode: {self.mode} (waiting for frames...)")
        self.alert_lbl = gui.Label("")
        self.panel.add_child(self.status_lbl)
        self.panel.add_child(self.alert_lbl)

        row1 = gui.Horiz(0.4 * em)
        self.btn_pause = gui.Button("Pause")
        self.btn_pause.set_on_clicked(self._toggle_pause)
        self.btn_record = gui.Button("Stop Rec" if self._recording else "Record")
        self.btn_record.set_on_clicked(self._toggle_record)
        row1.add_child(self.btn_pause)
        row1.add_child(self.btn_record)
        self.panel.add_child(row1)

        if self.mode == "recording":
            row_step = gui.Horiz(0.4 * em)
            b_prev = gui.Button("<< Prev")
            b_prev.set_on_clicked(lambda: self._step_frame(-1))
            b_next = gui.Button("Next >>")
            b_next.set_on_clicked(lambda: self._step_frame(1))
            row_step.add_child(b_prev)
            row_step.add_child(b_next)
            self.panel.add_child(row_step)

        btn_print = gui.Button("Print Tuned Config to Terminal")
        btn_print.set_on_clicked(self._print_config)
        self.panel.add_child(btn_print)

        sec_algo = gui.CollapsableVert("Algorithms", 0.3 * em, gui.Margins(em * 0.4, 0, 0, 0))
        sec_algo.add_child(gui.Label("Polytope algorithm"))
        cb_algo = gui.Combobox()
        for name in ALL_ALGORITHMS:
            cb_algo.add_item(name)
        cb_algo.selected_text = self.params.algo
        cb_algo.set_on_selection_changed(lambda text, _i: self._set_param("algo", text))
        sec_algo.add_child(cb_algo)

        if self.mode in ("live", "images"):
            sec_algo.add_child(gui.Label("Depth matcher"))
            cb_depth = gui.Combobox()
            for name in DEPTH_ALGOS:
                cb_depth.add_item(name)
            cb_depth.selected_text = self.params.depth_algo
            cb_depth.set_on_selection_changed(lambda text, _i: self._set_param("depth_algo", text))
            sec_algo.add_child(cb_depth)
            chk_wls = gui.Checkbox("WLS edge-aware filter")
            chk_wls.checked = self.params.wls
            chk_wls.set_on_checked(lambda v: self._set_param("wls", v))
            sec_algo.add_child(chk_wls)
        self.panel.add_child(sec_algo)

        sec_tune = gui.CollapsableVert("Live Tuning", 0.25 * em, gui.Margins(em * 0.4, 0, 0, 0))
        self._add_slider(sec_tune, "Max range (m)", "max_range", 0.5, 10.0)
        self._add_slider(sec_tune, "Cluster eps (m)", "eps", 0.02, 0.30)
        self._add_slider(sec_tune, "Voxel size (m)", "voxel_size", 0.0, 0.10)
        self._add_slider(sec_tune, "Outlier std ratio", "outlier_std_ratio", 0.5, 4.0)
        self._add_slider(sec_tune, "Flying-px edge (px)", "edge_px", 0.0, 8.0)
        self._add_slider(sec_tune, "Base margin (m)", "margin", 0.0, 0.30)
        self._add_slider(sec_tune, "Too-close alarm (m)", "too_close", 0.0, 5.0)
        self._add_slider(sec_tune, "Body radius (m)", "body_radius", 0.0, 1.0)

        chk_floor = gui.Checkbox("Remove floor (RANSAC)")
        chk_floor.checked = self.params.remove_floor
        chk_floor.set_on_checked(lambda v: self._set_param("remove_floor", v))
        sec_tune.add_child(chk_floor)

        chk_rn = gui.Checkbox("Range-normalized outliers")
        chk_rn.checked = self.params.range_normalized
        chk_rn.set_on_checked(lambda v: self._set_param("range_normalized", v))
        sec_tune.add_child(chk_rn)
        self.panel.add_child(sec_tune)

        # Only 3 top-level children, tiling 100% of content_rect
        self.window.add_child(self.scene_widget)
        self.window.add_child(self.panel_2d)
        self.window.add_child(self.panel)

    def _add_slider(self, parent, label: str, attr: str, lo: float, hi: float):
        val = float(getattr(self.params, attr))
        lbl = gui.Label(f"{label}: {val:.2f}")
        slider = gui.Slider(gui.Slider.DOUBLE)
        slider.set_limits(lo, hi)
        slider.double_value = val

        def on_change(v):
            lbl.text = f"{label}: {v:.2f}"
            self._set_param(attr, float(v))

        slider.set_on_value_changed(on_change)
        parent.add_child(lbl)
        parent.add_child(slider)

    def _set_param(self, attr: str, value):
        with self._lock:
            setattr(self.params, attr, value)
        self._dirty.set()

    def _toggle_pause(self):
        with self._lock:
            self._paused = not self._paused
            paused = self._paused
        self.btn_pause.text = "Resume" if paused else "Pause"

    def _toggle_record(self):
        with self._lock:
            self._recording = not self._recording
            if self._recording and self._record_dir is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._record_dir = config.DATA_DIR / f"rec_{stamp}"
            rec = self._recording
            rec_dir = self._record_dir
        self.btn_record.text = "Stop Rec" if rec else "Record"
        print(f"[ui] recording {'STARTED -> ' + str(rec_dir) if rec else 'STOPPED'}")

    def _step_frame(self, delta: int):
        with self._lock:
            if self._n_frames > 0:
                self._frame_idx = (self._frame_idx + delta) % self._n_frames
        self._dirty.set()

    def _print_config(self):
        with self._lock:
            p = replace(self.params)
        print("\n--- Tuned PipelineConfig ---")
        print(p.to_pipeline_config())
        print(
            f"margin={p.margin:.3f}, edge_px={p.edge_px:.1f}, "
            f"too_close={p.too_close:.2f}, body_radius={p.body_radius:.2f}\n"
        )

    def _on_layout(self, _ctx):
        r = self.window.content_rect
        sw = min(self.SIDEBAR_W, max(240, r.width // 4))
        main_w = max(1, r.width - sw)
        h_2d = min(320, max(200, int(r.height * 0.36)))
        h_3d = max(1, r.height - h_2d)
        self.scene_widget.frame = gui.Rect(r.x, r.y, main_w, h_3d)
        self.panel_2d.frame = gui.Rect(r.x, r.y + h_3d, main_w, h_2d)
        self.panel.frame = gui.Rect(r.x + main_w, r.y, sw, r.height)

    def _on_close(self):
        self._stop.set()
        self._dirty.set()
        return True

    def _on_tick(self) -> bool:
        """Main-thread tick: starts worker once app.run() is active, and applies latest frame."""
        if not self._worker_started:
            self._worker_started = True
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()

        with self._lock:
            err = self._pending_error
            self._pending_error = None
            data = self._pending
            self._pending = None

        if err is not None:
            self.status_lbl.text = err
            return True

        if data is None:
            return False

        self._apply_ui_update(data)
        return True

    def _make_matcher(self, algo: str, wls: bool):
        m = create_matcher(algo, num_disparities=config.NUM_DISPARITIES)
        if wls:
            m = WLS(m, config.WLS_LAMBDA, config.WLS_SIGMA, config.WLS_FILL)
        return m

    def _process_and_publish(
        self,
        frame: DepthFrame,
        params: LiveParams,
        left_gray: np.ndarray | None = None,
        disp: np.ndarray | None = None,
        rect: Rectification | None = None,
        num_disp: int = config.NUM_DISPARITIES,
    ):
        cfg = params.to_pipeline_config()
        result = run_pipeline(frame, cfg)
        if rect is not None:
            result = obstacles.inflate(
                result, rect, params.margin, config.OBSTACLE_DISP_ERR, config.OBSTACLE_MAX_MARGIN
            )
        elif params.margin > 0:
            obs_inflated = [
                replace(
                    o,
                    polytopes={
                        k: [p.inflated(params.margin) for p in parts]
                        for k, parts in o.polytopes.items()
                    },
                )
                for o in result.obstacles
            ]
            result = replace(result, obstacles=obs_inflated)

        report = obstacles.check_safety(result, params.algo, params.too_close, params.body_radius)

        depth_bgr = (
            colorize_disp(disp, num_disp)
            if disp is not None
            else _colorize_depth(frame.depth, params.max_range)
        )
        if left_gray is not None and rect is not None:
            cam_bgr = cv.cvtColor(left_gray, cv.COLOR_GRAY2BGR)
            draw_k = obstacles.intrinsics(rect, left_gray.shape[1], left_gray.shape[0])
        else:
            cam_bgr = (depth_bgr.astype(np.float32) * 0.45).astype(np.uint8)
            draw_k = frame.intrinsics

        obstacles.draw(cam_bgr, result, draw_k, params.algo, report, params.max_range)
        top_bgr = obstacles.top_down(
            result, report, params.algo, draw_k, params.max_range, 300, params.too_close
        )
        strip_rgb = np.ascontiguousarray(
            _compose_2d_strip(cam_bgr, depth_bgr, top_bgr, height=300)[..., ::-1], dtype=np.uint8
        )

        # Precompute pure-NumPy 3D wireframes on worker; Open3D objects are built on main thread
        scene_pts = depth_to_points(frame, 0.1, params.max_range).astype(np.float64)
        obs_clouds = [
            (
                o.id,
                o.points.astype(np.float64),
                obstacles.distance_colors(o.points[:, 2], params.max_range)[..., ::-1].astype(
                    np.float64
                )
                / 255.0,
            )
            for o in result.obstacles
        ]
        hit_ids = {(h.obstacle_id, h.part_id) for h in report.hits} if report else set()
        poly_lines = []
        for o in result.obstacles:
            for poly in o.polytopes.get(params.algo, []):
                try:
                    verts, edges = polytope_wireframe(poly)
                except (DegenerateGeometry, RuntimeError):
                    continue
                is_hit = (poly.obstacle_id, poly.part_id) in hit_ids
                c = (
                    (1.0, 0.1, 0.1)
                    if is_hit
                    else tuple(
                        np.array(
                            obstacles.distance_color(
                                obstacles.part_distance(poly, o), params.max_range
                            )[::-1],
                            dtype=np.float64,
                        )
                        / 255.0
                    )
                )
                poly_lines.append((o.id, poly.part_id, verts.astype(np.float64), edges.astype(np.int32), c))

        hit_lines = (
            [np.array([np.zeros(3), h.closest_point], dtype=np.float64) for h in report.hits]
            if report
            else []
        )

        with self._lock:
            self._pending = {
                "strip_rgb": strip_rgb,
                "scene_pts": scene_pts,
                "obs_clouds": obs_clouds,
                "poly_lines": poly_lines,
                "hit_lines": hit_lines,
                "result": result,
                "report": report,
                "params": params,
            }

    def _apply_ui_update(self, d: dict):
        vec3 = o3d.utility.Vector3dVector
        scene = self.scene_widget.scene
        scene.clear_geometry()

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        scene.add_geometry("origin", axes, self._mat_pts)

        if len(d["scene_pts"]):
            pcd = o3d.geometry.PointCloud()
            pcd.points = vec3(d["scene_pts"])
            pcd.paint_uniform_color((0.45, 0.45, 0.45))
            scene.add_geometry("scene_cloud", pcd, self._mat_pts)

        for oid, pts, cols in d["obs_clouds"]:
            pcd = o3d.geometry.PointCloud()
            pcd.points = vec3(pts)
            pcd.colors = vec3(cols)
            scene.add_geometry(f"obs_{oid}", pcd, self._mat_pts)

        for oid, pid, verts, edges, color in d["poly_lines"]:
            ls = o3d.geometry.LineSet()
            ls.points = vec3(verts)
            ls.lines = o3d.utility.Vector2iVector(edges)
            ls.paint_uniform_color(color)
            scene.add_geometry(f"poly_{oid}_{pid}", ls, self._mat_lines)

        for i, seg in enumerate(d["hit_lines"]):
            ls = o3d.geometry.LineSet()
            ls.points = vec3(seg)
            ls.lines = o3d.utility.Vector2iVector(np.array([[0, 1]], dtype=np.int32))
            ls.paint_uniform_color((1.0, 1.0, 1.0))
            scene.add_geometry(f"hit_{i}", ls, self._mat_lines)

        p = d["params"]
        if not self._placed_3d:
            bounds = scene.bounding_box
            self.scene_widget.setup_camera(60.0, bounds, bounds.get_center())
            self.scene_widget.look_at(
                [0.0, 0.0, p.max_range * 0.45], [0.0, -1.2, -1.5], [0.0, -1.0, 0.0]
            )
            self._placed_3d = True

        self.strip_widget.update_image(o3d.geometry.Image(d["strip_rgb"]))

        result, report = d["result"], d["report"]
        ms = obstacles.total_ms(result)
        idx_txt = f" [{self._frame_idx + 1}/{self._n_frames}]" if self.mode == "recording" else ""
        self.status_lbl.text = f"{self.mode}{idx_txt} | {len(result.obstacles)} obs | {ms:.0f} ms"
        if report and report.too_close:
            self.alert_lbl.text = obstacles.alert_text(report)
            self.alert_lbl.text_color = gui.Color(1.0, 0.2, 0.2)
        else:
            clr = (
                f"{report.min_clearance:.2f} m"
                if report and np.isfinite(report.min_clearance)
                else "clear"
            )
            self.alert_lbl.text = f"Clearance: {clr}"
            self.alert_lbl.text_color = gui.Color(0.3, 0.9, 0.4)

    def _worker_loop(self):
        try:
            self._worker_loop_impl()
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self._pending_error = f"Error: {exc}"

    def _worker_loop_impl(self):
        if self.mode == "scene":
            scene = get_scene(self.scene_name)
            self._last_frame = scene.render(seed=self.seed)
            while not self._stop.is_set():
                if self._dirty.wait(timeout=0.1):
                    self._dirty.clear()
                    with self._lock:
                        p = replace(self.params)
                    self._process_and_publish(self._last_frame, p)
        elif self.mode == "recording":
            files = list_sequence(self.recording_dir)
            if not files:
                with self._lock:
                    self._pending_error = f"No .npz files in {self.recording_dir}"
                return
            self._offline_frames = [load_frame(f) for f in files]
            self._n_frames = len(self._offline_frames)
            while not self._stop.is_set():
                with self._lock:
                    paused, idx, p = self._paused, self._frame_idx, replace(self.params)
                if self._dirty.is_set():
                    self._dirty.clear()
                    self._process_and_publish(self._offline_frames[idx], p)
                elif not paused and self._n_frames > 1:
                    time.sleep(0.15)
                    with self._lock:
                        self._frame_idx = (self._frame_idx + 1) % self._n_frames
                    self._dirty.set()
                else:
                    time.sleep(0.05)
        elif self.mode == "images":
            left_raw, right_raw = (cv.imread(str(p), cv.IMREAD_GRAYSCALE) for p in self.images)
            rect = Rectifier.from_file(self.calib_path, config.ALPHA).at(left_raw.shape[::-1])
            left, right = rect.rectify(left_raw, right_raw)
            matcher = None
            while not self._stop.is_set():
                if self._dirty.wait(timeout=0.1):
                    self._dirty.clear()
                    with self._lock:
                        p = replace(self.params)
                    if matcher is None or self._matcher_key != (p.depth_algo, p.wls):
                        matcher = self._make_matcher(p.depth_algo, p.wls)
                        self._matcher_key = (p.depth_algo, p.wls)
                    disp = matcher.compute(left, right)
                    frame = obstacles.to_depth_frame(disp, rect, edge_px=p.edge_px, stride=p.stride)
                    self._process_and_publish(frame, p, left, disp, rect, matcher.num_disparities)
        else:  # live UDP stream
            rectifier = Rectifier.from_file(self.calib_path, config.ALPHA)
            matcher = self._make_matcher(self.params.depth_algo, self.params.wls)
            with Receiver(self.port, config.HOST, config.SOURCE) as rx:
                while not self._stop.is_set():
                    with self._lock:
                        paused = self._paused
                        rec_on, rec_dir = self._recording, self._record_dir
                        p = replace(self.params)
                    if self._matcher_key != (p.depth_algo, p.wls):
                        matcher = self._make_matcher(p.depth_algo, p.wls)
                        self._matcher_key = (p.depth_algo, p.wls)
                    if paused:
                        if (
                            self._dirty.is_set()
                            and self._last_disp is not None
                            and self._last_rect is not None
                        ):
                            self._dirty.clear()
                            frame = obstacles.to_depth_frame(
                                self._last_disp,
                                self._last_rect,
                                edge_px=p.edge_px,
                                stride=p.stride,
                            )
                            self._process_and_publish(
                                frame,
                                p,
                                self._last_left,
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
                    r = rectifier.at(pair.left.image.shape[::-1])
                    left, right = r.rectify(pair.left.image, pair.right.image)
                    missing = r.rectify_missing(pair.left.missing, pair.right.missing)
                    disp = matcher.compute(left, right, missing)
                    self._last_left, self._last_disp, self._last_rect = left, disp, r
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
                    self._process_and_publish(frame, p, left, disp, r, matcher.num_disparities)


def run_ui(**kwargs) -> None:
    app = gui.Application.instance
    app.initialize()
    _ui = GroundstationApp(**kwargs)
    app.run()
