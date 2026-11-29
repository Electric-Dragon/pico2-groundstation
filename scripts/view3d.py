"""Interactive 3D Open3D viewer for synthetic scenes, recorded .npz folders, or live Pico stream.

Controls inside the window:
  M     : cycle polytope algorithm (aabb -> obb -> kdop14 -> kdop26 -> hull -> hull_simple -> split_obb)
  N / P : next / previous frame (when viewing a multi-frame recording)
  Q / Esc : quit

Usage:
  uv run python scripts/view3d.py --scene stress --threshold 3.0
  uv run python scripts/view3d.py --recording data/wall_2m --no-floor --range-norm
  uv run python scripts/view3d.py --live --method hull_simple --threshold 1.5
"""

import argparse
import sys
import time
from pathlib import Path

import open3d as o3d

from polytope3d.algos import ALGORITHMS, MULTI_ALGORITHMS
from polytope3d.io import list_sequence, load_frame
from polytope3d.pipeline import PipelineConfig, run_pipeline
from polytope3d.preprocessing import split_by_plane
from polytope3d.reconstruction import depth_to_points
from polytope3d.safety import check_too_close
from polytope3d.scenes import SCENES, get_scene
from polytope3d.viewer import build_open3d_geometries

ROOT = Path(__file__).resolve().parent.parent
ALL_ALGOS = (*ALGORITHMS, *MULTI_ALGORITHMS)


def _load_offline_frames(args):
    if args.recording is not None:
        files = list_sequence(args.recording)
        if not files:
            raise SystemExit(f"no .npz files found in {args.recording}")
        frames = [load_frame(p) for p in files]
        cfg = PipelineConfig(
            remove_floor=not args.no_floor,
            outlier_range_normalized=args.range_norm,
            algorithms=ALL_ALGOS,
        )
        return frames, cfg
    scene = get_scene(args.scene)
    cfg = PipelineConfig(
        **scene.pipeline,
        remove_floor=not args.no_floor,
        outlier_range_normalized=args.range_norm,
        algorithms=ALL_ALGOS,
    )
    return [scene.render(seed=args.seed)], cfg


def _run_offline(args):
    frames, cfg = _load_offline_frames(args)
    state = {"frame_idx": 0, "algo_idx": ALL_ALGOS.index(args.method), "cache": {}}

    def get_frame_data(idx):
        if idx not in state["cache"]:
            frame = frames[idx]
            result = run_pipeline(frame, cfg)
            floor_pts = None
            if result.floor is not None:
                pts = depth_to_points(frame, cfg.min_range, cfg.max_range)
                _, floor_pts, _ = split_by_plane(
                    pts, result.floor, cfg.floor_threshold, cfg.floor_threshold_per_z2
                )
            state["cache"][idx] = (result, floor_pts)
        return state["cache"][idx]

    def refresh(vis, reset_view=False):
        idx = state["frame_idx"]
        method = ALL_ALGOS[state["algo_idx"]]
        result, floor_pts = get_frame_data(idx)
        polys = [p for o in result.obstacles for p in o.polytopes.get(method, [])]
        report = check_too_close(polys, args.threshold, body_radius=args.body_radius)
        alert_ids = {(h.obstacle_id, h.part_id) for h in report.hits}
        print(
            f"[frame {idx + 1}/{len(frames)}] method={method:11s} "
            f"obstacles={len(result.obstacles)} too_close={report.too_close} "
            f"min_clearance={report.min_clearance:.2f}m"
        )
        vis.clear_geometries()
        for g in build_open3d_geometries(
            result, method, floor_points=floor_pts, too_close_ids=alert_ids
        ):
            vis.add_geometry(g, reset_bounding_box=reset_view)
        return False

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="polytope3d viewer", width=1280, height=720)
    refresh(vis, reset_view=True)

    def next_algo(v):
        state["algo_idx"] = (state["algo_idx"] + 1) % len(ALL_ALGOS)
        return refresh(v)

    def next_frame(v):
        if len(frames) > 1:
            state["frame_idx"] = (state["frame_idx"] + 1) % len(frames)
            return refresh(v)
        return False

    def prev_frame(v):
        if len(frames) > 1:
            state["frame_idx"] = (state["frame_idx"] - 1) % len(frames)
            return refresh(v)
        return False

    vis.register_key_callback(ord("M"), next_algo)
    vis.register_key_callback(ord("N"), next_frame)
    vis.register_key_callback(ord("P"), prev_frame)
    vis.run()
    vis.destroy_window()


def _run_live(args):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from modules import config, obstacles
    from modules.depth import create as create_matcher
    from modules.depth.wls import WLS
    from modules.receiver import Receiver
    from modules.rectify import DEFAULT_CALIB, Rectifier

    calib = args.calib or DEFAULT_CALIB
    if not calib.exists():
        raise SystemExit(f"{calib} not found: calibrate the stereo rig first")

    rect = Rectifier.from_file(calib, config.ALPHA)
    matcher = create_matcher(args.depth_algo, num_disparities=config.NUM_DISPARITIES)
    if args.wls:
        matcher = WLS(matcher, config.WLS_LAMBDA, config.WLS_SIGMA, config.WLS_FILL)

    state = {"algo_idx": ALL_ALGOS.index(args.method)}
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="polytope3d live 3D", width=1280, height=720)
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3))

    def next_algo(_v):
        state["algo_idx"] = (state["algo_idx"] + 1) % len(ALL_ALGOS)
        print(f"[live] switched method -> {ALL_ALGOS[state['algo_idx']]}")
        return False

    vis.register_key_callback(ord("M"), next_algo)

    min_gap = 1.0 / args.hz
    last_run = -1e9
    first_frame = True
    port = args.port or config.PORT
    print(f"[live] listening on UDP port {port} (press M in window to cycle algorithms)...")

    try:
        with Receiver(port, config.HOST, config.SOURCE) as rx:
            while vis.poll_events():
                pair = rx.get(timeout=0.02)
                now = time.monotonic()
                if pair is not None and now - last_run >= min_gap:
                    last_run = now
                    method = ALL_ALGOS[state["algo_idx"]]
                    r = rect.at(pair.left.image.shape[::-1])
                    left, right = r.rectify(pair.left.image, pair.right.image)
                    missing = r.rectify_missing(pair.left.missing, pair.right.missing)
                    disp = matcher.compute(left, right, missing)
                    frame = obstacles.to_depth_frame(
                        disp,
                        r,
                        pair.frame_id,
                        pair.left.t_capture_us,
                        edge_px=config.OBSTACLE_EDGE_PX,
                        stride=args.stride,
                    )
                    cfg = obstacles.pipeline_config(
                        method, max_range=args.max_range, remove_floor=not args.no_floor
                    )
                    result = run_pipeline(frame, cfg)
                    result = obstacles.inflate(
                        result,
                        r,
                        config.OBSTACLE_MARGIN,
                        config.OBSTACLE_DISP_ERR,
                        config.OBSTACLE_MAX_MARGIN,
                    )
                    polys = [p for o in result.obstacles for p in o.polytopes.get(method, [])]
                    report = check_too_close(polys, args.threshold, body_radius=args.body_radius)
                    alert_ids = {(h.obstacle_id, h.part_id) for h in report.hits}
                    print(
                        f"[live #{pair.frame_id}] method={method:11s} "
                        f"obstacles={len(result.obstacles)} too_close={report.too_close} "
                        f"min_clearance={report.min_clearance:.2f}m"
                    )
                    vis.clear_geometries()
                    for g in build_open3d_geometries(result, method, too_close_ids=alert_ids):
                        vis.add_geometry(g, reset_bounding_box=first_frame)
                    first_frame = False
                vis.update_renderer()
    except KeyboardInterrupt:
        pass
    finally:
        vis.destroy_window()


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--scene", default="stress", choices=sorted(SCENES))
    src.add_argument("--recording", type=Path, help="folder of recorded DepthFrame .npz files")
    src.add_argument("--live", action="store_true", help="stream live stereo frames over UDP")
    parser.add_argument("--method", default="hull_simple", choices=ALL_ALGOS)
    parser.add_argument("--threshold", type=float, default=2.0, help="too-close alert distance (m)")
    parser.add_argument(
        "--body-radius", type=float, default=0.0, help="vehicle clearance radius (m)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-floor", action="store_true")
    parser.add_argument("--range-norm", action="store_true")
    # Live-only options
    parser.add_argument("--calib", type=Path, default=None, help="live: path to calib.npz")
    parser.add_argument("--port", type=int, default=None, help="live: UDP port (default GCS_PORT)")
    parser.add_argument("--depth-algo", default="sgbm", choices=["sgbm", "census-sgm", "elas"])
    parser.add_argument("--wls", action="store_true", help="live: enable WLS disparity filter")
    parser.add_argument("--stride", type=int, default=2, help="live: pixel subsample stride")
    parser.add_argument("--max-range", type=float, default=4.0, help="live: max depth in metres")
    parser.add_argument("--hz", type=float, default=5.0, help="live: max 3D refresh rate (Hz)")
    args = parser.parse_args()

    if args.live:
        _run_live(args)
    else:
        _run_offline(args)


if __name__ == "__main__":
    main()
