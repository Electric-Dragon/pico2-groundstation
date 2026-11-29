"""Live disparity/depth viewer: receive -> rectify -> match.

  uv run python -m modules.depth [--algo sgbm|census-sgm|elas] [--headless]
  uv run python -m modules.depth --images left.png right.png [--rectified]

The window shows the rectified left image next to the colour-coded disparity
(near = warm, far = cool, black = no match), with the matching time and the
distance at the centre cross. Headless, it logs and rewrites --snapshot every 5 s.
--images runs once on a pair from disk (e.g. data/calib/0000_L.png and _R.png)
and writes --snapshot; the pair is rectified with --calib unless --rectified.
--obstacles also runs polytope3d on each depth image and outlines the obstacles
on the left image (with the distance to each one's nearest point); polytopes within
--too-close of the camera are drawn red and logged. --top-down adds a bird's-eye
panel of the obstacles, --3d an Open3D window (both imply --obstacles).
"""

import argparse
import logging
import signal
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np

from polytope3d.io import save_frame

from .. import config, obstacles
from ..rectify import DEFAULT_CALIB, Rectification, Rectifier
from . import ALGORITHMS, StereoMatcher, create, depth_mm
from .wls import WLS

log = logging.getLogger(__name__)

DEFAULT_SNAPSHOT = config.DATA_DIR / "disparity.png"
WINDOW = "depth"
TOP_WINDOW = "top-down"
QUIT_KEYS = (ord("q"), 27)  # q, Esc: in any window, end the program


def window_closed(name: str, shown: bool) -> bool:
    """True once a window that was shown has been closed with its close button."""
    return shown and cv.getWindowProperty(name, cv.WND_PROP_VISIBLE) < 1


def colorize(disp: np.ndarray, num_disparities: int) -> np.ndarray:
    """BGR image of a disparity map: TURBO colour map over 0..num_disparities, black where NaN."""
    valid = np.isfinite(disp)
    scaled = np.zeros(disp.shape, np.uint8)
    scaled[valid] = np.clip(disp[valid] * (255 / num_disparities), 0, 255).astype(np.uint8)
    view = cv.applyColorMap(scaled, cv.COLORMAP_TURBO)
    view[~valid] = 0
    return view


def render(
    left: np.ndarray, disp: np.ndarray, matcher: StereoMatcher, ms: float, r: Rectification | None
) -> np.ndarray:
    """Rectified left | disparity, with timing, coverage and the distance at the centre."""
    view = np.hstack(
        [cv.cvtColor(left, cv.COLOR_GRAY2BGR), colorize(disp, matcher.num_disparities)]
    )
    h, w = disp.shape
    cx, cy = w + w // 2, h // 2
    cv.drawMarker(view, (cx, cy), (255, 255, 255), cv.MARKER_CROSS, 10, 1)
    lines = [f"{matcher.name} {ms:.0f} ms  {np.isfinite(disp).mean():.0%} valid"]
    d = disp[cy - 2 : cy + 3, w // 2 - 2 : w // 2 + 3]
    if np.isfinite(d).any():
        d_c = float(np.nanmedian(d))
        lines.append(
            f"centre d={d_c:.1f} px"
            + (
                f"  {depth_mm(np.array([d_c]), r.focal_px, r.baseline_mm)[0] / 1000:.2f} m"
                if r and d_c > 0
                else ""
            )
        )
    for i, text in enumerate(lines):
        put_label(view, text, (6, 16 + 16 * i))
    return view


def put_label(view: np.ndarray, text: str, org: tuple[int, int],
              color: tuple[int, int, int] = (255, 255, 255)) -> None:
    ## Outline from 1 px offsets: a thicker stroke widens every glyph's advance in OpenCV,
    ## so a thick black copy drifts right of the text and leaves a ghost.
    x, y = org
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        cv.putText(view, text, (x + dx, y + dy), cv.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv.LINE_AA)
    cv.putText(view, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv.LINE_AA)


FPS_WINDOW_S = 2.0  # pairs/s on screen is averaged over this long
STALL_S = 1.0  # no pair for this long shows a stall warning instead


def with_rate(view: np.ndarray, arrivals: deque[float], now: float) -> np.ndarray:
    """Copy of view with the live pairs/s (or how long the stream has stalled) bottom-left.
    Redrawn every loop, so it keeps counting while no frames arrive."""
    while len(arrivals) > 1 and now - arrivals[0] > FPS_WINDOW_S:
        arrivals.popleft()  # keeps the newest, so a stall can say how long it has lasted
    shown = view.copy()
    org = (6, view.shape[0] - 8)
    if arrivals and now - arrivals[-1] < STALL_S:
        put_label(shown, f"{len(arrivals) / FPS_WINDOW_S:.1f} fps", org)
    elif arrivals:
        put_label(shown, f"no frames for {now - arrivals[-1]:.0f} s", org, (0, 0, 255))
    return shown


def timed(
    matcher: StereoMatcher,
    left: np.ndarray,
    right: np.ndarray,
    missing: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    disp = matcher.compute(left, right, missing)
    return disp, (time.perf_counter() - t0) * 1000


def draw_obstacles(
    view: np.ndarray, result, report, r: Rectification, shape, args, panel: bool
) -> np.ndarray:
    """Obstacle outlines on the left image. With --top-down and `panel` (snapshots), the
    top-down view is added on the right at image height: returns a new, wider array.
    With a display it gets its own window instead (show_top_down)."""
    h, w = shape  # draw on the full-size image, whatever stride the pipeline used
    k = obstacles.intrinsics(r, w, h)
    if result is not None:
        obstacles.draw(view, result, k, args.obstacle_algo, report, args.max_range)
    if args.top_down and panel:
        view = np.hstack([view, top_down(result, report, k, h, args)])
    return view


def top_down(result, report, k, size: int, args) -> np.ndarray:
    return obstacles.top_down(
        result, report, args.obstacle_algo, k, args.max_range, size, args.too_close
    )


def show_top_down(result, report, r: Rectification, shape, args) -> None:
    h, w = shape
    k = obstacles.intrinsics(r, w, h)
    cv.imshow(TOP_WINDOW, top_down(result, report, k, args.top_down_px, args))


def open_3d(args):
    try:
        return obstacles.Viewer3D(args.max_range, args.size_3d)
    except (RuntimeError, ValueError) as e:
        sys.exit(f"--3d: {e}")


def run_images(args, matcher: StereoMatcher) -> None:
    left, right = (cv.imread(str(p), cv.IMREAD_GRAYSCALE) for p in args.images)
    for p, img in zip(args.images, (left, right)):
        if img is None:
            sys.exit(f"can't read {p}")
    r = None
    if not args.rectified:
        if not args.calib.exists():
            sys.exit(
                f"{args.calib} not found: pass --rectified if the images already are, or calibrate first"
            )
        r = Rectifier.from_file(args.calib, args.alpha).at(left.shape[::-1])
        left, right = r.rectify(left, right)
    disp, ms = timed(matcher, left, right)
    if args.record is not None and r is not None:
        rec = obstacles.to_depth_frame(disp, r, edge_px=0.0, stride=1)
        save_frame(args.record / f"{args.images[0].stem}.npz", rec)
    log.info(
        "%s: %.0f ms, %.0f%% valid, disparity %.1f..%.1f px",
        matcher.name,
        ms,
        100 * np.isfinite(disp).mean(),
        np.nanmin(disp),
        np.nanmax(disp),
    )
    view = render(left, disp, matcher, ms, r)
    if args.obstacles:
        if r is None:
            sys.exit("--obstacles needs the calibration for distances: drop --rectified")
        result, report = args.stage.run(disp, r)
        view = draw_obstacles(view, result, report, r, disp.shape, args, panel=True)
        log.info("obstacles: %s", obstacles.summary(result, report))
    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(args.snapshot), view)
    log.info("wrote %s", args.snapshot)
    if args.view_3d:
        v3d = open_3d(args)
        v3d.show(result, report, args.obstacle_algo, args.stage.last_frame)
        log.info("3D window open; close it to exit")
        try:
            while v3d.poll():
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        v3d.close()


def run_live(args, matcher: StereoMatcher) -> None:
    from ..receiver import Receiver, link_report, no_display

    if not args.calib.exists():
        sys.exit(f"{args.calib} not found: run `calibrate capture` and `calibrate solve` first")
    rect = Rectifier.from_file(args.calib, args.alpha)
    headless = args.headless or no_display()
    if headless:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
    if args.view_3d and headless:
        if not args.view_3d_from_env:  # asked for on this run: say so instead of ignoring it
            sys.exit("--3d needs a display: drop --headless, or use --top-down (in the snapshot)")
        log.warning("no display: GCS_OBSTACLE_3D ignored (--top-down works headless)")
        args.view_3d = False
    v3d = open_3d(args) if args.view_3d else None
    ## short waits keep the 3D window responsive between pairs
    wait_s = 0.02 if v3d is not None else 0.1

    if args.obstacles:
        tracker = obstacles.ObstacleTracker(
            args.obstacle_confirm, args.obstacle_hold, config.OBSTACLE_GATE, args.disp_err
        )
        args.stage.tracker = tracker if tracker.active else None
    ## The obstacle stage runs at most args.obstacle_hz times a second, on the newest pair;
    ## frames in between show the last result.
    min_gap = 1 / args.obstacle_hz
    count, times, view, result, report = 0, [], None, None, None
    top_shown = False
    was_close = False
    obs_runs, obs_times, last_obs = 0, [], -np.inf
    last_log = time.monotonic()
    arrivals: deque[float] = deque()
    try:
        with Receiver(args.port, args.host, args.source) as rx:
            prev_stats = replace(rx.asm.stats)
            while True:
                pair = rx.get(timeout=wait_s)
                if pair is not None:
                    count += 1
                    arrivals.append(time.monotonic())
                    r = rect.at(pair.left.image.shape[::-1])
                    left, right = r.rectify(pair.left.image, pair.right.image)
                    ## rows lost in transit were interpolated; leave their depth unknown
                    missing = r.rectify_missing(pair.left.missing, pair.right.missing)
                    disp, ms = timed(matcher, left, right, missing)
                    if args.record is not None:
                        rec = obstacles.to_depth_frame(
                            disp, r, pair.frame_id, pair.left.t_capture_us, edge_px=0.0, stride=1
                        )
                        save_frame(args.record / f"{pair.frame_id:06d}.npz", rec)
                    times.append(ms)
                    view = render(left, disp, matcher, ms, r)
                    if args.obstacles:
                        if time.monotonic() - last_obs >= min_gap:
                            last_obs = time.monotonic()
                            result, report = args.stage.run(
                                disp, r, pair.frame_id, pair.left.t_capture_us
                            )
                            obs_runs += 1
                            obs_times.append((time.monotonic() - last_obs) * 1000)
                            close = report is not None and report.too_close
                            if close and not was_close:
                                log.warning(
                                    "frame %d: %s", pair.frame_id, obstacles.alert_text(report)
                                )
                            elif was_close and not close:
                                log.info("frame %d: clear again", pair.frame_id)
                            was_close = close
                            if v3d is not None:
                                v3d.show(result, report, args.obstacle_algo, args.stage.last_frame)
                        view = draw_obstacles(
                            view, result, report, r, disp.shape, args, panel=headless
                        )
                        if args.top_down and not headless:
                            show_top_down(result, report, r, disp.shape, args)
                            top_shown = True

                if not headless and view is not None:
                    cv.imshow(
                        WINDOW,
                        cv.resize(
                            with_rate(view, arrivals, time.monotonic()),
                            None,
                            fx=args.scale,
                            fy=args.scale,
                            interpolation=cv.INTER_NEAREST,
                        ),
                    )
                ## OpenCV first: Open3D's poll_events() empties the macOS event queue, keys
                ## for the OpenCV windows included, and OpenCV only sees keys in waitKey.
                if not headless:
                    key = cv.waitKey(1) & 0xFF
                    if (
                        key in QUIT_KEYS
                        or window_closed(WINDOW, view is not None)
                        or window_closed(TOP_WINDOW, top_shown)
                    ):
                        break
                if v3d is not None and not v3d.poll():
                    break  # 3D window closed, or q / Esc in it

                now = time.monotonic()
                if now - last_log >= 5.0:
                    match = f"match {np.mean(times):.0f} ms" if times else ""
                    log.info(
                        "%.1f pairs/s  %s  consumer-dropped %d  %s",
                        count / (now - last_log),
                        match,
                        rx.dropped,
                        rx.asm.stats,
                    )
                    log.info("link: %s", link_report(rx.asm.stats, prev_stats, now - last_log))
                    prev_stats = replace(rx.asm.stats)
                    if result is not None:
                        hz = obs_runs / (now - last_log)
                        log.info(
                            "obstacles: %.1f Hz, %.0f ms each: %s",
                            hz,
                            np.mean(obs_times) if obs_times else 0,
                            obstacles.summary(result, report),
                        )
                        if hz < 1:
                            log.warning(
                                "obstacle stage below 1 Hz (%.1f Hz at %.1f pairs/s)",
                                hz,
                                count / (now - last_log),
                            )
                    if headless and view is not None:
                        cv.imwrite(str(args.snapshot), with_rate(view, arrivals, now))
                    count, times, last_log = 0, [], now
                    obs_runs, obs_times = 0, []
    except KeyboardInterrupt:
        pass
    finally:
        if v3d is not None:
            v3d.close()
    if not headless:
        cv.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stereo depth from the Pico's live stream (or a saved pair)."
    )
    parser.add_argument(
        "--algo",
        choices=list(ALGORITHMS),
        default=config.DEPTH_ALGO,
        help=f"stereo matcher (default {config.DEPTH_ALGO}, from GCS_DEPTH_ALGO)",
    )
    parser.add_argument(
        "--num-disparities",
        type=int,
        default=config.NUM_DISPARITIES,
        help=f"disparity search range in px (default {config.NUM_DISPARITIES})",
    )
    parser.add_argument(
        "--wls",
        action=argparse.BooleanOptionalAction,
        default=config.WLS,
        help=f"edge-aware WLS post-filter on the disparity (default {config.WLS})",
    )
    parser.add_argument(
        "--wls-lambda",
        type=float,
        default=config.WLS_LAMBDA,
        help=f"WLS smoothing strength (default {config.WLS_LAMBDA:g})",
    )
    parser.add_argument(
        "--wls-sigma",
        type=float,
        default=config.WLS_SIGMA,
        help=f"WLS image-edge sensitivity, smaller = sharper (default {config.WLS_SIGMA:g})",
    )
    parser.add_argument(
        "--wls-fill",
        action=argparse.BooleanOptionalAction,
        default=config.WLS_FILL,
        help=f"WLS also fills holes with guesses (default {config.WLS_FILL})",
    )
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument(
        "--alpha", type=float, default=config.ALPHA, help="0 = crop to valid pixels, 1 = keep all"
    )
    parser.add_argument(
        "--images",
        nargs=2,
        type=Path,
        metavar=("LEFT", "RIGHT"),
        help="run once on this pair instead of the live stream",
    )
    parser.add_argument("--rectified", action="store_true", help="--images are already rectified")
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--source", default=config.SOURCE, help="only accept chunks from this IP")
    parser.add_argument(
        "--headless", action="store_true", help="no window: log, and write --snapshot"
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT,
        help=f"output image: headless (every 5 s) or --images (default {DEFAULT_SNAPSHOT})",
    )
    parser.add_argument(
        "--record",
        type=Path,
        help="save each frame as a full-res DepthFrame .npz in this folder for offline tuning",
    )
    parser.add_argument("--scale", type=int, default=2, help="window: preview magnification")
    parser.add_argument(
        "--obstacles",
        action="store_true",
        help="also fit obstacle polytopes (polytope3d) and outline them",
    )
    parser.add_argument(
        "--obstacle-algo",
        choices=obstacles.FITTERS,
        default=config.OBSTACLE_ALGO,
        help=f"polytope fitter for --obstacles (default {config.OBSTACLE_ALGO})",
    )
    parser.add_argument(
        "--max-range",
        type=float,
        default=config.OBSTACLE_MAX_RANGE,
        help=f"--obstacles: ignore depth beyond this, m (default {config.OBSTACLE_MAX_RANGE})",
    )
    parser.add_argument(
        "--edge-px",
        type=float,
        default=config.OBSTACLE_EDGE_PX,
        help="--obstacles: drop pixels whose disparity jumps by more than this "
        f"from a neighbour (flying pixels; 0 = off, default {config.OBSTACLE_EDGE_PX:g})",
    )
    parser.add_argument(
        "--obstacle-margin",
        type=float,
        default=config.OBSTACLE_MARGIN,
        help=f"--obstacles: base safety margin, m (default {config.OBSTACLE_MARGIN:g})",
    )
    parser.add_argument(
        "--disp-err",
        type=float,
        default=config.OBSTACLE_DISP_ERR,
        help="--obstacles: disparity error (px) whose depth error, growing with Z², "
        f"is added to the margin (default {config.OBSTACLE_DISP_ERR:g})",
    )
    parser.add_argument(
        "--floor",
        action=argparse.BooleanOptionalAction,
        default=config.OBSTACLE_FLOOR,
        help="--obstacles: remove a fitted floor plane first; off for a drone, where "
        f"the floor may be out of view (default {config.OBSTACLE_FLOOR})",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=config.OBSTACLE_STRIDE,
        help="--obstacles: use every Nth depth pixel each way for the point cloud "
        f"(default {config.OBSTACLE_STRIDE})",
    )
    parser.add_argument(
        "--obstacle-hz",
        type=float,
        default=config.OBSTACLE_HZ,
        help=f"--obstacles, live: run at most this often (default {config.OBSTACLE_HZ:g})",
    )
    parser.add_argument(
        "--obstacle-confirm",
        default=config.OBSTACLE_CONFIRM,
        metavar="N/M",
        help="--obstacles, live: report an obstacle once seen in N of the last M "
        f"runs; 1/1 = off (default {config.OBSTACLE_CONFIRM})",
    )
    parser.add_argument(
        "--obstacle-hold",
        type=int,
        default=config.OBSTACLE_HOLD,
        help="--obstacles, live: keep a reported obstacle this many missed runs "
        f"(default {config.OBSTACLE_HOLD})",
    )
    parser.add_argument(
        "--too-close",
        type=float,
        default=config.OBSTACLE_TOO_CLOSE,
        metavar="M",
        help="--obstacles: draw red and log polytopes (margin included) within this many "
        f"metres of the camera; 0 = off (default {config.OBSTACLE_TOO_CLOSE:g})",
    )
    parser.add_argument(
        "--body-radius",
        type=float,
        default=config.OBSTACLE_BODY_RADIUS,
        help="--obstacles: vehicle radius, m, added to --too-close "
        f"(default {config.OBSTACLE_BODY_RADIUS:g})",
    )
    parser.add_argument(
        "--top-down",
        action=argparse.BooleanOptionalAction,
        default=config.OBSTACLE_TOP_DOWN,
        help="add a bird's-eye panel of the obstacles to the view (and snapshot); "
        f"implies --obstacles (default {config.OBSTACLE_TOP_DOWN})",
    )
    parser.add_argument(
        "--3d",
        dest="view_3d",
        action=argparse.BooleanOptionalAction,
        default=None,  # None: GCS_OBSTACLE_3D, which is skipped (not an error) headless
        help="also show the obstacles and point cloud in an Open3D window (needs a display); "
        f"implies --obstacles (default {config.OBSTACLE_3D})",
    )
    parser.add_argument(
        "--top-down-px",
        type=int,
        default=config.OBSTACLE_TOP_DOWN_PX,
        help="--top-down with a display: size of its square window, px "
        f"(default {config.OBSTACLE_TOP_DOWN_PX})",
    )
    parser.add_argument(
        "--3d-size",
        dest="size_3d",
        default=config.OBSTACLE_3D_SIZE,
        metavar="WxH",
        help=f"--3d: window size (default {config.OBSTACLE_3D_SIZE})",
    )
    args = parser.parse_args(argv)
    if args.top_down_px < 100:
        parser.error("--top-down-px must be >= 100")
    args.view_3d_from_env = args.view_3d is None
    if args.view_3d_from_env:
        args.view_3d = config.OBSTACLE_3D
    args.obstacles = args.obstacles or args.top_down or args.view_3d
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ## `docker stop` sends SIGTERM, which PID 1 otherwise ignores.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    try:
        matcher = create(args.algo, num_disparities=args.num_disparities)
        if args.wls:
            matcher = WLS(matcher, args.wls_lambda, args.wls_sigma, args.wls_fill)
    except ValueError as e:  # bad settings, e.g. from .env
        sys.exit(str(e))
    log.info("depth algorithm: %r", matcher)
    if args.obstacles:
        try:
            args.stage = obstacles.ObstacleStage(
                algo=args.obstacle_algo,
                max_range=args.max_range,
                floor=args.floor,
                edge_px=args.edge_px,
                stride=args.stride,
                margin=args.obstacle_margin,
                disp_err=args.disp_err,
                too_close=args.too_close,
                body_radius=args.body_radius,
            )
            obstacles.parse_confirm(args.obstacle_confirm)
            if args.obstacle_hz <= 0:
                raise ValueError("--obstacle-hz must be > 0")
        except ValueError as e:
            sys.exit(f"--obstacles: {e}")
        log.info(
            "obstacles: %s, max range %.1f m, floor removal %s, stride %d, too close %s",
            args.obstacle_algo,
            args.max_range,
            "on" if args.floor else "off",
            args.stride,
            f"{args.too_close:g} m" if args.too_close > 0 else "off",
        )
    if args.images:
        run_images(args, matcher)
    else:
        run_live(args, matcher)
