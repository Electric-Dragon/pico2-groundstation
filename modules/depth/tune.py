"""Visual stereo tuning: capture a burst of raw pairs, then try matchers and settings on it.

  uv run python -m modules.depth.tune capture              # live view; c = save a burst
  uv run python -m modules.depth.tune capture --headless   # save one burst at once, then exit
  uv run python -m modules.depth.tune view                 # newest burst in data/tune/
  uv run python -m modules.depth.tune view data/tune/20261206-153000

A burst is --count complete pairs of a static scene, saved raw (not rectified) as
NNN_L.png / NNN_R.png (frame ids in burst.json), so rectification can change later.

`view` opens one window: a 2x2 grid of the rectified left image, the disparity on a
fixed colour scale (0 .. num_disparities, black = no match), the flicker map (per-pixel
std of the disparity over the burst: on a static scene this is pure matcher noise) and
a pinned disparity to compare against, plus a sidebar with algorithm buttons, a slider
per setting (value shown, amber when it differs from .env, tick = .env value), a
description of the selected setting, timing / coverage / flicker numbers and a colour
bar in px and metres. Hover a pixel for its disparity, distance and flicker.

Mouse: click an algorithm, click or drag a slider, click a toggle, scroll on a row.
Keys: up/down (j/k) select a setting, left/right (h/l) change it, 1-5 / tab algorithm,
space play/pause, n / b next / previous frame, f flicker map on/off (recomputed for
every change while on), p pin the current settings to the bottom-right view, u unpin,
x swap current and pinned, e export the settings as .env lines (logged, and written
next to the burst), s snapshot of the window, r reset to the .env settings, q / Esc quit.
"""

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from .. import config
from ..rectify import DEFAULT_CALIB, Rectification, Rectifier, draw_rows
from . import create, depth_mm
from .cli import QUIT_KEYS, colorize, put_label
from .wls import WLS

log = logging.getLogger(__name__)

TUNE_DIR = config.DATA_DIR / "tune"
WINDOW = "tune"
FLICKER_MAX_PX = 2.0  # flicker colour scale: 0 .. this many px of std
DEBOUNCE_S = 0.2  # recompute once a trackbar has rested this long
CACHE_MAX = 400  # cached disparity maps (settings x frame)


## ---- settings ------------------------------------------------------------------------


@dataclass
class Param:
    key: str  # constructor keyword (or wls_* / num_disparities)
    env: str  # GCS_* name for export
    values: list  # positions of the trackbar


def _opts(default, values: list) -> list:
    """values with the .env default added if it isn't one of them, sorted when possible."""
    if default in values:
        return list(values)
    try:
        return sorted([*values, default])
    except TypeError:
        return [*values, default]


SPECKLE_SIZES = [0, 25, 50, 100, 150, 200, 300]

## per algorithm: settings that have a GCS_* variable, so the result can go in .env
ALGO_PARAMS: dict[str, list[Param]] = {
    "sgbm": [
        Param(
            "block_size", "GCS_SGBM_BLOCK_SIZE", _opts(config.SGBM_BLOCK_SIZE, [1, 3, 5, 7, 9, 11])
        ),
        Param(
            "P1",
            "GCS_SGBM_P1",
            _opts(config.SGBM_P1, [0, 25, 50, 100, 150, 200, 300, 400, 600, 800]),
        ),
        Param(
            "P2",
            "GCS_SGBM_P2",
            _opts(config.SGBM_P2, [0, 100, 200, 400, 600, 800, 1200, 1600, 2400, 3200]),
        ),
        Param(
            "uniqueness",
            "GCS_SGBM_UNIQUENESS",
            _opts(config.SGBM_UNIQUENESS, [0, 1, 2, 3, 5, 7, 10, 15, 20, 30]),
        ),
        Param(
            "lr_max_diff",
            "GCS_SGBM_LR_MAX_DIFF",
            _opts(config.SGBM_LR_MAX_DIFF, [-1, 0, 1, 2, 3, 5]),
        ),
        Param(
            "speckle_size", "GCS_SGBM_SPECKLE_SIZE", _opts(config.SGBM_SPECKLE_SIZE, SPECKLE_SIZES)
        ),
        Param(
            "speckle_range",
            "GCS_SGBM_SPECKLE_RANGE",
            _opts(config.SGBM_SPECKLE_RANGE, [1, 2, 3, 4, 6, 8]),
        ),
    ],
    "census-sgm": [
        Param(
            "window",
            "GCS_CENSUS_WINDOW",
            _opts(config.CENSUS_WINDOW, ["3x3", "5x3", "5x5", "7x5", "7x7", "9x5", "9x7"]),
        ),
        Param("P1", "GCS_SGM_P1", _opts(config.SGM_P1, [1, 2, 4, 6, 8, 10, 15, 20, 30])),
        Param("P2", "GCS_SGM_P2", _opts(config.SGM_P2, [10, 20, 30, 45, 60, 90, 120, 180, 240])),
        Param("paths", "GCS_SGM_PATHS", [4, 8]),
        Param(
            "uniqueness",
            "GCS_SGM_UNIQUENESS",
            _opts(config.SGM_UNIQUENESS, [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0]),
        ),
        Param(
            "lr_max_diff",
            "GCS_SGM_LR_MAX_DIFF",
            _opts(config.SGM_LR_MAX_DIFF, [-1.0, 0.0, 1.0, 2.0, 3.0]),
        ),
        Param(
            "speckle_size", "GCS_SGM_SPECKLE_SIZE", _opts(config.SGM_SPECKLE_SIZE, SPECKLE_SIZES)
        ),
        Param(
            "speckle_range",
            "GCS_SGM_SPECKLE_RANGE",
            _opts(config.SGM_SPECKLE_RANGE, [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]),
        ),
    ],
    "elas": [],  # its parameters are constructor defaults, not settings
    "hitnet": [Param("lr_check", "GCS_NN_LR_CHECK", [False, True])],
    "crestereo": [Param("lr_check", "GCS_NN_LR_CHECK", [False, True])],
}
COMMON = [
    Param(
        "num_disparities",
        "GCS_NUM_DISPARITIES",
        _opts(config.NUM_DISPARITIES, [16, 32, 48, 64, 80, 96, 112, 128]),
    ),
]
WLS_PARAMS = [
    Param("wls", "GCS_WLS", [False, True]),
    Param(
        "wls_lambda",
        "GCS_WLS_LAMBDA",
        _opts(
            config.WLS_LAMBDA, [500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0, 32000.0, 64000.0]
        ),
    ),
    Param(
        "wls_sigma",
        "GCS_WLS_SIGMA",
        _opts(config.WLS_SIGMA, [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]),
    ),
    Param("wls_fill", "GCS_WLS_FILL", [False, True]),
]
DEFAULTS = {
    "num_disparities": config.NUM_DISPARITIES,
    "block_size": config.SGBM_BLOCK_SIZE,
    "window": config.CENSUS_WINDOW,
    "paths": config.SGM_PATHS,
    "lr_check": config.NN_LR_CHECK,
    "wls": config.WLS,
    "wls_lambda": config.WLS_LAMBDA,
    "wls_sigma": config.WLS_SIGMA,
    "wls_fill": config.WLS_FILL,
}
ALGO_DEFAULTS = {  # keys the algorithms share but with separate settings
    "sgbm": {
        "P1": config.SGBM_P1,
        "P2": config.SGBM_P2,
        "uniqueness": config.SGBM_UNIQUENESS,
        "lr_max_diff": config.SGBM_LR_MAX_DIFF,
        "speckle_size": config.SGBM_SPECKLE_SIZE,
        "speckle_range": config.SGBM_SPECKLE_RANGE,
    },
    "census-sgm": {
        "P1": config.SGM_P1,
        "P2": config.SGM_P2,
        "uniqueness": config.SGM_UNIQUENESS,
        "lr_max_diff": config.SGM_LR_MAX_DIFF,
        "speckle_size": config.SGM_SPECKLE_SIZE,
        "speckle_range": config.SGM_SPECKLE_RANGE,
    },
}


def default_settings() -> dict[str, dict]:
    """Per algorithm, its current .env settings (so switching back keeps what you set)."""
    out = {}
    for algo, params in ALGO_PARAMS.items():
        s = {**DEFAULTS, **ALGO_DEFAULTS.get(algo, {})}
        out[algo] = {p.key: s[p.key] for p in [*COMMON, *params, *WLS_PARAMS]}
    return out


def controls(algo: str) -> list[Param]:
    return [*COMMON, *ALGO_PARAMS[algo], *WLS_PARAMS]


def fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def env_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return fmt(v)


def env_lines(algo: str, s: dict) -> list[str]:
    lines = [f"GCS_DEPTH_ALGO={algo}"]
    for p in controls(algo):
        if p.key.startswith("wls_") and not s["wls"]:
            continue
        lines.append(f"{p.env}={env_value(s[p.key])}")
    return lines


def build_matcher(algo: str, s: dict, cache: dict):
    """The matcher for these settings (base matchers are cached: ONNX sessions load slowly)."""
    kw = {p.key: s[p.key] for p in ALGO_PARAMS[algo]}
    key = (algo, s["num_disparities"], tuple(sorted(kw.items())))
    if key not in cache:
        cache[key] = create(algo, num_disparities=s["num_disparities"], **kw)
    matcher = cache[key]
    if s["wls"]:
        matcher = WLS(matcher, s["wls_lambda"], s["wls_sigma"], s["wls_fill"])
    return matcher


## ---- capture -------------------------------------------------------------------------


def latest_burst(root: Path = TUNE_DIR) -> Path | None:
    bursts = sorted(p for p in root.glob("*") if p.is_dir() and any(p.glob("*_L.png")))
    return bursts[-1] if bursts else None


def save_burst(pairs, root: Path = TUNE_DIR) -> Path:
    out = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, pair in enumerate(pairs):
        cv.imwrite(str(out / f"{i:03d}_L.png"), pair.left.image)
        cv.imwrite(str(out / f"{i:03d}_R.png"), pair.right.image)
        meta.append(
            {
                "frame_id": pair.frame_id,
                "t_left_us": pair.left.t_capture_us,
                "t_right_us": pair.right.t_capture_us,
            }
        )
    (out / "burst.json").write_text(json.dumps({"pairs": meta}, indent=1))
    return out


def run_capture(args) -> None:
    from ..receiver import Receiver, no_display

    headless = args.headless or no_display()
    rect = Rectifier.from_file(args.calib, args.alpha) if args.calib.exists() else None
    if rect is None:
        log.warning("%s not found: previewing raw images", args.calib)
    burst: list | None = [] if headless else None  # headless: capture right away
    if headless:
        log.info("headless: capturing %d pairs, keep the rig and scene still", args.count)
    try:
        with Receiver(args.port, args.host, args.source) as rx:
            while True:
                pair = rx.get(timeout=0.1)
                if pair is not None:
                    if burst is not None and pair.complete:
                        burst.append(pair)
                        if len(burst) == args.count:
                            out = save_burst(burst)
                            log.info("saved %d pairs to %s", len(burst), out)
                            log.info("tune: uv run python -m modules.depth.tune view %s", out)
                            if headless:
                                return
                            burst = None
                    if not headless:
                        left, right = pair.left.image, pair.right.image
                        if rect is not None:
                            left, right = rect.at(left.shape[::-1]).rectify(left, right)
                        view = np.hstack([draw_rows(left), draw_rows(right)])
                        text = (
                            f"capturing {len(burst)}/{args.count}: keep still"
                            if burst is not None
                            else f"c = capture {args.count} pairs   q = quit"
                        )
                        view = cv.resize(
                            view, None, fx=args.scale, fy=args.scale, interpolation=cv.INTER_NEAREST
                        )
                        put_label(
                            view,
                            text,
                            (8, 20),
                            (0, 200, 255) if burst is not None else (255, 255, 255),
                        )
                        cv.imshow(WINDOW, view)
                if not headless:
                    key = cv.waitKey(1) & 0xFF
                    if key in QUIT_KEYS:
                        break
                    if key == ord("c") and burst is None:
                        burst = []
    except KeyboardInterrupt:
        pass
    finally:
        if not headless:
            cv.destroyAllWindows()


## ---- view ----------------------------------------------------------------------------

SIDEBAR_W = 390
PAD = 12
ROW_H = 24
FONT = cv.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.42
TRACK_X0 = PAD + 124  # slider track, sidebar coordinates
TRACK_X1 = SIDEBAR_W - PAD - 84
BG, ROW_SEL, BTN = (28, 28, 28), (58, 52, 44), (60, 60, 60)
WHITE, GREY, DIM = (235, 235, 235), (150, 150, 150), (85, 85, 85)
ACCENT, AMBER, RED = (230, 160, 60), (0, 200, 255), (80, 80, 255)
STATUS_S = 4.0  # how long a status message ("exported ...") stays up

## waitKeyEx codes of the arrow keys: macOS (Cocoa), Linux (GTK/Qt), Windows
ARROWS = {
    0xF700: "up", 0xF701: "down", 0xF702: "left", 0xF703: "right",
    0xFF52: "up", 0xFF54: "down", 0xFF51: "left", 0xFF53: "right",
    0x260000: "up", 0x280000: "down", 0x250000: "left", 0x270000: "right",
}  # fmt: skip

LABELS = {
    "frame": "frame",
    "num_disparities": "disparities",
    "block_size": "block size",
    "uniqueness": "uniqueness %",
    "lr_max_diff": "L/R max diff",
    "speckle_size": "speckle size",
    "speckle_range": "speckle range",
    "window": "census window",
    "lr_check": "L/R check",
    "wls": "WLS",
    "wls_lambda": "lambda",
    "wls_sigma": "sigma",
    "wls_fill": "fill holes",
}
HELP = {
    "frame": "Burst frame. space plays, n / b step.",
    "num_disparities": "Search range 0..N-1 px; the nearest distance that can match is f*B/(N-1).",
    "block_size": "Matching window. Bigger is smoother and loses detail.",
    "P1": "Penalty for 1 px disparity steps between neighbours.",
    "P2": "Penalty for larger jumps; must be above P1. Higher = flatter surfaces.",
    "uniqueness": "Margin the best match must beat the second best by. Higher = fewer, surer matches.",
    "lr_max_diff": "Left/right consistency tolerance in px; drops occlusions and mismatches.",
    "speckle_size": "Blank blobs smaller than this many px (0 = off).",
    "speckle_range": "Largest disparity spread inside one blob, px.",
    "window": "Census window WxH. Bigger is more robust, with blurrier edges.",
    "paths": "SGM aggregation paths; 4 is about twice as fast as 8.",
    "lr_check": "Rerun on the mirrored pair and drop inconsistent pixels (twice the time).",
    "wls": "Edge-aware smoothing of the disparity, guided by the left image.",
    "wls_lambda": "Smoothing strength.",
    "wls_sigma": "Edge sensitivity: lower stops the smoothing at fainter edges.",
    "wls_fill": "Fill holes (no match) from the neighbours instead of leaving them black.",
}
SECTIONS = {"frame": "burst", "num_disparities": "matcher", "wls": "post-filter"}


def settings_key(algo: str, s: dict) -> tuple:
    """Cache key: WLS settings only count while WLS is on."""
    items = {k: v for k, v in s.items() if s["wls"] or not k.startswith("wls_")}
    return (algo, tuple(sorted(items.items())))


def text(img, s: str, org, color=WHITE, scale: float = FONT_SCALE) -> None:
    cv.putText(img, s, (round(org[0]), round(org[1])), FONT, scale, color, 1, cv.LINE_AA)


def text_w(s: str, scale: float = FONT_SCALE) -> int:
    return cv.getTextSize(s, FONT, scale, 1)[0][0]


def wrap(s: str, width: int, scale: float = FONT_SCALE) -> list[str]:
    lines, cur = [], ""
    for word in s.split():
        t = f"{cur} {word}".strip()
        if cur and text_w(t, scale) > width:
            lines.append(cur)
            cur = word
        else:
            cur = t
    return [*lines, cur] if cur else lines


class Tuner:
    """One window: rectified left, disparity, flicker map and a pinned disparity in a 2x2
    grid, with a sidebar of clickable settings (mouse or keyboard) on the right."""

    def __init__(self, burst: Path, r: Rectification, pairs: list, scale: float):
        self.burst, self.r, self.pairs, self.scale = burst, r, pairs, scale
        self.h, self.w = pairs[0][0].shape
        self.th, self.tw = round(self.h * scale), round(self.w * scale)
        self.env = default_settings()  # .env values, to mark what changed
        self.settings = default_settings()
        self.algo = config.DEPTH_ALGO if config.DEPTH_ALGO in ALGO_PARAMS else "sgbm"
        self.frame = 0
        self.playing = False
        self.show_flicker = False
        self.pin: tuple[str, dict] | None = None  # (algo, settings) shown bottom right
        self.matchers: dict = {}
        self.cache: dict = {}  # (settings key, frame) -> (disp, ms)
        self.flicker: dict = {}  # settings key -> (std map, stats)
        self.dirty_at: float | None = time.monotonic()
        self.error = self.pin_error = ""
        self.disp: np.ndarray | None = None
        self.pin_disp: np.ndarray | None = None
        self.ms = self.pin_ms = 0.0
        self.mouse: tuple[int, int] | None = None  # image pixel last hovered
        self.sel = "num_disparities"  # keyboard-selected setting
        self.hits: list[tuple[int, int, int, int, tuple]] = []  # sidebar click regions
        self.drag: str | None = None  # setting whose slider is being dragged
        self.status: tuple[str, float] | None = None

    ## -- settings --

    @property
    def s(self) -> dict:
        return self.settings[self.algo]

    def params(self) -> list[Param]:
        n = len(self.pairs)
        frame = [Param("frame", "", list(range(n)))] if n > 1 else []
        return [*frame, *controls(self.algo)]

    def param(self, key: str) -> Param | None:
        return next((p for p in self.params() if p.key == key), None)

    def enabled(self, p: Param) -> bool:
        return self.s["wls"] or not p.key.startswith("wls_")

    def get(self, p: Param):
        return self.frame if p.key == "frame" else self.s[p.key]

    def set_index(self, p: Param, i: int) -> None:
        if not self.enabled(p):
            return
        v = p.values[max(0, min(len(p.values) - 1, i))]
        if p.key == "frame":
            if v != self.frame:
                self.frame = v
                self.changed(now=True)
        elif self.s[p.key] != v:
            self.s[p.key] = v
            self.changed()

    def step(self, p: Param, d: int) -> None:
        self.set_index(p, p.values.index(self.get(p)) + d)

    def move_sel(self, d: int) -> None:
        rows = [p for p in self.params() if self.enabled(p)]
        keys = [p.key for p in rows]
        i = keys.index(self.sel) if self.sel in keys else 0
        self.sel = keys[(i + d) % len(keys)]

    def set_algo(self, algo: str) -> None:
        if algo != self.algo:
            self.algo = algo
            if self.param(self.sel) is None:
                self.sel = "num_disparities"
            self.changed()

    def changed(self, now: bool = False) -> None:
        self.dirty_at = 0.0 if now else time.monotonic()

    def reset(self) -> None:
        self.settings = default_settings()
        self.say("reset to the .env settings")
        self.changed(now=True)

    def say(self, msg: str) -> None:
        self.status = (msg, time.monotonic())

    ## -- computing --

    def cached(self, algo: str, s: dict, i: int) -> bool:
        return (settings_key(algo, s), i) in self.cache

    def disparity(self, algo: str, s: dict, i: int) -> tuple[np.ndarray, float]:
        ck = (settings_key(algo, s), i)
        if ck not in self.cache:
            if len(self.cache) >= CACHE_MAX:
                self.cache.clear()
            matcher = build_matcher(algo, s, self.matchers)
            left, right = self.pairs[i]
            t0 = time.perf_counter()
            disp = matcher.compute(left, right)
            self.cache[ck] = (disp, (time.perf_counter() - t0) * 1000)
        return self.cache[ck]

    def compute_flicker(self) -> None:
        k = settings_key(self.algo, self.s)
        if k in self.flicker or len(self.pairs) < 2:
            return
        self.show_busy(f"flicker: matching all {len(self.pairs)} frames...")
        stack = np.stack([self.disparity(self.algo, self.s, i)[0] for i in range(len(self.pairs))])
        valid = np.isfinite(stack)
        n_valid = valid.sum(0)
        std = np.full((self.h, self.w), np.nan, np.float32)
        enough = n_valid >= max(2, len(self.pairs) // 2)  # std of 1-2 samples means little
        if enough.any():
            with np.errstate(invalid="ignore"):
                std[enough] = np.nanstd(stack[:, enough], axis=0)
        s = std[np.isfinite(std)]
        stats = {
            "median": float(np.median(s)) if s.size else float("nan"),
            "over1": float((s > 1).mean()) if s.size else float("nan"),
            "always": float(valid.all(0).mean()),  # valid in every frame
            "valid": float(valid.mean()),  # average over frames
        }
        self.flicker[k] = (std, stats)

    @staticmethod
    def attempt(fn) -> str:
        """Run fn; the error message if it fails (the tuner stays open whatever a matcher does)."""
        try:
            fn()
            return ""
        except ValueError as e:  # e.g. P1 >= P2, a learned model that isn't downloaded
            return str(e)
        except Exception as e:
            log.exception("matching failed")
            return f"{type(e).__name__}: {e}"

    def recompute(self) -> None:
        self.dirty_at = None  # before the busy redraw: changes made meanwhile count again
        slow = not self.cached(self.algo, self.s, self.frame) or (
            self.pin is not None and not self.cached(*self.pin, self.frame)
        )
        if slow:
            self.show_busy(f"matching ({self.algo})...")

        def current():
            self.disp, self.ms = self.disparity(self.algo, self.s, self.frame)

        self.disp = None
        self.error = self.attempt(current)
        self.pin_disp, self.pin_error = None, ""
        if self.pin is not None:

            def pinned():
                self.pin_disp, self.pin_ms = self.disparity(*self.pin, self.frame)

            self.pin_error = self.attempt(pinned)
        if self.show_flicker and self.disp is not None:
            self.error = self.attempt(self.compute_flicker)

    ## -- drawing --

    def tile(self, img: np.ndarray) -> np.ndarray:
        return cv.resize(img, (self.tw, self.th), interpolation=cv.INTER_NEAREST)

    def flicker_entry(self) -> tuple[np.ndarray, dict] | None:
        if not self.show_flicker:
            return None
        return self.flicker.get(settings_key(self.algo, self.s))

    def flicker_view(self) -> np.ndarray | None:
        f = self.flicker_entry()
        if f is None:
            return None
        std = f[0]
        ok = np.isfinite(std)
        scaled = np.zeros(std.shape, np.uint8)
        scaled[ok] = np.clip(std[ok] * (255 / FLICKER_MAX_PX), 0, 255).astype(np.uint8)
        view = cv.applyColorMap(scaled, cv.COLORMAP_INFERNO)
        view[~ok] = (40, 40, 40)
        return view

    def value_text(self, p: Param, v) -> str:
        if p.key == "frame":
            return f"{v + 1}/{len(self.pairs)}" + (" play" if self.playing else "")
        if self.algo == "sgbm":
            bs = self.s["block_size"]
            if p.key in ("P1", "P2") and v == 0:
                return f"auto {(8 if p.key == 'P1' else 32) * bs * bs}"
            if p.key == "num_disparities" and v % 16:
                return f"{v}>{-(-v // 16) * 16}"  # SGBM rounds up to a multiple of 16
        if (p.key == "lr_max_diff" and v < 0) or (
            p.key in ("uniqueness", "speckle_size") and v == 0
        ):
            return "off"
        return fmt(v)

    def z_m(self, d: float) -> float:
        return (
            float(depth_mm(np.array([d], np.float32), self.r.focal_px, self.r.baseline_mm)[0])
            / 1000
        )

    def view(self, busy: str = "") -> np.ndarray:
        th, tw = self.th, self.tw
        n = self.s["num_disparities"]
        blank = np.full((self.h, self.w, 3), 18, np.uint8)
        left = cv.cvtColor(self.pairs[self.frame][0], cv.COLOR_GRAY2BGR)
        disp = colorize(self.disp, n) if self.disp is not None else blank
        flick = self.flicker_view()
        ## the pinned map uses the current colour scale, so equal colours = equal distance
        pin = colorize(self.pin_disp, n) if self.pin_disp is not None else blank
        tiles = [self.tile(t) for t in (left, disp, blank if flick is None else flick, pin)]
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])

        put_label(grid, f"rectified left  {self.frame + 1}/{len(self.pairs)}", (8, 18))
        put_label(grid, f"{self.algo}  disparity 0..{n} px", (tw + 8, 18))
        if flick is not None:
            put_label(grid, f"flicker: std 0..{FLICKER_MAX_PX:g} px over the burst", (8, th + 18))
        elif len(self.pairs) > 1:
            put_label(grid, "flicker map", (8, th + 18), GREY)
            put_label(grid, "f = per-pixel std of the disparity", (8, th + th // 2), GREY)
            put_label(grid, "over the burst (matcher noise)", (8, th + th // 2 + 18), GREY)
        if self.pin is not None:
            put_label(grid, f"pinned: {self.pin[0]}", (tw + 8, th + 18), AMBER)
        else:
            put_label(grid, "pinned", (tw + 8, th + 18), GREY)
            put_label(grid, "p = pin these settings here to compare", (tw + 8, th + th // 2), GREY)
            put_label(grid, "x swaps current and pinned", (tw + 8, th + th // 2 + 18), GREY)
        for err, (ox, oy) in ((self.error, (tw, 0)), (self.pin_error, (tw, th))):
            if err and (self.disp is None if oy == 0 else self.pin_disp is None):
                for i, line in enumerate(wrap(err, tw - 16)[:6]):
                    put_label(grid, line, (ox + 8, oy + 44 + 18 * i), RED)
        if busy:
            put_label(grid, busy, (tw + 8, th - 12), AMBER)
        if self.mouse is not None:
            x, y = self.mouse
            for ox, oy in ((0, 0), (tw, 0), (0, th), (tw, th)):
                c = (round(ox + (x + 0.5) * self.scale), round(oy + (y + 0.5) * self.scale))
                cv.drawMarker(grid, c, (255, 255, 255), cv.MARKER_CROSS, 12, 1)

        panel = self.sidebar(grid.shape[0])
        hgt = max(grid.shape[0], panel.shape[0])
        grid = cv.copyMakeBorder(grid, 0, hgt - grid.shape[0], 0, 0, cv.BORDER_CONSTANT, value=BG)
        panel = cv.copyMakeBorder(
            panel, 0, hgt - panel.shape[0], 0, 0, cv.BORDER_CONSTANT, value=BG
        )
        return np.hstack([grid, panel])

    def sidebar(self, min_h: int) -> np.ndarray:
        W = SIDEBAR_W
        img = np.full((2000, W, 3), BG, np.uint8)
        hits = []
        y = 20
        text(img, self.burst.name, (PAD, y), GREY)
        y += 17
        text(
            img,
            f"{self.w}x{self.h}  f {self.r.focal_px:.0f} px  B {self.r.baseline_mm:.1f} mm",
            (PAD, y),
            GREY,
        )
        y += 12

        ## algorithm buttons (keys 1-5, tab)
        names = list(ALGO_PARAMS)
        widths = [text_w(nm) + 12 for nm in names]
        gap = (W - 2 * PAD - sum(widths)) / (len(names) - 1)
        x = float(PAD)
        for i, nm in enumerate(names):
            x0, x1 = round(x), round(x + widths[i])
            active = nm == self.algo
            cv.rectangle(img, (x0, y), (x1, y + 22), ACCENT if active else BTN, -1)
            text(img, nm, (x0 + 6, y + 15), (20, 20, 20) if active else WHITE)
            hits.append((x0, y, x1, y + 22, ("algo", nm)))
            x += widths[i] + gap
        y += 30

        ## settings
        env = self.env[self.algo]
        for p in self.params():
            if p.key in SECTIONS:
                y += 6
                text(img, SECTIONS[p.key], (PAD, y + 10), GREY, 0.38)
                cv.line(
                    img, (PAD + text_w(SECTIONS[p.key], 0.38) + 8, y + 6), (W - PAD, y + 6), DIM
                )
                y += 14
            on = self.enabled(p)
            v = self.get(p)
            i = p.values.index(v)
            n = len(p.values)
            if p.key == self.sel:
                cv.rectangle(img, (4, y), (W - 4, y + ROW_H - 2), ROW_SEL, -1)
            cy = y + ROW_H // 2 - 1
            text(img, LABELS.get(p.key, p.key), (PAD, cy + 5), WHITE if on else DIM)
            if isinstance(v, bool):  # toggle switch
                x0 = TRACK_X0
                cv.rectangle(img, (x0, cy - 7), (x0 + 30, cy + 7), ACCENT if v else BTN, -1)
                kx = x0 + (23 if v else 7)
                cv.circle(img, (kx, cy), 6, WHITE if on else DIM, -1, cv.LINE_AA)
            else:  # slider with a dot per value and a mark at the .env value
                cv.line(img, (TRACK_X0, cy), (TRACK_X1, cy), DIM if not on else BTN, 3)
                for j in range(n):
                    tx = TRACK_X0 + j * (TRACK_X1 - TRACK_X0) / max(1, n - 1)
                    cv.circle(img, (round(tx), cy), 1, GREY if on else DIM, -1)
                if p.key in env:
                    j = p.values.index(env[p.key])
                    tx = round(TRACK_X0 + j * (TRACK_X1 - TRACK_X0) / max(1, n - 1))
                    cv.line(img, (tx, cy + 5), (tx, cy + 9), GREY, 1)
                kx = round(TRACK_X0 + i * (TRACK_X1 - TRACK_X0) / max(1, n - 1))
                cv.circle(img, (kx, cy), 6, ACCENT if on else DIM, -1, cv.LINE_AA)
            changed = p.key in env and env[p.key] != v
            color = DIM if not on else AMBER if changed else WHITE
            text(img, self.value_text(p, v), (TRACK_X1 + 14, cy + 5), color)
            hits.append((0, y, W, y + ROW_H, ("row", p.key)))
            y += ROW_H

        ## description of the selected setting
        y += 4
        desc = HELP.get(self.sel, "")
        if self.sel == "num_disparities":
            desc += f" Now {self.z_m(self.s['num_disparities'] - 1):.2f} m."
        for line in wrap(desc, W - 2 * PAD, 0.38):
            y += 15
            text(img, line, (PAD, y), GREY, 0.38)
        y += 10

        ## results
        y += 6
        text(img, "result", (PAD, y + 10), GREY, 0.38)
        cv.line(img, (PAD + text_w("result", 0.38) + 8, y + 6), (W - PAD, y + 6), DIM)
        y += 16
        lines: list[tuple[str, tuple]] = []
        if self.disp is not None:
            lines.append(
                (
                    f"{self.algo}: {self.ms:.0f} ms   valid {np.isfinite(self.disp).mean():.0%}",
                    WHITE,
                )
            )
        elif self.error:
            lines.append((f"{self.algo}: failed (see the disparity view)", RED))
        if self.pin_disp is not None:
            valid = np.isfinite(self.pin_disp).mean()
            lines.append((f"pinned {self.pin[0]}: {self.pin_ms:.0f} ms   valid {valid:.0%}", AMBER))
            diff = self.diff_text(self.pin)
            if diff:
                for line in wrap(f"  pinned differs: {diff}", W - 2 * PAD - 8):
                    lines.append((line, GREY))
        f = self.flicker_entry()
        if f is not None:
            st = f[1]
            lines.append(
                (f"flicker median {st['median']:.2f} px   {st['over1']:.0%} over 1 px", WHITE)
            )
            lines.append(
                (f"valid in every frame {st['always']:.0%} (avg {st['valid']:.0%})", WHITE)
            )
        elif len(self.pairs) > 1:
            lines.append(("flicker off (f)", GREY))
        if self.mouse is not None:
            lines.append((self.hover_text(), AMBER))
        for line, color in lines:
            y += 17
            text(img, line, (PAD, y), color)
        y += 14

        ## colour bar: disparity px and distance m
        y += 8
        text(img, "colour: disparity px (top), distance m (bottom)", (PAD, y), GREY, 0.36)
        y += 8
        n = self.s["num_disparities"]
        x0, x1 = PAD + 4, W - PAD - 4
        grad = np.linspace(0, 255, x1 - x0).astype(np.uint8)[None, :].repeat(10, 0)
        img[y : y + 10, x0:x1] = cv.applyColorMap(grad, cv.COLORMAP_TURBO)
        for d in np.linspace(0, n, 5):
            tx = round(x0 + d / n * (x1 - x0 - 1))
            cv.line(img, (tx, y + 10), (tx, y + 14), GREY)
            for k, label in enumerate((f"{d:g}", "far" if d == 0 else f"{self.z_m(d):.2f}")):
                lw = text_w(label, 0.36)
                lx = min(max(tx - lw // 2, PAD), W - PAD - lw)
                text(img, label, (lx, y + 27 + 13 * k), GREY, 0.36)
        y += 46

        if self.status is not None and time.monotonic() - self.status[1] < STATUS_S:
            for line in wrap(self.status[0], W - 2 * PAD):
                y += 17
                text(img, line, (PAD, y), AMBER)

        ## keys, at the bottom
        keys = [
            "up/down (j/k) setting   left/right (h/l) value",
            "click or drag a slider   1-5 / tab algorithm",
            "space play   n/b frame   f flicker map",
            "p pin   u unpin   x swap current/pinned",
            "e export .env   s snapshot   r reset   q quit",
        ]
        h = max(min_h, y + 16 * len(keys) + 20)
        for i, line in enumerate(keys):
            text(img, line, (PAD, h - 10 - 16 * (len(keys) - 1 - i)), GREY, 0.38)
        self.hits = hits
        return img[:h]

    def diff_text(self, other: tuple[str, dict]) -> str:
        algo, s = other
        if algo != self.algo:
            return f"algorithm {algo}"
        cur = settings_key(self.algo, self.s)[1]
        oth = settings_key(algo, s)[1]
        d = dict(oth)
        out = [f"{LABELS.get(k, k)} {fmt(v)}" for k, v in d.items() if dict(cur).get(k) != v]
        return ", ".join(out) or ""

    def hover_text(self) -> str:
        x, y = self.mouse
        out = f"({x},{y})"
        if self.disp is not None:
            d = self.disp[y, x]
            out += f" d {d:.1f} px" if np.isfinite(d) else " no match"
            if np.isfinite(d) and d > 0:
                out += f" = {self.z_m(d):.2f} m"
        f = self.flicker_entry()
        if f is not None and np.isfinite(f[0][y, x]):
            out += f"  std {f[0][y, x]:.2f}"
        if self.pin_disp is not None:
            d = self.pin_disp[y, x]
            out += f"  pin {d:.1f}" if np.isfinite(d) else "  pin -"
        return out

    def show_busy(self, msg: str) -> None:
        cv.imshow(WINDOW, self.view(busy=msg))
        cv.waitKey(1)

    ## -- input --

    def on_mouse(self, event, x, y, flags, param) -> None:
        gw = 2 * self.tw
        if self.drag is not None:
            if event == cv.EVENT_MOUSEMOVE and flags & cv.EVENT_FLAG_LBUTTON:
                self.slide(self.drag, x - gw)
                return
            if event in (cv.EVENT_LBUTTONUP, cv.EVENT_MOUSEMOVE):
                self.drag = None
        if x < gw:
            if y < 2 * self.th:
                px, py = int((x % self.tw) / self.scale), int((y % self.th) / self.scale)
                self.mouse = (min(px, self.w - 1), min(py, self.h - 1))
            return
        sx = x - gw
        hit = next((a for x0, y0, x1, y1, a in self.hits if x0 <= sx < x1 and y0 <= y < y1), None)
        if hit is None:
            return
        kind, target = hit
        if event == cv.EVENT_LBUTTONDOWN:
            if kind == "algo":
                self.set_algo(target)
                return
            p = self.param(target)
            if p is None or not self.enabled(p):
                return
            self.sel = target
            if isinstance(self.get(p), bool):
                if TRACK_X0 - 6 <= sx <= TRACK_X0 + 36:
                    self.step(p, 1 if p.values.index(self.get(p)) == 0 else -1)
            elif TRACK_X0 - 10 <= sx <= TRACK_X1 + 10:
                self.drag = target
                self.slide(target, sx)
        elif event == cv.EVENT_MOUSEWHEEL and kind == "row":
            p = self.param(target)
            if p is not None:
                self.step(p, 1 if cv.getMouseWheelDelta(flags) > 0 else -1)

    def slide(self, key: str, sx: int) -> None:
        p = self.param(key)
        if p is not None and not isinstance(self.get(p), bool):
            n = len(p.values)
            self.set_index(p, round((sx - TRACK_X0) / (TRACK_X1 - TRACK_X0) * (n - 1)))

    def on_key(self, key: int) -> bool:
        """Handle a waitKeyEx code; False to quit."""
        arrow = ARROWS.get(key)
        ch = -1 if arrow is not None else key & 0xFF
        if ch in QUIT_KEYS:
            return False
        sel = self.param(self.sel)
        if arrow in ("up", "down") or ch in (ord("k"), ord("j")):
            self.move_sel(-1 if arrow == "up" or ch == ord("k") else 1)
        elif sel is not None and (arrow in ("left", "right") or ch in (ord("h"), ord("l"))):
            self.step(sel, -1 if arrow == "left" or ch == ord("h") else 1)
        elif ord("1") <= ch < ord("1") + len(ALGO_PARAMS):
            self.set_algo(list(ALGO_PARAMS)[ch - ord("1")])
        elif ch == 9:  # tab
            names = list(ALGO_PARAMS)
            self.set_algo(names[(names.index(self.algo) + 1) % len(names)])
        elif ch == ord(" "):
            self.playing = not self.playing and len(self.pairs) > 1
        elif ch in (ord("n"), ord("b")) and len(self.pairs) > 1:
            self.frame = (self.frame + (1 if ch == ord("n") else -1)) % len(self.pairs)
            self.changed(now=True)
        elif ch == ord("f"):
            self.show_flicker = not self.show_flicker
            self.changed(now=True)
        elif ch == ord("p"):
            self.pin = (self.algo, dict(self.s))
            self.say(f"pinned {self.algo}: change settings to compare against it")
            self.changed(now=True)
        elif ch == ord("u"):
            self.pin = self.pin_disp = None
            self.pin_error = ""
        elif ch == ord("x") and self.pin is not None:
            current = (self.algo, dict(self.s))
            algo, s = self.pin
            self.settings[algo] = dict(s)
            self.set_algo(algo)
            self.pin = current
            self.changed(now=True)
        elif ch == ord("e"):
            self.export()
        elif ch == ord("s"):
            self.snapshot()
        elif ch == ord("r"):
            self.reset()
        return True

    ## -- actions --

    def export(self) -> None:
        ## The sliders allow combinations the matchers refuse (e.g. P1 >= P2, also when P1 or
        ## P2 is 0 = auto from the block size); written to .env they would stop every depth
        ## command at startup, so check them the way those commands will.
        try:
            build_matcher(self.algo, self.s, self.matchers)
        except ValueError as e:
            log.warning("not exported, %s rejects these settings: %s", self.algo, e)
            self.say(f"not exported: {e}")
            return
        lines = env_lines(self.algo, self.s)
        path = self.burst / f"tuned-{datetime.now().strftime('%H%M%S')}.env"
        path.write_text("\n".join(lines) + "\n")
        log.info("settings for .env (also in %s):\n%s", path, "\n".join(lines))
        self.say(f"exported to {path.name} (and logged)")

    def snapshot(self) -> None:
        path = self.burst / f"snap-{self.algo}-{datetime.now().strftime('%H%M%S')}.png"
        cv.imwrite(str(path), self.view())
        log.info("wrote %s", path)
        self.say(f"saved {path.name}")

    def run(self) -> None:
        cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            if self.playing:
                self.frame = (self.frame + 1) % len(self.pairs)
                self.recompute()
            elif self.dirty_at is not None and time.monotonic() - self.dirty_at > DEBOUNCE_S:
                self.recompute()
            cv.imshow(WINDOW, self.view())
            key = cv.waitKeyEx(30)
            if cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
            if key != -1 and not self.on_key(key):
                break
        cv.destroyAllWindows()


def load_burst(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    pairs = []
    for lp in sorted(path.glob("*_L.png")):
        rp = lp.with_name(lp.name.replace("_L.png", "_R.png"))
        left, right = (cv.imread(str(p), cv.IMREAD_GRAYSCALE) for p in (lp, rp))
        if left is None or right is None:
            sys.exit(f"can't read {lp} / {rp}")
        pairs.append((left, right))
    if not pairs:
        sys.exit(f"no NNN_L.png / NNN_R.png pairs in {path}")
    return pairs


def run_view(args) -> None:
    from ..receiver import no_display

    if no_display():
        sys.exit("view needs a display")
    burst = args.burst or latest_burst()
    if burst is None:
        sys.exit(f"no bursts in {TUNE_DIR}: run `python -m modules.depth.tune capture` first")
    if not args.calib.exists():
        sys.exit(f"{args.calib} not found: calibrate first")
    raw = load_burst(burst)
    r = Rectifier.from_file(args.calib, args.alpha).at(raw[0][0].shape[::-1])
    pairs = [r.rectify(left, right) for left, right in raw]
    log.info(
        "%s: %d pairs, %dx%d, f %.1f px, B %.1f mm",
        burst,
        len(pairs),
        pairs[0][0].shape[1],
        pairs[0][0].shape[0],
        r.focal_px,
        r.baseline_mm,
    )
    Tuner(burst, r, pairs, args.scale).run()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Capture a burst of stereo pairs, then tune the matcher on it by eye."
    )
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument(
        "--alpha",
        type=float,
        default=config.ALPHA,
        help="rectification crop: 0 = valid pixels only, 1 = full view",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture", help="live view; c saves a burst of raw pairs")
    cap.add_argument("--count", type=int, default=20, help="pairs per burst (default 20)")
    cap.add_argument("--headless", action="store_true", help="capture one burst at once, exit")
    cap.add_argument("--scale", type=float, default=2, help="window magnification")
    cap.add_argument("--port", type=int, default=config.PORT)
    cap.add_argument("--host", default=config.HOST)
    cap.add_argument("--source", default=config.SOURCE, help="only accept chunks from this IP")
    vw = sub.add_parser("view", help="tune matchers on a saved burst")
    vw.add_argument(
        "burst", type=Path, nargs="?", help=f"burst folder (default: newest in {TUNE_DIR})"
    )
    vw.add_argument("--scale", type=float, default=1.5, help="window magnification")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "capture":
        if args.count < 1:
            parser.error("--count must be >= 1")
        run_capture(args)
    else:
        run_view(args)


if __name__ == "__main__":
    main()
