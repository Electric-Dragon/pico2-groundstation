"""Settings, with defaults here, overridable from a .env file in the repo root
or from real environment variables (e.g. docker-compose `env_file:`).

Precedence: command-line flag > environment variable > .env > default.
An empty value (e.g. `GCS_MAGIC=`) means "use the default".
See .env.example for every setting.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

## Doesn't override variables already set in the environment.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _get(name: str, default, cast=str):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError as e:
        raise SystemExit(f"bad value {name}={raw!r} (from environment or .env): {e}")


def _int(raw: str) -> int:
    return int(raw, 0)  # accepts 0x5053 as well as 20563


def _bool(raw: str) -> bool:
    v = raw.lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError("expected true/false")


## ---- firmware / wire protocol ----
PORT: int = _get("GCS_PORT", 5005, _int)
MAGIC: int | None = _get("GCS_MAGIC", None, _int)  # None skips the check
VERSION: int | None = _get("GCS_VERSION", None, _int)  # None skips the check
CAM_LEFT: int = _get("GCS_CAM_LEFT", 0, _int)
CAM_RIGHT: int = _get("GCS_CAM_RIGHT", 1, _int)

## ---- network ----
HOST: str = _get("GCS_HOST", "0.0.0.0")
SOURCE: str | None = _get("GCS_SOURCE", None)  # Pico IP; None accepts any sender
RCVBUF: int = _get("GCS_RCVBUF", 4 << 20, _int)

## ---- frame assembly ----
FRAME_TIMEOUT_S: float = _get("GCS_FRAME_TIMEOUT_S", 0.5, float)
MAX_SKEW_US: int = _get("GCS_MAX_SKEW_US", 1000, _int)
## use a frame with up to this % of its rows lost (filled by interpolation, masked in depth); 0 = off
MAX_MISSING_PCT: float = _get("GCS_MAX_MISSING_PCT", 5.0, float)

## ---- calibration / rectification ----
DATA_DIR: Path = _get("GCS_DATA_DIR", Path("data"), Path)
PATTERN: str = _get("GCS_PATTERN", "8x5")
SQUARE_MM: float | None = _get("GCS_SQUARE_MM", None, float)
ALPHA: float = _get("GCS_ALPHA", 0.0, float)
FIX_K3: bool = _get("GCS_FIX_K3", False, _bool)  # hold distortion k3 at 0 in `calibrate solve`
## `calibrate solve` drops pairs whose error is above this many times the median; 0 = keep all
CALIB_REJECT: float = _get("GCS_CALIB_REJECT", 2.0, float)
## warn when the baseline points more than this far off the image x axis (cameras not level)
CALIB_MAX_TILT_DEG: float = _get("GCS_CALIB_MAX_TILT_DEG", 5.0, float)

## ---- depth (stereo matching) ----
DEPTH_ALGO: str = _get("GCS_DEPTH_ALGO", "sgbm")  # sgbm | census-sgm | elas | hitnet | crestereo
NUM_DISPARITIES: int = _get("GCS_NUM_DISPARITIES", 64, _int)  # search range 0..N-1 px
SGBM_BLOCK_SIZE: int = _get("GCS_SGBM_BLOCK_SIZE", 5, _int)
## SGBM penalties, 0 = OpenCV's recommendation from the block size (8*bs^2, 32*bs^2)
SGBM_P1: int = _get("GCS_SGBM_P1", 0, _int)
SGBM_P2: int = _get("GCS_SGBM_P2", 0, _int)
SGBM_UNIQUENESS: int = _get("GCS_SGBM_UNIQUENESS", 10, _int)  # percent, 0 = off
SGBM_LR_MAX_DIFF: int = _get("GCS_SGBM_LR_MAX_DIFF", 1, _int)  # px, -1 = off
SGBM_SPECKLE_SIZE: int = _get("GCS_SGBM_SPECKLE_SIZE", 100, _int)  # px, 0 = off
SGBM_SPECKLE_RANGE: int = _get("GCS_SGBM_SPECKLE_RANGE", 2, _int)  # px
CENSUS_WINDOW: str = _get("GCS_CENSUS_WINDOW", "9x7")
SGM_P1: int = _get("GCS_SGM_P1", 10, _int)
SGM_P2: int = _get("GCS_SGM_P2", 120, _int)
SGM_PATHS: int = _get("GCS_SGM_PATHS", 8, _int)
SGM_UNIQUENESS: float = _get("GCS_SGM_UNIQUENESS", 5.0, float)  # percent, 0 = off
SGM_LR_MAX_DIFF: float = _get("GCS_SGM_LR_MAX_DIFF", 1.0, float)  # px, -1 = off
SGM_SPECKLE_SIZE: int = _get("GCS_SGM_SPECKLE_SIZE", 100, _int)  # px, 0 = off
SGM_SPECKLE_RANGE: float = _get("GCS_SGM_SPECKLE_RANGE", 2.0, float)  # px
## WLS post-filter (modules/depth/wls.py), off unless GCS_WLS or --wls
WLS: bool = _get("GCS_WLS", False, _bool)
WLS_LAMBDA: float = _get("GCS_WLS_LAMBDA", 8000.0, float)  # smoothing strength
WLS_SIGMA: float = _get("GCS_WLS_SIGMA", 1.5, float)  # image edge sensitivity
WLS_FILL: bool = _get("GCS_WLS_FILL", False, _bool)  # also fill holes (guesses)
## learned matchers (modules/depth/learned.py); `python -m modules.depth.models` downloads these
HITNET_MODEL: Path = _get("GCS_HITNET_MODEL", DATA_DIR / "models" / "hitnet_eth3d_240x320.onnx", Path)
CRESTEREO_MODEL: Path = _get(
    "GCS_CRESTEREO_MODEL", DATA_DIR / "models" / "crestereo_iter2_240x320.onnx", Path
)
ONNX_PROVIDER: str = _get("GCS_ONNX_PROVIDER", "")  # cpu | coreml; empty = the faster per model
NN_LR_CHECK: bool = _get("GCS_NN_LR_CHECK", False, _bool)  # blank left/right mismatches (2x time)

if CAM_LEFT == CAM_RIGHT:
    raise SystemExit(f"GCS_CAM_LEFT and GCS_CAM_RIGHT are both {CAM_LEFT}")

## ---- obstacles (polytope3d on live depth, `modules.depth --obstacles`) ----
OBSTACLE_ALGO: str = _get(
    "GCS_OBSTACLE_ALGO", "aabb"
)  # aabb|obb|kdop14|kdop26|hull|hull_simple|split_obb|vhacd
OBSTACLE_MAX_RANGE: float = _get(
    "GCS_OBSTACLE_MAX_RANGE", 4.0, float
)  # metres; stereo error grows with Z²
## drop pixels whose disparity differs from a neighbour's by more than this (px), 0 = off
OBSTACLE_EDGE_PX: float = _get("GCS_OBSTACLE_EDGE_PX", 2.0, float)
## inflate each polytope by margin + depth error at its median Z (disp_err px of disparity), capped
OBSTACLE_MARGIN: float = _get("GCS_OBSTACLE_MARGIN", 0.05, float)  # metres
OBSTACLE_DISP_ERR: float = _get("GCS_OBSTACLE_DISP_ERR", 0.5, float)  # px; 0 = constant margin
OBSTACLE_MAX_MARGIN: float = _get("GCS_OBSTACLE_MAX_MARGIN", 0.5, float)  # metres
## remove a fitted floor plane (ground robot); off for a drone, where the ground is an obstacle
OBSTACLE_FLOOR: bool = _get("GCS_OBSTACLE_FLOOR", False, _bool)
## use every Nth depth pixel in each direction for the point cloud (speed), 1 = all
OBSTACLE_STRIDE: int = _get("GCS_OBSTACLE_STRIDE", 2, _int)
## live: run the obstacle stage at most this often (it is skipped on frames in between)
OBSTACLE_HZ: float = _get("GCS_OBSTACLE_HZ", 10.0, float)
## live tracking: report an obstacle once seen in N of the last M runs, keep it HOLD runs.
## Off by default: there is no pose, so it adds latency and holds obstacles where they were.
OBSTACLE_CONFIRM: str = _get("GCS_OBSTACLE_CONFIRM", "1/1")  # 1/1 = off
OBSTACLE_HOLD: int = _get("GCS_OBSTACLE_HOLD", 0, _int)  # runs
OBSTACLE_GATE: float = _get("GCS_OBSTACLE_GATE", 0.3, float)  # metres, + 2x depth error
## too-close alarm: a polytope (margin included) within this of the camera, 0 = off
OBSTACLE_TOO_CLOSE: float = _get("GCS_OBSTACLE_TOO_CLOSE", 1.0, float)  # metres
OBSTACLE_BODY_RADIUS: float = _get("GCS_OBSTACLE_BODY_RADIUS", 0.0, float)  # metres, vehicle size
## dev views, each turns on the obstacle stage: bird's-eye panel (works headless), Open3D window
OBSTACLE_TOP_DOWN: bool = _get("GCS_OBSTACLE_TOP_DOWN", False, _bool)
OBSTACLE_3D: bool = _get("GCS_OBSTACLE_3D", False, _bool)  # needs a display; skipped headless
## window sizes: the top-down view gets its own square window (px) when there's a display
OBSTACLE_TOP_DOWN_PX: int = _get("GCS_OBSTACLE_TOP_DOWN_PX", 640, _int)
OBSTACLE_3D_SIZE: str = _get("GCS_OBSTACLE_3D_SIZE", "1280x800")  # WxH
