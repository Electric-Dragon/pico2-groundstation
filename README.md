# pico groundstation

Ground station for the Pico 2 W and Arducam HM01B0 stereo vision system.

The Pico captures from two hardware-synced HM01B0 cameras and streams raw 8-bit
grayscale frames over UDP, split into row chunks. This repo is the receiving end.
It rebuilds the frames, pairs left and right, calibrates the stereo rig,
rectifies the pairs and computes disparity/depth with a choice of stereo matchers.
A separate package, `polytope3d`, turns a depth image into obstacle polytopes
(bounding shapes) for planning; `modules/obstacles.py` feeds it the live depth.
`uv run main.py` opens everything in one browser cockpit (`modules/ui.py`): 3D view,
top-down map, camera, disparity and every matcher and obstacle setting, live.

```
Pico 2 W ──UDP chunks──▶ receiver ─▶ assembler ─▶ StereoPair ─▶ rectify ─▶ depth (sgbm | census-sgm | elas | hitnet | crestereo)
                                                      │                                   │ --obstacles
                                                      │                     obstacles ─▶ polytope3d ─▶ polytopes
                                                      └─▶ calibrate capture ─▶ data/calib/*.png
                                                            calibrate solve ─▶ data/calib.npz
```

## Structure

```
modules/
  config.py      settings with defaults, overridable from .env / environment
  protocol.py    chunk header format (chunk_hdr_t) parsing and validation
  assembler.py   chunks → full frames → left/right pairs by frame_id
  receiver.py    UDP socket + background thread, hands out the latest pair
  calibrate.py   capture board views from the live stream; solve the calibration
  rectify.py     builds rectification maps from calib.npz and applies them
  depth/         stereo matching: rectified pair → disparity (→ depth)
    base.py        StereoMatcher interface; __init__.py has the registry, create()
    sgbm.py        OpenCV StereoSGBM (default)
    census_sgm.py  census cost + semi-global matching (numpy)
    elas.py        ELAS: support points + triangulated prior (numpy port of libelas)
    learned.py     HITNet and CREStereo (pretrained ONNX models, onnxruntime)
    models.py      downloads their models to data/models/
    common.py      shared cost-volume helpers (WTA, left/right check, speckles)
    wls.py         optional edge-aware WLS post-filter, wraps any matcher (--wls)
    cli.py         live OpenCV viewer, also behind main.py --headless / --legacy
    tune.py        capture a still burst, then tune matcher settings on it by eye
  obstacles.py   disparity → DepthFrame (metres, rectified intrinsics) → polytope3d; drawing
  ui.py          browser cockpit served on http://127.0.0.1:8080 (behind main.py)
main.py          entry point: the cockpit; --headless / --legacy run python -m modules.depth
src/polytope3d/  depth image → point cloud → floor removal → clusters → polytopes
  contracts.py     Intrinsics, DepthFrame (float32 metres), Plane
  polytope.py      Polytope (H-representation A x <= b), DegenerateGeometry
  reconstruction.py  depth → 3D points (camera frame: X right, Y down, Z forward)
  preprocessing.py   voxel downsample, outlier removal, floor plane fit
  clustering.py      Euclidean / DBSCAN obstacle clustering
  algos/             fitters: aabb, obb, kdop14, kdop26, hull, hull_simple;
                     multi-part: split_obb, vhacd (concave decomposition)
  pipeline.py        run_pipeline(frame, PipelineConfig) with per-stage timings
  safety.py          too-close check: exact distance from a point/sphere to each polytope
  iris.py            IRIS-style convex free-space region around a seed, avoiding obstacles
  wire.py            binary packet (CRC32) for sending polytopes to the Pico / a planner
  io.py              DepthFrame .npz save/load (recordings, --record)
  viewer.py          Open3D geometry helpers for scripts/view3d.py
  benchmark.py       sequence evaluation: timings, quality, temporal jitter, CSV/JSON
  metrics.py, synthetic.py, scenes.py  volume/gap/containment metrics; synthetic scenes
scripts/         demo.py, compare_algos.py, benchmark.py (see below); view3d.py forwards to main.py
tests/           pytest suite for polytope3d
data/            runtime output: calibration images, calib.npz, snapshots (gitignored)
.env.example     every setting with its default
Dockerfile, docker-compose.yml
```

### Wire format

Each UDP datagram is a 24-byte packed little-endian header followed by
`row_count * width` pixel bytes:

```c
typedef struct __attribute__((packed)) {
    uint16_t magic;        uint8_t  version;   uint8_t cam_id;
    uint32_t frame_id;     uint64_t t_capture_us;
    uint16_t width, height, row_start, row_count;
} chunk_hdr_t;
```

A frame that lost at most `GCS_MAX_MISSING_PCT` (default 5) % of its rows is
still used: once chunks of the camera's next frame arrive, the missing rows are
interpolated from the rows around them, and the depth stage marks every
disparity that depends on them as unknown (NaN). Frames missing more are dropped
after a timeout. `calibrate capture` uses complete frames only; set
`GCS_MAX_MISSING_PCT=0` for that everywhere. Left and right are paired by `frame_id`, and a
pair is rejected if its two `t_capture_us` values differ by more than
`GCS_MAX_SKEW_US`. The firmware should record `t_capture_us` at the start of the
frame (VSYNC).

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env    # optional: uncomment and edit the settings you need
```

### Configuration

Every setting has a default in `modules/config.py` and can be overridden with a
`GCS_*` variable in `.env`. The most important ones must match the firmware:

| Variable | Default | |
|---|---|---|
| `GCS_PORT` | `5005` | UDP port the Pico sends to |
| `GCS_MAGIC` / `GCS_VERSION` | unset (not checked) | header magic/version, hex allowed (`0x5053`) |
| `GCS_CAM_LEFT` / `GCS_CAM_RIGHT` | `0` / `1` | which `cam_id` is which camera |
| `GCS_SOURCE` | unset (any) | only accept packets from this IP |
| `GCS_MAX_MISSING_PCT` | `5` | still use a frame that lost up to this % of its rows (0 = complete only) |
| `GCS_PATTERN` | `8x5` | calibration board inner corners |
| `GCS_SQUARE_MM` | unset | measured board square size |
| `GCS_DEPTH_ALGO` | `sgbm` | stereo matcher: `sgbm`, `census-sgm`, `elas`, `hitnet` or `crestereo` |
| `GCS_NUM_DISPARITIES` | `64` | disparity search range in px |
| `GCS_WLS` | `false` | WLS post-filter on the disparity (`--wls`) |

See `.env.example` for the rest (receive buffer, timeouts, data folder,
rectification crop, per-algorithm matcher settings). Precedence: command-line flag > environment variable >
`.env` > default.

## Running (natively, e.g. on a Mac)

Get the IP address for the Pico system through: `ipconfig getifaddr en0`

Run from the repo root. `calibrate.py` and `rectify.py` can also be run as files,
e.g. `uv run modules/calibrate.py ...`.

**1. Check the link.** Logs pairs/s and drop counters every second.
`--show` opens a left | right preview.

```bash
uv run python -m modules.receiver --show
uv run python -m modules.receiver --port 5006 --source 192.168.1.42   # override .env for one run
```

Every command that listens to the Pico (`receiver`, `calibrate capture`, `rectify`,
`modules.depth`, `depth.tune capture`) takes `--port` (`GCS_PORT`), `--host` (address to bind,
`GCS_HOST`, default `0.0.0.0` = all interfaces) and `--source` (only accept chunks from
this IP, `GCS_SOURCE`). The cockpit (`main.py`) takes `--port` only and uses `GCS_HOST` /
`GCS_SOURCE` from `.env`. Each command's `--help` lists the rest.

`incomplete` counts frames lost to dropped chunks, `partial` counts frames used
anyway with up to `GCS_MAX_MISSING_PCT` % of their rows filled in
(`filled_rows`), `unpaired` counts frames whose partner never arrived, and `skewed` counts pairs with a left/right timing
mismatch (a sync problem). The `link:` line gives chunks/s and, for frames
that went incomplete in that interval, the share of their rows that never
arrived: a low % means a few chunks lost per frame, a high % means the link
dropped out. The live depth view (`modules.depth`) logs the same line every 5 s and
shows fps bottom-left, or `no frames for N s` in red while the stream is stalled.

**2. Capture calibration images.** A preview window shows the detected corners
and where earlier saves had the board. Keys: `space` saves, `a` toggles
auto-capture, `q` quits. Pairs go to `data/calib/`.

```bash
uv run python -m modules.calibrate capture
uv run python -m modules.calibrate capture --scale 3            # bigger preview window
uv run python -m modules.calibrate capture --images data/calib2 # save to another folder
uv run python -m modules.calibrate capture --headless --target 30   # auto-capture, stop at 30
```

**3. Solve the calibration.** Writes `data/calib.npz` and `data/rectify_check.png`.

```bash
uv run python -m modules.calibrate solve --square-mm 30   # or set GCS_SQUARE_MM
uv run python -m modules.calibrate solve --show           # also show rectify_check.png in a window
uv run python -m modules.calibrate solve --images data/calib2 --output data/calib2.npz
```

`--pattern` (default `8x5`, `GCS_PATTERN`) and `--images` (default `data/calib/`) work
for both subcommands. A calibration written elsewhere is used with `--calib PATH` on
`rectify`, `modules.depth`, `main.py` and `depth.tune`.

Pairs whose reprojection error is more than `--reject` (`GCS_CALIB_REJECT`, default 2)
times the median are dropped and the solve is repeated; the log lists them so they can
be deleted or recaptured (`--reject 0` keeps every pair). Usual causes are a bent paper
board and a board that moved between the two exposures. The log also gives the right
camera's offset from the left, and warns when the baseline is more than
`--max-tilt-deg` (`GCS_CALIB_MAX_TILT_DEG`, 5°) off the image x axis: the lenses aren't
level, or the solve is poorly constrained. Rectification rotates the images by about
that angle, which zooms the rectified view in (the log shows the zoom).

If the distortion fit goes wild (a large `k3`, odd focal lengths or baseline), add
`--fix-k3` (or `GCS_FIX_K3=true`) to hold the r⁶ distortion term at 0.

**4. View the rectified stream.** With `--pattern`, a board held in view shows the
live row mismatch, which is a quick way to check the calibration still holds.

```bash
uv run python -m modules.rectify --pattern 8x5
```

**5. Cockpit.** `main.py` serves a local web page (http://127.0.0.1:8080, opened
in the browser; no internet needed) with the whole pipeline in one window. See
[The cockpit](#the-cockpit-mainpy) below.

```bash
uv run main.py                                  # live Pico stream
uv run main.py --depth-algo elas --algo hull_simple --wls
```

**6. Depth (OpenCV viewer).** `python -m modules.depth` is the plain live depth view:
the rectified left image next to the colour-coded disparity (warm = near, black = no
match), the matching time and the distance at the centre. `--algo` picks the matcher
(default `sgbm`, or `GCS_DEPTH_ALGO`). `uv run main.py --legacy ...` and
`uv run main.py --headless ...` run the same viewer.

```bash
uv run python -m modules.depth
uv run python -m modules.depth --algo census-sgm
uv run python -m modules.depth --algo elas --num-disparities 48

# learned matchers: download their models once (~50 s; 3 MB + 22 MB kept in data/models/)
uv run python -m modules.depth.models
uv run python -m modules.depth.models hitnet          # just one
uv run python -m modules.depth.models --force         # download again (e.g. a corrupt file)
uv run python -m modules.depth --algo hitnet
uv run python -m modules.depth --algo crestereo

# once on a saved pair, e.g. a calibration capture (rectified with data/calib.npz,
# or pass --rectified); writes data/disparity.png
uv run python -m modules.depth --algo elas --images data/calib/0000_L.png data/calib/0000_R.png

# edge-aware WLS post-filter (any --algo): removes outliers and smooths surfaces
uv run python -m modules.depth --wls
uv run python -m modules.depth --wls --wls-fill   # also fill holes (guesses; off by default)
```

| `--algo` | Speed (320×320, 48 disparities, M-series Mac) | Notes |
|---|---|---|
| `sgbm` | ~10 ms | OpenCV; the most robust on low-contrast images |
| `census-sgm` | ~250 ms | numpy; census cost tolerates gain/exposure differences between the cameras |
| `hitnet` | ~140 ms (CPU) | learned (HITNet, ETH3D model, grayscale input); dense and smooth, needs `modules.depth.models` |
| `crestereo` | ~155 ms (CoreML) | learned (CREStereo, 2 iterations); the most accurate on the calibration board, ~600 ms on the CPU (e.g. Docker) |
| `elas` | ~140 ms | numpy; fills low-texture areas from a planar prior, then libelas's gap interpolation and adaptive mean filter. Cleanest with `--wls` |

All of them return float32 disparity in pixels with NaN for no match.
`modules.depth.depth_mm(disp, rect.focal_px, rect.baseline_mm)` turns that into
distance, and `cv2.reprojectImageTo3D(disp, rect.Q)` into a point cloud.
`--wls` (`modules/depth/wls.py`) wraps the matcher in a weighted-least-squares
filter guided by the left image, as OpenCV's `DisparityWLSFilter` does, but NaN
pixels carry no weight so it works on every matcher. About +2 ms. `--wls-lambda`
(default 8000) sets the smoothing strength, `--wls-sigma` (default 1.5) the image
intensity step treated as an edge the disparity may jump across. Holes stay NaN
unless `--wls-fill`. It needs `cv2.ximgproc`, hence `opencv-contrib-python`.
`hitnet` and `crestereo` (`modules/depth/learned.py`) run pretrained networks
from [PINTO_model_zoo](https://github.com/PINTO0309/PINTO_model_zoo) (Apache-2.0)
with onnxruntime, at the HM01B0's 240×320 (other frame sizes are resized to it).
They give a disparity for every pixel, filling blank walls and the left strip from
what scenes usually look like, and can see closer than `--num-disparities` (which
only sets their colour scale). `GCS_NN_LR_CHECK=true` runs the model again on the
mirrored pair and blanks pixels where the two disagree: about 30% of the board
calibration images went blank, the large errors halved, and it takes twice as long.
`GCS_ONNX_PROVIDER` picks `cpu` or `coreml`; the default is the faster of the two
for each model.

New algorithms go in `modules/depth/<name>.py` as a `StereoMatcher` subclass,
registered in `ALGORITHMS` in `modules/depth/__init__.py`.

### The cockpit (`main.py`)

```bash
uv run main.py                                   # live Pico UDP stream
uv run main.py --scene stress                    # synthetic scene (simple | stress), no camera
uv run main.py --recording data/run01            # replay recorded DepthFrame .npz files
uv run main.py --images data/calib/0000_L.png data/calib/0000_R.png   # one stereo pair
uv run main.py --record data/run02               # live, recording from the start
uv run main.py --depth-algo hitnet --algo vhacd --max-range 3 --too-close 1.5 --no-floor
```

The page shows an interactive 3D view (drag to orbit, scroll to zoom, shift-drag to
pan, double-click to reset) with the point cloud, polytopes and too-close lines, the
top-down map, the rectified left image with polytope outlines, the colour depth /
disparity map and the raw left | right pair. The sidebar has every matcher setting
(per algorithm, as in `depth.tune`, plus WLS) and every obstacle setting
(polytope fitter, clustering, floor and outliers, stereo margin, tracker, safety);
changes apply immediately (a combination the stage rejects, such as a max margin below
the margin, isn't applied and shows in the status line). The obstacle settings are
those of `modules.obstacles.ObstacleStage`, the same stage `--obstacles` runs, so both
views find the same obstacles. Buttons: **Pause**, **Record** (DepthFrame `.npz` to
`--record` or `data/rec_<time>/`), **Prev / Next** (recordings), **Print .env**
(prints the current settings as `.env` lines to the terminal) and **Pico Link Log**
(the receiver's pairs/s and drop counters). Ctrl+C in the terminal stops it.

Flags: `--depth-algo` (matcher, `GCS_DEPTH_ALGO`), `--algo` (polytope fitter,
`GCS_OBSTACLE_ALGO`), `--wls` / `--no-wls`, `--floor` / `--no-floor` (synthetic
scenes always remove the floor), `--max-range`, `--too-close`, `--calib`, `--port`,
`--record DIR`, `--seed` (scene noise). Note that `--algo` here is the fitter, not
the matcher as in `modules.depth`.

### Tuning the matcher by eye

`modules.depth.tune` tries matchers and settings on a fixed burst of frames, so
every setting sees the same input:

```bash
uv run python -m modules.depth.tune capture      # live view; c saves 20 raw pairs to data/tune/<time>/
uv run python -m modules.depth.tune view         # tune on the newest burst (or pass its folder)
```

Keep the rig and scene still while capturing. `view` opens one window: the
rectified left image, the disparity on a fixed colour scale (0 .. num_disparities),
the flicker map (per-pixel std of the disparity over the burst: on a static scene
that is pure matcher noise) and a pinned disparity to compare against, with a
sidebar of algorithm buttons and a slider per setting plus WLS (values shown, amber
when they differ from `.env`, a tick marks the `.env` value), a description of the
selected setting, timing, coverage and flicker numbers, and a colour bar in px and
metres. Hover a pixel for its disparity, distance and flicker. Click or drag the
sliders, or use the keys: up/down (j/k) select a setting, left/right (h/l) change it,
1-5 / tab algorithm, space play, n/b frame, f flicker map, p pin the current
settings (bottom right), u unpin, x swap current and pinned, e print the settings as
`.env` lines (also written to the burst folder as `tuned-<time>.env`), s snapshot,
r reset to the `.env` settings, q quit. Only settings with a `GCS_*` variable are
offered, so everything you find can go in `.env`; ELAS's parameters are constructor defaults.
`capture --headless --count N` saves one burst and exits (Docker).

### Calibration tips

- Print a chessboard with **9×6 squares** (8×5 inner corners), mount it on
  something rigid and flat, and **measure** the squares after printing.
- Mount the cameras rigidly and fix the lens focus *before* calibrating. Moving
  either afterwards means recalibrating.
- Capture 20–40 views: tilted, at different distances, and covering the
  edges and corners of each camera's image.
- Good results: RMS reprojection error below about 0.5 px, a baseline that matches the
  rig, and a rectified row mismatch well under 1 px. `solve` names
  outlier images to delete.
- A lower streaming resolution doesn't need recalibration. `rectify` rescales the
  calibration automatically. Cropping or windowing the sensor does.

## Obstacle polytopes (polytope3d)

`polytope3d.pipeline.run_pipeline(DepthFrame(depth_m, Intrinsics(...)))` takes a
float32 depth image in **metres** (note `modules.depth.depth_mm` returns mm), fits
the floor, clusters what's left and fits each cluster with the algorithms in
`PipelineConfig.algorithms`. Its settings are placeholders until tuned on real data.

On the live stream, `--obstacles` converts each disparity map to a `DepthFrame`
(`modules/obstacles.py`, intrinsics from the rectified `P1`), runs the pipeline
with one fitter and outlines each obstacle on the left image, labelled with the
distance to its nearest point. Polytopes are coloured by distance with the
disparity view's colour map: dark red at the camera, through orange, yellow and
green, to blue at `--max-range` (each part of a multi-part fit by its own
nearest point). Polytopes (safety margin included) within `--too-close` m of the
camera are drawn thicker, with a red `TOO CLOSE` line, and
a warning is logged when that starts (and an info line when it clears). Headless,
it logs the obstacle count, distances and too-close state.

```bash
uv run python -m modules.depth --obstacles                # aabb boxes, depth up to 4 m
uv run python -m modules.depth --obstacles --obstacle-algo hull_simple --max-range 3
uv run python -m modules.depth --obstacles --images data/calib/0000_L.png data/calib/0000_R.png

# development views (each implies --obstacles)
uv run python -m modules.depth --top-down     # + bird's-eye view (own window; panel in snapshots)
uv run python -m modules.depth --3d           # + Open3D window with the point cloud (needs a display)
uv run python -m modules.depth --3d --top-down --obstacle-algo vhacd

# save every frame's depth as a DepthFrame .npz, for offline tuning / benchmarking
uv run python -m modules.depth --record data/run01
uv run main.py --headless --obstacles         # headless obstacle log (Docker / SSH)
```

The cockpit (`uv run main.py`) shows all of these views at once in the browser; the
OpenCV viewer is the lighter alternative and the one that runs headless.

`--obstacle-algo` takes any fitter in `polytope3d.algos`: the single-polytope
`aabb`, `obb`, `kdop14`, `kdop26`, `hull`, `hull_simple`, or the multi-part
`split_obb` and `vhacd`. `vhacd` (V-HACD-style) measures each cluster's concavity
on a voxel grid and, if it's concave, cuts it at the plane (searched along the
PCA axes) that minimizes the parts' total hull volume, then fits each part with a
simplified hull. It suits L-shaped or hollow obstacles that one hull would
over-cover.

`--top-down` shows the obstacles seen from above (X right, Z forward, camera at
the bottom), with a ring per metre, the field of view, the `--too-close`
distance as a dashed red arc, each obstacle's points and its polytopes filled,
all in the same distance colours (scale on the right). Too-close polytopes get a
thicker outline and a white line from the camera to their nearest point. With a display it opens in its own square window
(`--top-down-px`, default 640); in `--headless` and `--images` snapshots it's a
third panel at image height. `--3d` opens an Open3D window (`--3d-size`, default
1280x800) next to the 2D one, updated each time the obstacle stage runs: the scene's point cloud in
grey (up to `--max-range`), each obstacle's points and polytope wireframes in the
distance colours, and a white line from the camera to each too-close polytope. Drag to rotate, scroll to zoom. `q` or Esc in any window (depth, top-down or
3D), or closing any of them, ends the program.
With `--images` it stays open until closed. It needs a display, so not in
Docker; use `--top-down` there. To have them on every run, set
`GCS_OBSTACLE_TOP_DOWN=true` / `GCS_OBSTACLE_3D=true` in `.env`
(`--no-top-down` / `--no-3d` turn them off for one run). `GCS_OBSTACLE_3D` is
skipped with a warning when there's no display; `--3d` on the command line is an
error then.

Around the generic pipeline, `modules/obstacles.py` adds filters for how stereo
depth behaves (error grows with Z², point spacing grows with Z, edges smear):

| Stage | What it does | Flag / setting (default) |
|---|---|---|
| Flying pixels | Before building points, drops pixels whose disparity jumps by more than N px from a neighbour. These sit between an object and its background and would join or stretch clusters. | `--edge-px` / `GCS_OBSTACLE_EDGE_PX` (2, 0 = off) |
| Outliers | Outlier statistics are normalized by range (`PipelineConfig.outlier_range_normalized`), so sparse far surfaces aren't removed as noise. | always on for live depth |
| Margin | Each polytope grows by a base margin plus the depth error for `--disp-err` px of disparity error at its median distance (ΔZ = Z²·Δd / f·B), capped. | `--obstacle-margin` (0.05 m), `--disp-err` (0.5 px), `GCS_OBSTACLE_MAX_MARGIN` (0.5 m) |
| Floor | Off by default. The rig is for a drone: the floor may be out of view, RANSAC would then remove another plane (e.g. a wall), and the ground is an obstacle too. `--floor` turns it on for a ground robot. | `--floor` / `GCS_OBSTACLE_FLOOR` (false) |
| Stride | The point cloud uses every Nth depth pixel each way (intrinsics scaled to match), N² fewer points. | `--stride` / `GCS_OBSTACLE_STRIDE` (2) |
| Rate | Live: the obstacle stage runs at most N times per second, on the newest pair, and warns below 1 Hz. The target is 1-10 Hz. | `--obstacle-hz` / `GCS_OBSTACLE_HZ` (10) |
| Too close | Exact distance from a sphere of `--body-radius` around the camera to each polytope (`polytope3d.safety`); red within `--too-close` m. If the distance solver fails it reports too close rather than clear. | `--too-close` / `GCS_OBSTACLE_TOO_CLOSE` (1.0 m, 0 = off), `--body-radius` / `GCS_OBSTACLE_BODY_RADIUS` (0) |
| Persistence | Live only, **off by default**: report an obstacle once seen in N of the last M runs, keep it for a few missed runs. With no pose it tracks in the camera frame, so it adds latency and holds obstacles where they used to be. Only for a slow or hovering rig. | `--obstacle-confirm` (1/1 = off), `--obstacle-hold` (0), `GCS_OBSTACLE_GATE` (0.3 m) |

The obstacle stage takes about 60 ms per frame at stride 2 on an M-series Mac
(about 230 ms at stride 1), so 10 Hz has headroom. Polytopes are in the rectified
left-camera frame (X right, Y down, Z forward). The `DepthFrame` they come from
holds the pair's `frame_id` and capture time; a consumer that has pose data should
use that time, not the time the result arrives.

`GCS_OBSTACLE_ALGO` and `GCS_OBSTACLE_MAX_RANGE` set the defaults. With `--floor`,
floor fitting assumes the camera is roughly level (Y down); without it, or when no
floor is found, everything in range counts as an obstacle.

Other parts of `polytope3d` for consumers of the polytopes:

- `safety.check_too_close(polytopes, threshold, origin=..., body_radius=...)`:
  exact Euclidean distance from a sphere (default: the camera origin) to each
  convex polytope, nearest hits first, with a cheap half-space bound to skip
  far ones.
- `iris.inflate_free_space(seed, obstacles, bounds_lo, bounds_hi)`: grows a
  convex obstacle-free polytope around `seed` (e.g. the drone's position) inside
  a workspace box, IRIS-style (separating planes, then the largest inscribed
  ball), as a free-space region for a planner.
- `wire.encode_packet(polytopes, frame_id=, t_capture_us=, too_close=)` /
  `decode_packet()`: versioned little-endian packet with CRC32 (magic `0x5033`).
  Fixed-direction fitters (`aabb`, `kdop14`, `kdop26`) send only the plane
  offsets (24 B for a box); others send each plane's normal and offset. Offsets
  are rounded up to float32, so a polytope never shrinks in transit.
- `io.save_frame()` / `load_frame()` / `list_sequence()`: DepthFrame `.npz`
  files, as written by `--record` and the cockpit's Record button.

The scripts use synthetic scenes (`polytope3d.scenes`: `simple`, `stress`) or a
recorded `.npz` folder, and save figures to `scratch/` (gitignored):

```bash
uv run python scripts/demo.py --method hull_simple
uv run python scripts/compare_algos.py --points 20000 --repeats 10

# timings, quality metrics and frame-to-frame jitter per fitter; CSV/JSON + plots
uv run python scripts/benchmark.py --scene stress --frames 10
uv run python scripts/benchmark.py --scene stress --sweep   # + noise/dropout sweep
uv run python scripts/benchmark.py --recording data/run01 --no-floor --range-norm

# interactive 3D view of a scene or recording: the cockpit
uv run main.py --scene stress --too-close 3.0
uv run main.py --recording data/run01 --no-floor
```

`scripts/view3d.py` is deprecated: it prints a note and runs `main.py` with the same
arguments, so use `main.py`'s flags (`--scene`, `--recording`, `--algo`,
`--depth-algo`, `--too-close`, ...); its old `--live`, `--method` and `--threshold`
are gone.

## Tests and lint

```bash
uv run pytest                              # polytope3d tests
uvx ruff check .
uvx ruff format src tests scripts          # CI fails on unformatted files there
uvx ruff format --check src tests scripts  # what CI runs
```

CI (`.github/workflows/ci.yml`) runs `ruff check` and `ruff format --check` on
`src tests scripts`, then `pytest`, on every push and pull request to `main`.

## Running with Docker

The container is headless: no windows, and no cockpit (it serves on 127.0.0.1
inside the container). Everything else is the same. `.env` is
passed in as environment variables, and `./data` is mounted at `/app/data`, so
calibration images and results are shared with the host.

```bash
docker compose build

# link check (default command)
docker compose up

# calibration capture: auto-saves still, new board poses (stops after --target, default 40)
docker compose run --rm --service-ports gcs python -m modules.calibrate capture --headless

# solve: no network needed
docker compose run --rm gcs python -m modules.calibrate solve

# rectified stream: logs, and rewrites data/rectified.png every 5 s
docker compose run --rm --service-ports gcs python -m modules.rectify --headless --pattern 8x5

# depth: logs, and rewrites data/disparity.png every 5 s (--headless = the OpenCV viewer's CLI)
docker compose run --rm --service-ports gcs python main.py --headless --algo elas
docker compose run --rm --service-ports gcs python main.py --headless --obstacles

# tuning burst: saves 20 still pairs to data/tune/<time>/, then run `tune view` on the host
docker compose run --rm --service-ports gcs python -m modules.depth.tune capture --headless
```

Notes:
- The Pico must send to the **host's** LAN IP. The UDP port is published from
  `GCS_PORT`.
- `docker compose run` publishes ports only with `--service-ports`.
- With Docker Desktop, packets may appear to come from Docker's gateway rather
  than the Pico, so `GCS_SOURCE` may filter out everything. Leave it unset if
  nothing arrives.
- Headless capture can't show a preview. Use the logged "not yet covered" regions
  to decide where to hold the board next.
