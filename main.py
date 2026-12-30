"""Unified entry point for pico2-groundstation + polytope3d.

  uv run main.py                                    # live Pico UDP stream in 1-window 3D cockpit
  uv run main.py --scene stress                     # synthetic scene in 1-window 3D cockpit
  uv run main.py --recording data/run01             # replay .npz recording in 1-window 3D cockpit
  uv run main.py --images left.png right.png        # single stereo image pair in 1-window 3D cockpit
  uv run main.py --headless --obstacles             # headless CLI (Docker / SSH)
"""

import argparse
from pathlib import Path
import sys

from polytope3d.algos import ALL_ALGORITHMS
from polytope3d.scenes import SCENES

from modules import config
from modules.depth import ALGORITHMS as DEPTH_ALGOS
from modules.rectify import DEFAULT_CALIB


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--headless" in raw or "--legacy" in raw:
        from modules.depth.cli import main as cli_main

        cli_main([a for a in raw if a != "--legacy"])
        return

    parser = argparse.ArgumentParser(description="pico2-groundstation unified 3D cockpit.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--scene", choices=sorted(SCENES), help="open a synthetic scene (no camera)")
    src.add_argument("--recording", type=Path, help="replay a folder of recorded DepthFrame .npz")
    src.add_argument("--images", nargs=2, type=Path, metavar=("LEFT", "RIGHT"), help="one pair")
    parser.add_argument("--algo", choices=ALL_ALGORITHMS, default=config.OBSTACLE_ALGO)
    parser.add_argument("--depth-algo", choices=list(DEPTH_ALGOS), default=config.DEPTH_ALGO)
    parser.add_argument("--wls", action=argparse.BooleanOptionalAction, default=config.WLS)
    parser.add_argument("--floor", action=argparse.BooleanOptionalAction, default=config.OBSTACLE_FLOOR)
    parser.add_argument("--max-range", type=float, default=config.OBSTACLE_MAX_RANGE)
    parser.add_argument("--too-close", type=float, default=config.OBSTACLE_TOO_CLOSE)
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--record", type=Path, default=None, help="start recording .npz to DIR")
    parser.add_argument("--seed", type=int, default=1, help="synthetic scene noise seed")
    parser.add_argument(
        "--drone-dest",
        default=None,
        help="UDP destination HOST:PORT to stream binary polytope packets (e.g. 192.168.4.1:5006)",
    )    
    args = parser.parse_args(raw)

    from modules.obstacles import ObstacleStage
    from modules.ui import LiveParams, run_ui

    drone_dest = None
    if args.drone_dest:
        h, p = args.drone_dest.rsplit(":", 1)
        drone_dest = (h, int(p))


    mode = (
        "scene"
        if args.scene
        else "recording"
        if args.recording
        else "images"
        if args.images
        else "live"
    )
    params = LiveParams(depth_algo=args.depth_algo, wls=args.wls)
    try:
        stage = ObstacleStage(
            algo=args.algo,
            max_range=args.max_range,
            too_close=args.too_close,
            floor=args.floor if mode != "scene" else True,
        )
    except ValueError as e:
        parser.error(str(e))
    run_ui(
        mode=mode,
        params=params,
        stage=stage,
        scene_name=args.scene or "stress",
        seed=args.seed,
        recording_dir=args.recording,
        images=tuple(args.images) if args.images else None,
        calib_path=args.calib,
        port=args.port,
        record_dir=args.record,
        drone_dest=drone_dest,
    )


if __name__ == "__main__":
    main()
