"""Benchmark polytope3d on a synthetic scene sequence or a recorded .npz folder.

Usage:
  uv run python scripts/benchmark.py --scene stress --frames 10
  uv run python scripts/benchmark.py --recording data/run01 --no-floor --range-norm
  uv run python scripts/benchmark.py --scene simple --frames 5 --sweep
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from polytope3d.algos import ALGORITHMS, MULTI_ALGORITHMS
from polytope3d.benchmark import environment_info, evaluate_sequence, write_csv, write_json
from polytope3d.io import list_sequence, load_frame
from polytope3d.pipeline import PipelineConfig
from polytope3d.scenes import SCENES, get_scene

SCRATCH = Path(__file__).resolve().parent.parent / "scratch"
ALL_ALGOS = (*ALGORITHMS, *MULTI_ALGORITHMS)


def _print_table(algos, timings):
    print("\nStage timings (ms):")
    print(f"{'stage':16} {'frames':>6} {'median':>8} {'p95':>8} {'max':>8}")
    for t in timings:
        print(f"{t.stage:16} {t.n_frames:6d} {t.median_ms:8.2f} {t.p95_ms:8.2f} {t.max_ms:8.2f}")

    print("\nAlgorithm summary:")
    header = (
        f"{'method':12} {'obs':>4} {'fail':>4} {'cont':>6} {'planes':>6} "
        f"{'vol/hull':>8} {'gap m':>7} {'bytes':>7} {'med ms':>7} {'jitter mm':>9}"
    )
    print(header)
    for a in algos:
        print(
            f"{a.method:12} {a.n_obstacles:4d} {a.n_failures:4d} {a.min_containment:6.3f} "
            f"{a.mean_planes:6.1f} {a.mean_vol_ratio_to_hull:8.3f} {a.mean_gap_m:7.4f} "
            f"{a.mean_bytes:7.0f} {a.median_fit_ms:7.2f} {a.mean_centre_jitter_m * 1000:9.2f}"
        )


def _plot_summary(algos, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for a in algos:
        if np.isfinite(a.mean_planes) and np.isfinite(a.mean_vol_ratio_to_hull):
            ax1.scatter(a.mean_planes, a.mean_vol_ratio_to_hull)
            ax1.annotate(a.method, (a.mean_planes, a.mean_vol_ratio_to_hull), fontsize=8)
        if np.isfinite(a.median_fit_ms) and np.isfinite(a.mean_centre_jitter_m):
            ax2.scatter(a.median_fit_ms, a.mean_centre_jitter_m * 1000)
            ax2.annotate(a.method, (a.median_fit_ms, a.mean_centre_jitter_m * 1000), fontsize=8)
    ax1.set_xscale("log")
    ax1.set_xlabel("mean total planes")
    ax1.set_ylabel("mean volume / hull volume")
    ax1.set_title("Quality vs complexity")
    ax2.set_xlabel("median fit time (ms / frame)")
    ax2.set_ylabel("mean centre jitter (mm)")
    ax2.set_title("Speed vs temporal stability")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_noise_sweep(scene, config, n_frames: int, out_dir: Path):
    rows = []
    for noise_k in (0.0, 0.001, 0.002, 0.004):
        for dropout in (0.0, 0.05, 0.15):
            varied = replace(scene, noise_k=noise_k, dropout=dropout)
            frames = [varied.render(seed=s) for s in range(1, n_frames + 1)]
            algos, _ = evaluate_sequence(frames, config)
            for a in algos:
                rows.append(replace(a, method=f"{a.method}|k={noise_k}|drop={dropout}"))
    write_csv(out_dir / "sweep.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--scene", default="simple", choices=sorted(SCENES))
    src.add_argument("--recording", type=Path, help="folder of recorded DepthFrame .npz files")
    parser.add_argument("--frames", type=int, default=10, help="frames to render (synthetic mode)")
    parser.add_argument("--no-floor", action="store_true", help="disable RANSAC floor removal")
    parser.add_argument("--range-norm", action="store_true", help="range-normalized outlier filter")
    parser.add_argument(
        "--sweep", action="store_true", help="also run noise/dropout sweep (synthetic)"
    )
    parser.add_argument("--out", type=Path, default=SCRATCH / "benchmark")
    args = parser.parse_args()

    if args.recording is not None:
        files = list_sequence(args.recording)
        if not files:
            raise SystemExit(f"no .npz files found in {args.recording}")
        frames = [load_frame(p) for p in files]
        config = PipelineConfig(
            remove_floor=not args.no_floor,
            outlier_range_normalized=args.range_norm,
            algorithms=ALL_ALGOS,
        )
        source_meta = {"recording": str(args.recording), "n_frames": len(frames)}
    else:
        scene = get_scene(args.scene)
        frames = [scene.render(seed=s) for s in range(1, args.frames + 1)]
        config = PipelineConfig(
            **scene.pipeline,
            remove_floor=not args.no_floor,
            outlier_range_normalized=args.range_norm,
            algorithms=ALL_ALGOS,
        )
        source_meta = {"scene": scene.name, "n_frames": len(frames)}

    algos, timings = evaluate_sequence(frames, config)
    _print_table(algos, timings)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "results.csv", algos)
    write_csv(args.out / "timings.csv", timings)
    write_json(args.out / "env.json", {**environment_info(), "source": source_meta})
    _plot_summary(algos, args.out / "pareto_jitter.png")
    if args.sweep and args.recording is None:
        _run_noise_sweep(scene, config, min(args.frames, 3), args.out)
    print(f"\nSaved benchmark outputs to {args.out}")


if __name__ == "__main__":
    main()
