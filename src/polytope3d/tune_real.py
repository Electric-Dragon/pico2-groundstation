"""Measure real stereo depth noise on a recorded .npz folder and sweep tuning parameters.

Usage:
  # Flat wall at a tape-measured distance (e.g. 2.0 m) to measure bias & noise constant k:
  uv run python scripts/tune_real.py data/wall_2m --wall --true-dist 2.0

  # Any real scene recording to sweep outlier_std_ratio and clustering eps:
  uv run python scripts/tune_real.py data/static_desk --no-floor
"""

import argparse
from pathlib import Path

import numpy as np

from polytope3d.io import list_sequence, load_frame
from polytope3d.metrics import total_volume
from polytope3d.pipeline import PipelineConfig, run_pipeline
from polytope3d.reconstruction import depth_to_points


def _wall_stats(frames, true_dist: float | None):
    zs, residuals = [], []
    for frame in frames:
        pts = depth_to_points(frame, min_range=0.2, max_range=6.0)
        if len(pts) < 50:
            continue
        centre = pts.mean(axis=0)
        _, vecs = np.linalg.eigh((pts - centre).T @ (pts - centre))
        normal = vecs[:, 0]
        dist_to_plane = (pts - centre) @ normal
        zs.append(float(np.median(pts[:, 2])))
        residuals.append(float(np.std(dist_to_plane)))
    if not zs:
        print("No valid wall points found.")
        return
    z_med = float(np.median(zs))
    sigma_z = float(np.median(residuals))
    k_est = sigma_z / (z_med**2)
    print(f"\nWall fit ({len(zs)} frames):")
    print(f"  median Z     = {z_med:.3f} m")
    if true_dist is not None:
        print(
            f"  bias vs true = {z_med - true_dist:+.3f} m ({100 * (z_med - true_dist) / true_dist:+.1f}%)"
        )
    print(f"  plane sigma  = {sigma_z * 1000:.1f} mm  ->  estimated noise_k = {k_est:.5f} m^-1")


def _sweep_tuning(frames, remove_floor: bool):
    print("\nTuning sweep (aabb, range-normalized outliers):")
    print(f"{'std_ratio':>9} {'eps m':>7} {'obs/frame':>10} {'pts/frame':>10} {'med vol m3':>11}")
    for std_ratio in (1.0, 1.5, 2.0, 2.5):
        for eps in (0.05, 0.08, 0.12):
            cfg = PipelineConfig(
                max_range=4.0,
                remove_floor=remove_floor,
                outlier_std_ratio=std_ratio,
                outlier_range_normalized=True,
                eps=eps,
                algorithms=("aabb",),
            )
            obs_counts, pt_counts, vols = [], [], []
            for f in frames:
                res = run_pipeline(f, cfg)
                obs_counts.append(len(res.obstacles))
                pt_counts.append(res.counts.get("after_outliers", 0))
                vols.extend(
                    total_volume(o.polytopes["aabb"])
                    for o in res.obstacles
                    if "aabb" in o.polytopes
                )
            med_vol = float(np.median(vols)) if vols else float("nan")
            print(
                f"{std_ratio:9.1f} {eps:7.2f} {np.mean(obs_counts):10.1f} "
                f"{np.mean(pt_counts):10.0f} {med_vol:11.3f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path, help="folder of recorded DepthFrame .npz files")
    parser.add_argument(
        "--wall", action="store_true", help="fit a plane to estimate bias & noise_k"
    )
    parser.add_argument(
        "--true-dist", type=float, default=None, help="tape-measured wall distance (m)"
    )
    parser.add_argument("--no-floor", action="store_true", help="disable RANSAC floor removal")
    parser.add_argument("--max-frames", type=int, default=20, help="limit frames for fast sweeps")
    args = parser.parse_args()

    files = list_sequence(args.recording)[: args.max_frames]
    if not files:
        raise SystemExit(f"no .npz files found in {args.recording}")
    frames = [load_frame(p) for p in files]
    print(f"Loaded {len(frames)} frames from {args.recording}")

    if args.wall:
        _wall_stats(frames, args.true_dist)
    _sweep_tuning(frames, remove_floor=not args.no_floor)


if __name__ == "__main__":
    main()
