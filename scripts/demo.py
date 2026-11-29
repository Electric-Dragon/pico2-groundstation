"""Run the full pipeline on a synthetic scene and show the result.

Usage: uv run python scripts/demo.py [--scene simple|stress] [--method hull_simple] [--seed 1]
The picture is saved to scratch/demo.png in the project folder.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from polytope3d.algos import ALGORITHMS, MULTI_ALGORITHMS
from polytope3d.metrics import containment_rate, gap_stats, total_volume
from polytope3d.pipeline import DEFAULT_ALGORITHMS, PipelineConfig, run_pipeline
from polytope3d.scenes import SCENES, get_scene

SCRATCH = Path(__file__).resolve().parent.parent / "scratch"

ALL_ALGOS = (*ALGORITHMS, *MULTI_ALGORITHMS)


def draw_polytope(ax, poly, color):
    """Draw polytope edges in the (X, Z, -Y) view used for the scatter plot."""
    v = poly.vertices()
    for tri in ConvexHull(v).simplices:
        loop = np.r_[tri, tri[0]]
        ax.plot(v[loop, 0], v[loop, 2], -v[loop, 1], color=color, linewidth=0.6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="simple", choices=sorted(SCENES))
    parser.add_argument("--method", default="hull_simple")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--method", default="hull_simple", choices=ALL_ALGOS)
    args = parser.parse_args()

    scene = get_scene(args.scene)
    frame = scene.render(seed=args.seed)
    algorithms = (*DEFAULT_ALGORITHMS, "split_obb")
    config = PipelineConfig(**scene.pipeline, algorithms=algorithms)
    config = PipelineConfig(**scene.pipeline, algorithms=ALL_ALGOS)
    result = run_pipeline(frame, config)

    print(f"scene '{scene.name}': {scene.description}")
    print(f"{len(scene.objects)} shapes in the scene, {len(result.obstacles)} obstacles found")
    print("counts:", result.counts)
    print("warnings:", result.warnings or "none")
    print("timings (ms):", {name: round(ms, 1) for name, ms in result.timings_ms.items()})
    for obstacle in result.obstacles:
        print(f"\nobstacle {obstacle.id}: {len(obstacle.points)} points")
        for name, parts in obstacle.polytopes.items():
            gap = gap_stats(parts[0], obstacle.points)["mean"] if len(parts) == 1 else float("nan")
            print(
                f"  {name:12} parts {len(parts):2d}  planes {sum(p.n_planes for p in parts):4d}  "
                f"volume {total_volume(parts):.3f} m3  mean gap {gap:.3f} m  "
                f"contained {containment_rate(parts, obstacle.points):.3f}"
            )
        for name, reason in obstacle.failures.items():
            print(f"  {name:12} FAILED: {reason}")

    fig = plt.figure(figsize=(13, 5.5))
    ax1 = fig.add_subplot(1, 2, 1)
    shown = np.where(frame.depth <= config.max_range, frame.depth, np.nan)
    im = ax1.imshow(shown, vmin=0, vmax=config.max_range)
    fig.colorbar(im, ax=ax1, label="depth (m)")
    ax1.set_title(f"Depth image, scene '{scene.name}'")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    colors = plt.cm.tab10(np.arange(10))
    for obstacle in result.obstacles:
        color = colors[obstacle.id % 10]
        pts = obstacle.points
        ax2.scatter(pts[::5, 0], pts[::5, 2], -pts[::5, 1], s=1, color=color)
        for poly in obstacle.polytopes.get(args.method, []):
            draw_polytope(ax2, poly, color)
    if result.obstacles:
        allpts = np.vstack([o.points for o in result.obstacles])
        span = allpts.max(axis=0) - allpts.min(axis=0)
        ax2.set_box_aspect((span[0], span[2], span[1]))
    ax2.set_xlabel("X right (m)")
    ax2.set_ylabel("Z forward (m)")
    ax2.set_zlabel("height (-Y, m)")
    ax2.set_title(f"Obstacles and '{args.method}' polytopes")
    plt.tight_layout()
    SCRATCH.mkdir(exist_ok=True)
    plt.savefig(SCRATCH / "demo.png", dpi=150)


if __name__ == "__main__":
    main()
