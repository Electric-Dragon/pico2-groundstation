"""Benchmark and evaluation harness: timings, quality metrics, temporal jitter, and CSV export."""

import csv
import json
import platform
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy

from polytope3d.metrics import (
    containment_rate,
    estimated_bytes,
    frame_to_frame,
    gap_stats,
    total_volume,
)
from polytope3d.pipeline import PipelineConfig, run_pipeline


@dataclass(frozen=True)
class AlgoSummary:
    """Aggregated quality, complexity, speed, and stability metrics for one algorithm."""

    method: str
    n_obstacles: int
    n_failures: int
    min_containment: float
    mean_parts: float
    mean_planes: float
    mean_bytes: float
    mean_vol_ratio_to_hull: float
    mean_gap_m: float
    median_fit_ms: float
    p95_fit_ms: float
    mean_centre_jitter_m: float
    p95_centre_jitter_m: float
    mean_vol_jitter: float


@dataclass(frozen=True)
class StageTiming:
    stage: str
    n_frames: int
    median_ms: float
    p95_ms: float
    max_ms: float


def environment_info() -> dict:
    """Record machine and library versions so every benchmark run is reproducible."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _match_obstacles(prev_obstacles, curr_obstacles, max_shift_m: float):
    """Greedy nearest-centre matching between consecutive frames (median point centre)."""
    if not prev_obstacles or not curr_obstacles:
        return []
    prev_c = [np.median(o.points, axis=0) for o in prev_obstacles]
    curr_c = [np.median(o.points, axis=0) for o in curr_obstacles]
    pairs = []
    for i, cp in enumerate(prev_c):
        for j, cc in enumerate(curr_c):
            d = float(np.linalg.norm(cc - cp))
            if d <= max_shift_m:
                pairs.append((d, i, j))
    used_prev, used_curr, matched = set(), set(), []
    for _, i, j in sorted(pairs):
        if i in used_prev or j in used_curr:
            continue
        used_prev.add(i)
        used_curr.add(j)
        matched.append((prev_obstacles[i], curr_obstacles[j]))
    return matched


def _mean_or_nan(values):
    return float(np.mean(values)) if values else float("nan")


def _pct_or_nan(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def evaluate_sequence(
    frames,
    config: PipelineConfig | None = None,
    match_gate_m: float = 0.3,
) -> tuple[list[AlgoSummary], list[StageTiming]]:
    """Run the pipeline on a sequence of DepthFrames and aggregate quality, timing, and jitter.

    Works identically on recorded .npz sequences and synthetic multi-seed sequences.
    """
    config = config or PipelineConfig()
    stage_times: dict[str, list[float]] = defaultdict(list)
    fit_times: dict[str, list[float]] = defaultdict(list)
    stats = {
        name: {
            "n_obs": 0,
            "n_fail": 0,
            "contain": [],
            "parts": [],
            "planes": [],
            "bytes": [],
            "vol_ratio": [],
            "gap": [],
            "shift": [],
            "vol_jitter": [],
        }
        for name in config.algorithms
    }

    prev_result = None
    for frame in frames:
        result = run_pipeline(frame, config)
        for stage, ms in result.timings_ms.items():
            if stage.startswith("fit_"):
                fit_times[stage[4:]].append(ms)
            else:
                stage_times[stage].append(ms)

        for obs in result.obstacles:
            hull_parts = obs.polytopes.get("hull")
            hull_vol = total_volume(hull_parts) if hull_parts else None
            for name in config.algorithms:
                s = stats[name]
                if name in obs.failures:
                    s["n_fail"] += 1
                    continue
                parts = obs.polytopes.get(name)
                if not parts:
                    continue
                s["n_obs"] += 1
                s["contain"].append(containment_rate(parts, obs.points))
                s["parts"].append(len(parts))
                s["planes"].append(sum(p.n_planes for p in parts))
                s["bytes"].append(estimated_bytes(parts))
                if hull_vol and hull_vol > 0:
                    s["vol_ratio"].append(total_volume(parts) / hull_vol)
                if len(parts) == 1:
                    s["gap"].append(gap_stats(parts[0], obs.points)["mean"])

        if prev_result is not None:
            for prev_obs, curr_obs in _match_obstacles(
                prev_result.obstacles, result.obstacles, match_gate_m
            ):
                for name in config.algorithms:
                    prev_parts = prev_obs.polytopes.get(name)
                    curr_parts = curr_obs.polytopes.get(name)
                    if prev_parts and curr_parts and len(prev_parts) == 1 and len(curr_parts) == 1:
                        jitter = frame_to_frame(prev_parts[0], curr_parts[0])
                        stats[name]["shift"].append(jitter["centre_shift"])
                        stats[name]["vol_jitter"].append(abs(jitter["volume_ratio"] - 1.0))

        prev_result = result

    algo_rows = []
    for name in config.algorithms:
        s = stats[name]
        times = fit_times[name]
        algo_rows.append(
            AlgoSummary(
                method=name,
                n_obstacles=s["n_obs"],
                n_failures=s["n_fail"],
                min_containment=min(s["contain"]) if s["contain"] else float("nan"),
                mean_parts=_mean_or_nan(s["parts"]),
                mean_planes=_mean_or_nan(s["planes"]),
                mean_bytes=_mean_or_nan(s["bytes"]),
                mean_vol_ratio_to_hull=_mean_or_nan(s["vol_ratio"]),
                mean_gap_m=_mean_or_nan(s["gap"]),
                median_fit_ms=_pct_or_nan(times, 50),
                p95_fit_ms=_pct_or_nan(times, 95),
                mean_centre_jitter_m=_mean_or_nan(s["shift"]),
                p95_centre_jitter_m=_pct_or_nan(s["shift"], 95),
                mean_vol_jitter=_mean_or_nan(s["vol_jitter"]),
            )
        )

    timing_rows = [
        StageTiming(
            stage=stage,
            n_frames=len(vals),
            median_ms=float(np.median(vals)),
            p95_ms=float(np.percentile(vals, 95)),
            max_ms=float(np.max(vals)),
        )
        for stage, vals in stage_times.items()
    ]
    return algo_rows, timing_rows


def write_csv(path: str | Path, rows) -> Path:
    """Write a list of dataclasses to a CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("")
        return out
    dicts = [asdict(r) for r in rows]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dicts[0].keys()))
        writer.writeheader()
        writer.writerows(dicts)
    return out


def write_json(path: str | Path, payload: dict) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out
