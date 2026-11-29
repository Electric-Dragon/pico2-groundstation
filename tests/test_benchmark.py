import csv

from polytope3d.benchmark import environment_info, evaluate_sequence, write_csv
from polytope3d.contracts import Intrinsics
from polytope3d.pipeline import PipelineConfig
from polytope3d.synthetic import Box, render_depth

K = Intrinsics(fx=300.0, fy=300.0, cx=160.0, cy=120.0, width=320, height=240)
BOXES = (Box((-0.5, 0.5, 2.0), (0.5, 1.0, 3.0)), Box((1.0, 0.6, 3.5), (1.6, 1.0, 4.0)))


def test_evaluate_sequence_identical_frames_have_zero_jitter():
    frame = render_depth(K, 1.0, BOXES, noise_k=0.0, seed=0)
    algos, timings = evaluate_sequence([frame, frame], PipelineConfig(algorithms=("aabb", "hull")))
    by_name = {a.method: a for a in algos}
    assert by_name["aabb"].n_obstacles == 4
    assert by_name["aabb"].n_failures == 0
    assert by_name["aabb"].min_containment == 1.0
    assert by_name["aabb"].mean_centre_jitter_m < 1e-6
    assert by_name["aabb"].mean_vol_jitter < 1e-6
    assert abs(by_name["hull"].mean_vol_ratio_to_hull - 1.0) < 1e-6
    assert any(t.stage == "reconstruct" and t.n_frames == 2 for t in timings)


def test_noisy_sequence_has_positive_jitter():
    frames = [render_depth(K, 1.0, BOXES, noise_k=0.002, seed=s) for s in (1, 2, 3)]
    cfg = PipelineConfig(floor_threshold_per_z2=0.006, eps=0.08, algorithms=("aabb", "obb", "hull"))
    algos, _ = evaluate_sequence(frames, cfg)
    by_name = {a.method: a for a in algos}
    assert by_name["aabb"].mean_centre_jitter_m > 0.0
    assert by_name["aabb"].min_containment == 1.0


def test_write_csv_and_env_info(tmp_path):
    frame = render_depth(K, 1.0, BOXES)
    algos, _ = evaluate_sequence([frame], PipelineConfig(algorithms=("aabb",)))
    out = write_csv(tmp_path / "results.csv", algos)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["method"] == "aabb"
    info = environment_info()
    assert "python" in info and "numpy" in info and "scipy" in info
