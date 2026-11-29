import numpy as np
import pytest

from polytope3d.contracts import DepthFrame, Intrinsics
from polytope3d.io import list_sequence, load_frame, save_frame


def sample_frame(frame_id=7):
    k = Intrinsics(fx=300.0, fy=305.0, cx=160.0, cy=120.0, width=8, height=6)
    depth = np.full((6, 8), 2.5, dtype=np.float32)
    depth[0, 0] = np.nan
    return DepthFrame(
        depth=depth,
        intrinsics=k,
        frame_id=frame_id,
        timestamp=12.345,
        rig_id="pico-stereo",
        calibration_id="calib_v1",
    )


def test_round_trip_preserves_depth_nans_and_metadata(tmp_path):
    original = sample_frame()
    saved = save_frame(tmp_path / "frame_0007", original)
    assert saved.suffix == ".npz" and saved.exists()

    loaded = load_frame(saved)
    assert loaded.depth.dtype == np.float32
    np.testing.assert_array_equal(loaded.depth, original.depth)
    assert loaded.intrinsics == original.intrinsics
    assert loaded.frame_id == 7
    assert loaded.timestamp == pytest.approx(12.345)
    assert loaded.rig_id == "pico-stereo"
    assert loaded.calibration_id == "calib_v1"


def test_list_sequence_sorts_frames_and_rejects_missing_dir(tmp_path):
    save_frame(tmp_path / "000010.npz", sample_frame(10))
    save_frame(tmp_path / "000002.npz", sample_frame(2))
    (tmp_path / "notes.txt").write_text("ignore me")

    files = list_sequence(tmp_path)
    assert [f.name for f in files] == ["000002.npz", "000010.npz"]
    assert [load_frame(f).frame_id for f in files] == [2, 10]

    with pytest.raises(FileNotFoundError):
        list_sequence(tmp_path / "does_not_exist")
