"""Save and load DepthFrames as compressed .npz archives for offline tuning and benchmarking."""

from pathlib import Path

import numpy as np

from polytope3d.contracts import DepthFrame, Intrinsics


def save_frame(path: str | Path, frame: DepthFrame) -> Path:
    """Save a DepthFrame (metres, float32) and all metadata to a compressed .npz file."""
    out = Path(path)
    if out.suffix != ".npz":
        out = out.with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    k = frame.intrinsics
    np.savez_compressed(
        out,
        depth=frame.depth,
        fx=np.float64(k.fx),
        fy=np.float64(k.fy),
        cx=np.float64(k.cx),
        cy=np.float64(k.cy),
        width=np.int64(k.width),
        height=np.int64(k.height),
        frame_id=np.int64(frame.frame_id),
        timestamp=np.float64(frame.timestamp),
        rig_id=np.str_(frame.rig_id),
        calibration_id=np.str_(frame.calibration_id),
    )
    return out


def load_frame(path: str | Path) -> DepthFrame:
    """Load a DepthFrame from a .npz file written by save_frame."""
    with np.load(Path(path), allow_pickle=False) as data:
        intrinsics = Intrinsics(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )
        return DepthFrame(
            depth=np.asarray(data["depth"], dtype=np.float32),
            intrinsics=intrinsics,
            frame_id=int(data["frame_id"]),
            timestamp=float(data["timestamp"]),
            rig_id=str(data["rig_id"]),
            calibration_id=str(data["calibration_id"]),
        )


def list_sequence(directory: str | Path) -> list[Path]:
    """Return all .npz frame files in `directory`, sorted by filename."""
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"recording folder not found: {folder}")
    return sorted(folder.glob("*.npz"))
