"""The interface every stereo matcher implements."""

from abc import ABC, abstractmethod
from typing import ClassVar

import cv2 as cv
import numpy as np

from .. import config


class StereoMatcher(ABC):
    """Turns a rectified left/right pair into a disparity map for the left image.

    compute() returns float32 (H, W) disparities in pixels, with NaN where no
    reliable match was found. A left pixel at x matches the right pixel at x - d.
    Disparities searched are 0 .. num_disparities - 1.

    missing: optional (left, right) bool masks of rectified pixels that were never
    received (interpolated rows of a partial frame). Every disparity whose match
    involves one of them is set to NaN.
    """

    name: ClassVar[str]

    def __init__(self, num_disparities: int = config.NUM_DISPARITIES):
        if num_disparities < 2:
            raise ValueError(f"num_disparities must be at least 2, got {num_disparities}")
        self.num_disparities = num_disparities

    def compute(
        self,
        left: np.ndarray,
        right: np.ndarray,
        missing: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        if left.shape != right.shape or left.ndim != 2:
            raise ValueError(
                f"need two grayscale images of one size, got {left.shape} and {right.shape}"
            )
        if left.dtype != np.uint8 or right.dtype != np.uint8:
            raise ValueError(f"need uint8 images, got {left.dtype} and {right.dtype}")
        disp = self._compute(left, right)
        if missing is not None:
            disp[unmatched(*missing, self.num_disparities)] = np.nan
        return disp

    @abstractmethod
    def _compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray: ...

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({params})"


MISSING_PAD = 2  # rows around a missing one whose matching windows reach into it


def unmatched(
    miss_l: np.ndarray, miss_r: np.ndarray, num_disparities: int, pad: int = MISSING_PAD
) -> np.ndarray:
    """Left pixels whose disparity can't be trusted: missing themselves, or with a missing
    right pixel among their candidates x - d, d < num_disparities (rows grown by pad)."""
    tall = np.ones((2 * pad + 1, 1), np.uint8)
    bad = cv.dilate(miss_l.astype(np.uint8), tall)
    ## right pixel x_r is a candidate for left x_r .. x_r + D - 1
    wide = np.ones((2 * pad + 1, num_disparities), np.uint8)
    bad |= cv.dilate(miss_r.astype(np.uint8), wide, anchor=(num_disparities - 1, pad))
    return bad.astype(bool)
