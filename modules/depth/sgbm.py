"""OpenCV StereoSGBM: block-matching cost with semi-global smoothing. Fast and
robust; the default."""

import logging

import cv2 as cv
import numpy as np

from .. import config
from .base import StereoMatcher

log = logging.getLogger(__name__)


class SGBM(StereoMatcher):
    """cv.StereoSGBM with settings suited to small grayscale frames.

    block_size: odd matching window (3-11). Bigger is smoother and loses detail.
    P1/P2: SGM penalties; 0 = the OpenCV recommendation 8*bs^2 and 32*bs^2 for one channel.
    uniqueness: percent margin the best cost must beat the second best by (0 = off).
    lr_max_diff: left/right check tolerance in px (-1 = off).
    speckle_size/range: blank blobs smaller than size px differing by more than range px.
    full_dp: all 8 paths (MODE_HH) instead of 5; slower, a bit better.
    num_disparities is rounded up to a multiple of 16, as OpenCV requires.
    """

    name = "sgbm"

    def __init__(
        self,
        num_disparities: int = config.NUM_DISPARITIES,
        block_size: int = config.SGBM_BLOCK_SIZE,
        P1: int = config.SGBM_P1,
        P2: int = config.SGBM_P2,
        uniqueness: int = config.SGBM_UNIQUENESS,
        speckle_size: int = config.SGBM_SPECKLE_SIZE,
        speckle_range: int = config.SGBM_SPECKLE_RANGE,
        lr_max_diff: int = config.SGBM_LR_MAX_DIFF,
        full_dp: bool = False,
    ):
        rounded = -(-num_disparities // 16) * 16
        if rounded != num_disparities:
            log.info("SGBM: num_disparities %d rounded up to %d", num_disparities, rounded)
        if block_size < 1 or block_size % 2 == 0:
            raise ValueError(f"block_size must be odd and positive, got {block_size}")
        P1 = P1 or 8 * block_size**2
        P2 = P2 or 32 * block_size**2
        if not 0 < P1 < P2:
            raise ValueError(f"SGBM needs 0 < P1 < P2, got P1={P1} P2={P2}")
        super().__init__(rounded)
        self.block_size = block_size
        self.P1, self.P2 = P1, P2
        self.uniqueness = uniqueness
        self.full_dp = full_dp
        self._sgbm = cv.StereoSGBM_create(
            minDisparity=0,
            numDisparities=rounded,
            blockSize=block_size,
            P1=P1,
            P2=P2,
            disp12MaxDiff=lr_max_diff,
            preFilterCap=31,
            uniquenessRatio=uniqueness,
            speckleWindowSize=speckle_size,
            speckleRange=speckle_range,
            mode=cv.StereoSGBM_MODE_HH if full_dp else cv.StereoSGBM_MODE_SGBM,
        )

    def _compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        disp = (
            self._sgbm.compute(left, right).astype(np.float32) / 16
        )  # fixed point, 4 fractional bits
        disp[disp < 0] = np.nan  # invalid pixels come back as (minDisparity - 1)
        return disp
