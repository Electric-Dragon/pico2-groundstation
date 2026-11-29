"""Edge-aware disparity post-filter (weighted least squares) for any matcher.

Smooths the disparity map but lets it jump where the left image has an edge,
the way OpenCV's DisparityWLSFilter does: a fast global smoother (Min et al.
2014, an approximate WLS solve) guided by the left image is run on
disparity * confidence and on the confidence alone, and the two are divided.
Confidence is 1 for a valid match and 0 for NaN, so failed matches carry no
weight; the matchers' own uniqueness and left/right checks decide which those are.

  matcher = WLS(depth.create("sgbm"))
  disp = matcher.compute(left, right)     # same contract as any StereoMatcher

Needs cv.ximgproc (opencv-contrib-python).
"""

import cv2 as cv
import numpy as np

from .. import config
from .base import StereoMatcher


def wls_filter(
    disp: np.ndarray,
    guide: np.ndarray,
    lam: float = config.WLS_LAMBDA,
    sigma_color: float = config.WLS_SIGMA,
    fill: bool = config.WLS_FILL,
) -> np.ndarray:
    """WLS-smooth a float disparity map (NaN = no match) guided by the uint8 image it belongs to.

    Holes stay NaN unless `fill`; with `fill`, they take a value from the valid
    pixels around them (except where there are none within reach).
    """
    valid = np.isfinite(disp)
    fgs = cv.ximgproc.createFastGlobalSmootherFilter(guide, lam, sigma_color)
    num = fgs.filter(np.where(valid, disp, 0).astype(np.float32))
    den = fgs.filter(valid.astype(np.float32))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    out[~(den > 1e-3)] = np.nan  # no valid match anywhere near
    if not fill:
        out[~valid] = np.nan
    return out.astype(np.float32, copy=False)


class WLS(StereoMatcher):
    """Wraps a matcher and WLS-filters its output.

    lam: smoothing strength; bigger flattens surfaces more.
    sigma_color: left-image intensity step that counts as an edge the disparity
        may jump across. Smaller keeps depth edges sharper but also copies image
        texture into the depth.
    fill: fill holes too. Off by default: filled values are guesses, and for
        obstacle detection "unknown" is safer than a guess.
    """

    name = "wls"

    def __init__(
        self,
        matcher: StereoMatcher,
        lam: float = config.WLS_LAMBDA,
        sigma_color: float = config.WLS_SIGMA,
        fill: bool = config.WLS_FILL,
    ):
        if not hasattr(cv, "ximgproc"):
            raise ValueError(
                "WLS needs cv.ximgproc: install opencv-contrib-python, not opencv-python"
            )
        if lam <= 0 or sigma_color <= 0:
            raise ValueError(f"WLS lambda and sigma must be positive, got {lam} and {sigma_color}")
        super().__init__(matcher.num_disparities)
        self.matcher = matcher
        self.name = f"{matcher.name}+wls"
        self.lam, self.sigma_color, self.fill = lam, sigma_color, fill

    def compute(
        self,
        left: np.ndarray,
        right: np.ndarray,
        missing: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        ## Mask before filtering, so missing rows carry no weight (and stay NaN unless fill).
        return wls_filter(
            self.matcher.compute(left, right, missing), left, self.lam, self.sigma_color, self.fill
        )

    def _compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return self.compute(left, right)
