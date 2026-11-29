"""ELAS, Efficient LArge-scale Stereo (Geiger, Roser & Urtasun, ACCV 2010), in numpy.

ELAS first finds a sparse set of confident "support" matches, triangulates
them, and uses the resulting piecewise-planar surface as a prior for dense
matching. That keeps low-texture areas (common on the HM01B0) close to their
surroundings instead of letting them match noise. Steps, following libelas:
  1. descriptor per pixel: 16 Sobel responses from a 5x5 neighbourhood;
     matching cost = L1 distance between descriptors
  2. support points on a coarse grid: unique, textured, left/right-consistent
     matches; isolated ones are dropped, and image corners are added
  3. Delaunay triangulation of the support points; one disparity plane per triangle
  4. dense matching: each pixel picks the d minimising
     cost(d) + prior(|d - plane(x, y)|), over disparities near the plane plus
     the support disparities seen in its grid cell
  5. the same for the right image, left/right check, speckle removal
  6. post-processing: gap interpolation (short holes between similar
     disparities) and the adaptive mean filter (an edge-aware 1-D mean along
     rows then columns, weighted by how close each neighbour's intensity is to
     the centre's). Pixel-wise matching leaves a jittery, faceted surface; this
     step is what smooths it in libelas.

Differences from libelas: costs for all disparities are computed up front
(simpler in numpy, and cheap at HM01B0 resolution); redundant support-point
removal is left out; a subpixel parabola is added; support points must agree
with more neighbours, more closely (incon_threshold 2, incon_min_support 10
instead of 5 and 5: bad support points otherwise bend the prior into ±1-2 px
blobs over textureless areas); gaps between disparities
that differ by more than ipol_discon are left as holes (libelas fills them with
the farther one), and filled gaps are interpolated linearly rather than with the
mean. Other defaults are libelas's ROBOTICS setting, except mean_intensity (see ELAS).
"""

import logging

import cv2 as cv
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from .. import config
from .base import StereoMatcher
from .common import lr_check, remove_speckles, right_view, winner_takes_all

log = logging.getLogger(__name__)

## (dy, dx) taps of libelas's descriptor: 12 horizontal-gradient samples, 4 vertical.
_DU_TAPS = [
    (-2, 0),
    (-1, -2),
    (-1, 0),
    (-1, 2),
    (0, -1),
    (0, 0),
    (0, 0),
    (0, 1),
    (1, -2),
    (1, 0),
    (1, 2),
    (2, 0),
]
_DV_TAPS = [(-1, 0), (0, -1), (0, 1), (1, 0)]
_BIG = np.iinfo(np.int32).max // 4  # cost where there is no right pixel to match
_MARGIN = 2  # descriptor radius: pixels closer to the edge than this aren't matched


def descriptors(img: np.ndarray) -> np.ndarray:
    """(H, W, 16) int16 descriptor of Sobel responses, scaled to about ±128 as in libelas."""
    du = np.clip(cv.Sobel(img, cv.CV_16S, 1, 0, ksize=3) // 4, -128, 127)
    dv = np.clip(cv.Sobel(img, cv.CV_16S, 0, 1, ksize=3) // 4, -128, 127)
    H, W = img.shape
    pu = np.pad(du, _MARGIN, mode="edge")
    pv = np.pad(dv, _MARGIN, mode="edge")
    taps = [
        pu[_MARGIN + dy : _MARGIN + dy + H, _MARGIN + dx : _MARGIN + dx + W] for dy, dx in _DU_TAPS
    ]
    taps += [
        pv[_MARGIN + dy : _MARGIN + dy + H, _MARGIN + dx : _MARGIN + dx + W] for dy, dx in _DV_TAPS
    ]
    return np.stack(taps, axis=2).astype(np.int16)


def descriptor_costs(desc_l: np.ndarray, desc_r: np.ndarray, D: int) -> np.ndarray:
    """(H, W, D) int32 L1 descriptor distance; _BIG where x - d leaves the matchable area."""
    H, W, _ = desc_l.shape
    C = np.full((H, W, D), _BIG, np.int32)
    for d in range(D):
        C[:, d:, d] = np.abs(desc_l[:, d:] - desc_r[:, : W - d]).sum(axis=2, dtype=np.int32)
    ## Edge rows/columns have no full descriptor; libelas doesn't match them.
    C[_edge_mask(H, W)] = _BIG
    for d in range(D):  # right pixel x - d must also be away from the edge
        C[:, : min(W, d + _MARGIN), d] = _BIG
    return C


def _edge_mask(H: int, W: int) -> np.ndarray:
    m = np.ones((H, W), bool)
    m[_MARGIN : H - _MARGIN, _MARGIN : W - _MARGIN] = False
    return m


def _add_corners(pts: np.ndarray, W: int, H: int) -> np.ndarray:
    """Add the image corners with the disparity of the nearest support point, so
    the triangulation covers the whole image."""
    corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]])
    _, nearest = cKDTree(pts[:, :2]).query(corners)
    return np.vstack([pts, np.column_stack([corners, pts[nearest, 2]])])


MEAN_INTENSITY = 12.0
_MEAN_TAPS = range(-3, 5)  # libelas averages 8 pixels: 3 before the centre, 4 after


def interpolate_gaps(disp: np.ndarray, max_width: int, max_discon: float) -> np.ndarray:
    """Fill runs of up to max_width NaNs along each row whose two ends are valid and
    differ by at most max_discon, interpolating linearly between them."""
    H, W = disp.shape
    valid = np.isfinite(disp)
    cols = np.broadcast_to(np.arange(W), (H, W))
    prev = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    nxt = np.minimum.accumulate(np.where(valid, cols, W)[:, ::-1], axis=1)[:, ::-1]
    gap = ~valid & (prev >= 0) & (nxt < W) & (nxt - prev - 1 <= max_width)
    rows = np.broadcast_to(np.arange(H)[:, None], (H, W))
    d0 = disp[rows[gap], prev[gap]]
    d1 = disp[rows[gap], nxt[gap]]
    ok = np.abs(d1 - d0) <= max_discon
    t = (cols[gap] - prev[gap]) / (nxt[gap] - prev[gap])
    out = disp.copy()
    out[rows[gap][ok], cols[gap][ok]] = (d0 + t * (d1 - d0))[ok]
    return out


def adaptive_mean(
    disp: np.ndarray, img: np.ndarray, intensity: float = MEAN_INTENSITY
) -> np.ndarray:
    """libelas's adaptive mean: along rows, then along columns, replace each valid
    disparity by the mean of its valid neighbours weighted by max(0, 1 - |I_n - I_c| /
    intensity), so averaging stops at image edges. Holes stay holes."""
    g = img.astype(np.float32)
    out = disp
    for axis in (1, 0):
        valid = np.isfinite(out)
        d = np.where(valid, out, 0).astype(np.float32)
        num = np.zeros_like(d)
        den = np.zeros_like(d)
        for k in _MEAN_TAPS:
            gk, dk, vk = (_shift(a, k, axis) for a in (g, d, valid))
            w = np.maximum(0, 1 - np.abs(gk - g) / intensity) * vk
            num += w * dk
            den += w
        out = np.where(valid, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    return out


def _shift(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    """b[i] = a[i + k] along axis, zero (False) where i + k is outside."""
    b = np.zeros_like(a)
    n = a.shape[axis]
    src = [slice(None)] * 2
    dst = [slice(None)] * 2
    src[axis] = slice(max(k, 0), n + min(k, 0))
    dst[axis] = slice(max(-k, 0), n - max(k, 0))
    b[tuple(dst)] = a[tuple(src)]
    return b


class ELAS(StereoMatcher):
    """Parameters (libelas names):
    support_threshold  best/second-best cost ratio a support match must beat
    support_texture    minimum descriptor texture for a support point
    candidate_step     spacing of the support-point candidate grid (px)
    incon_window / incon_threshold / incon_min_support
                       a support point needs this many others within
                       incon_window grid steps whose disparity is within
                       incon_threshold of its own, or it is dropped
    grid_size          cell size (px) for collecting support disparities
    beta, gamma, sigma prior: cost(d) - log(gamma + exp(-(d - plane)^2 / 2 sigma^2)) / beta
    sradius            disparities within this of the plane are always tried
    match_texture      minimum descriptor texture for a dense match
    lr_threshold       left/right consistency tolerance (px)
    speckle_size / speckle_sim_threshold   speckle removal
    ipol_gap_width     fill row/column gaps up to this many px (0 = off) ...
    ipol_discon        ... whose two ends differ by at most this (px)
    adaptive_mean      run the adaptive mean filter
    mean_intensity     a neighbour's weight drops to 0 at this intensity difference
                       from the centre pixel (grey levels). libelas uses 4; the
                       HM01B0's sensor noise needs more, or almost nothing is averaged.
    """

    name = "elas"

    def __init__(
        self,
        num_disparities: int = config.NUM_DISPARITIES,
        support_threshold: float = 0.85,
        support_texture: int = 10,
        candidate_step: int = 5,
        incon_window: int = 5,
        incon_threshold: int = 2,
        incon_min_support: int = 10,
        grid_size: int = 20,
        beta: float = 0.02,
        gamma: float = 3,
        sigma: float = 1,
        sradius: int = 2,
        match_texture: int = 1,
        lr_threshold: float = 2,
        speckle_size: int = 200,
        speckle_sim_threshold: float = 1,
        ipol_gap_width: int = 3,
        ipol_discon: float = 3,
        adaptive_mean: bool = True,
        mean_intensity: float = MEAN_INTENSITY,
    ):
        super().__init__(num_disparities)
        self.support_threshold = support_threshold
        self.support_texture = support_texture
        self.candidate_step = candidate_step
        self.incon_window, self.incon_threshold = incon_window, incon_threshold
        self.incon_min_support = incon_min_support
        self.grid_size = grid_size
        self.beta, self.gamma, self.sigma, self.sradius = beta, gamma, sigma, sradius
        self.match_texture = match_texture
        self.lr_threshold = lr_threshold
        self.speckle_size, self.speckle_sim_threshold = speckle_size, speckle_sim_threshold
        self.ipol_gap_width, self.ipol_discon = ipol_gap_width, ipol_discon
        self.adaptive_mean, self.mean_intensity = adaptive_mean, mean_intensity
        ## Prior in cost units for |d - plane| = 0, 1, ..., sradius; zero further out.
        delta = np.arange(sradius + 1)
        self._prior = (
            (np.log(gamma) - np.log(gamma + np.exp(-(delta**2) / (2 * sigma**2)))) / beta
        ).astype(np.float32)

    def _compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        D = self.num_disparities
        desc_l, desc_r = descriptors(left), descriptors(right)
        tex_l = np.abs(desc_l).sum(axis=2, dtype=np.int32)
        tex_r = np.abs(desc_r).sum(axis=2, dtype=np.int32)
        C = descriptor_costs(desc_l, desc_r, D)
        Cr = right_view(C, _BIG)

        support = self.support_points(C, Cr, tex_l)
        if len(support) < 3:
            log.debug("ELAS: only %d support points, no disparity this frame", len(support))
            return np.full(left.shape, np.nan, np.float32)
        support_r = support.copy()
        support_r[:, 0] -= support[:, 2]  # the same points seen in the right image
        H, W = left.shape
        support, support_r = _add_corners(support, W, H), _add_corners(support_r, W, H)

        disp = self.dense(C, tex_l, support)
        disp_r = self.dense(Cr, tex_r, support_r, subpixel=False)
        disp = lr_check(disp, disp_r, self.lr_threshold)
        disp = remove_speckles(disp, self.speckle_size, self.speckle_sim_threshold)
        if self.ipol_gap_width > 0:
            disp = interpolate_gaps(disp, self.ipol_gap_width, self.ipol_discon)
            disp = interpolate_gaps(disp.T, self.ipol_gap_width, self.ipol_discon).T
        if self.adaptive_mean:
            disp = adaptive_mean(disp, left, self.mean_intensity)
        return disp

    ## ---- support points ----------------------------------------------------

    def support_points(self, C: np.ndarray, Cr: np.ndarray, tex: np.ndarray) -> np.ndarray:
        """(N, 3) int array of (x, y, d) in left-image coordinates."""
        H, W, _ = C.shape
        step = self.candidate_step
        ys = np.arange(step, H - _MARGIN, step)
        xs = np.arange(step, W - _MARGIN, step)
        d_l = self._unique_match(C[np.ix_(ys, xs)])
        d_l[tex[np.ix_(ys, xs)] < self.support_texture] = -1

        ## Match the same point from the right image back to the left.
        xr = xs[None, :] - np.maximum(d_l, 0)
        d_r = self._unique_match(Cr[ys[:, None], xr])
        d_l[(d_r < 0) | (np.abs(d_l - d_r) > self.lr_threshold)] = -1

        d_l = self._remove_inconsistent(d_l)
        gy, gx = np.nonzero(d_l >= 0)
        return np.stack([xs[gx], ys[gy], d_l[gy, gx]], axis=1)

    def _unique_match(self, costs: np.ndarray) -> np.ndarray:
        """Best d per row of costs (..., D), or -1 unless best < threshold * second best."""
        order = np.argpartition(costs, 1, axis=-1)
        best = np.take_along_axis(costs, order[..., :1], axis=-1)[..., 0]
        second = np.take_along_axis(costs, order[..., 1:2], axis=-1)[..., 0]
        ok = (best < _BIG) & (second < _BIG) & (best < self.support_threshold * second)
        return np.where(ok, order[..., 0], -1)

    def _remove_inconsistent(self, d: np.ndarray) -> np.ndarray:
        valid = d >= 0
        r = self.incon_window
        padded = np.pad(np.where(valid, d, -(10**6)), r, constant_values=-(10**6))
        count = np.zeros(d.shape, np.int32)
        h, w = d.shape
        for oy in range(2 * r + 1):
            for ox in range(2 * r + 1):
                count += np.abs(padded[oy : oy + h, ox : ox + w] - d) <= self.incon_threshold
        return np.where(valid & (count >= self.incon_min_support), d, -1)

    ## ---- dense matching ----------------------------------------------------

    def dense(
        self, C: np.ndarray, tex: np.ndarray, support: np.ndarray, subpixel: bool = True
    ) -> np.ndarray:
        H, W, D = C.shape
        plane = self._plane_prior(support, W, H)
        if plane is None:
            return np.full((H, W), np.nan, np.float32)

        ## Disparities to try: the support disparities in each grid cell...
        g = self.grid_size
        allowed = self._disparity_grid(support, W, H, D)[
            (np.arange(H) // g)[:, None], (np.arange(W) // g)[None, :]
        ]
        ## ...plus those within sradius of the plane, with the prior bonus.
        delta = np.abs(np.arange(D)[None, None, :] - np.rint(plane)[..., None])
        near = delta <= self.sradius
        E = C.astype(np.float32)
        E[near] += self._prior[delta[near].astype(np.intp)]
        E[~(allowed | near) | (C >= _BIG)] = np.inf

        disp = winner_takes_all(E, subpixel=subpixel)
        disp[(tex < self.match_texture) | np.isnan(plane)] = np.nan
        return disp

    def _plane_prior(self, support: np.ndarray, W: int, H: int) -> np.ndarray | None:
        """Disparity of the support triangle's plane at every pixel; NaN outside the hull."""
        xy = support[:, :2].astype(np.float64)
        try:
            tri = Delaunay(xy)
        except (QhullError, ValueError):
            return None
        ## Plane d = a x + b y + c through each triangle's three corners.
        A = np.concatenate([xy[tri.simplices], np.ones((*tri.simplices.shape, 1))], axis=2)
        b = support[tri.simplices, 2].astype(np.float64)
        ok = np.abs(np.linalg.det(A)) > 1e-9
        planes = np.zeros((len(A), 3))
        planes[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        planes[~ok, 2] = b[~ok].mean(axis=1)

        yy, xx = np.mgrid[0:H, 0:W]
        idx = tri.find_simplex(np.column_stack([xx.ravel(), yy.ravel()])).reshape(H, W)
        p = planes[np.maximum(idx, 0)]
        plane = (p[..., 0] * xx + p[..., 1] * yy + p[..., 2]).astype(np.float32)
        plane[idx < 0] = np.nan
        return plane

    def _disparity_grid(self, support: np.ndarray, W: int, H: int, D: int) -> np.ndarray:
        """(gh, gw, D) bool: disparities within ±1 of a support point in this cell
        or one of its 8 neighbours."""
        g = self.grid_size
        gh, gw = -(-H // g), -(-W // g)
        grid = np.zeros((gh + 2, gw + 2, D), bool)  # one cell of padding each side
        cy = np.clip(support[:, 1] // g, 0, gh - 1) + 1
        cx = np.clip(support[:, 0] // g, 0, gw - 1) + 1
        for dd in (-1, 0, 1):
            d = np.clip(support[:, 2] + dd, 0, D - 1)
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    grid[cy + oy, cx + ox, d] = True
        return grid[1:-1, 1:-1]
