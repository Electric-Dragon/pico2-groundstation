"""Learned stereo matchers, run with onnxruntime:
  hitnet     HITNet (Tankovich et al. 2021), the ETH3D model, which takes grayscale
  crestereo  CREStereo (Li et al. 2022), 2 refinement iterations

Pretrained ONNX models come from PINTO_model_zoo (Apache-2.0); fetch them with
  uv run python -m modules.depth.models [hitnet] [crestereo]
which writes data/models/. GCS_HITNET_MODEL / GCS_CRESTEREO_MODEL point elsewhere,
e.g. at another resolution or HITNet's RGB middlebury model (6-channel input).

Each model has a fixed input size (240x320 by default, the HM01B0's); other frame
sizes are resized to it and the disparity scaled back. Unlike the classical matchers
they return a disparity for every pixel, including blank walls and the left strip,
because they fill in from what scenes usually look like. lr_check (GCS_NN_LR_CHECK)
runs the model a second time on the mirrored pair and blanks pixels where the two
disagree, at twice the cost: the closest thing to a confidence these models have.
"""
import logging
from pathlib import Path
from typing import ClassVar

import cv2 as cv
import numpy as np

from .. import config
from .base import StereoMatcher
from .common import lr_check

log = logging.getLogger(__name__)

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],  # Apple Neural Engine/GPU
}


class OnnxMatcher(StereoMatcher):
    """Shared loading, resizing and left/right checking. Subclasses implement _run()
    on images already at the model's input size."""
    default_model: ClassVar[Path]
    default_provider: ClassVar[str]  # measured faster for this model on an M-series Mac

    def __init__(self, num_disparities: int = config.NUM_DISPARITIES, model: Path | str | None = None,
                 provider: str = config.ONNX_PROVIDER, lr_check: bool = config.NN_LR_CHECK,
                 lr_max_diff: float = 1.0):
        super().__init__(num_disparities)  # only the display's colour scale: nets search further
        self.model = Path(model or self.default_model)
        if not self.model.exists():
            raise ValueError(f"{self.model} not found: run `uv run python -m modules.depth.models "
                             f"{self.name}` (or set GCS_{self.name.upper()}_MODEL)")
        self.provider = provider or self.default_provider
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown ONNX provider {self.provider!r}; choose from {', '.join(PROVIDERS)}")
        self.lr_check, self.lr_max_diff = lr_check, lr_max_diff

        import onnxruntime as ort
        available = ort.get_available_providers()
        providers = [p for p in PROVIDERS[self.provider] if p in available]
        if providers[0] != PROVIDERS[self.provider][0]:  # e.g. CoreML in Docker (Linux)
            if provider:  # asked for explicitly, not just this model's default
                log.warning("%s: ONNX provider %s not available here, using CPU", self.name, self.provider)
            self.provider = "cpu"
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # CoreML logs every op it can't take
        self._session = ort.InferenceSession(str(self.model), opts, providers=providers)
        self._input_names = [i.name for i in self._session.get_inputs()]
        self._input_shapes = [i.shape for i in self._session.get_inputs()]

    @property
    def input_size(self) -> tuple[int, int]:
        """(width, height) the model takes."""
        h, w = max(s[2] for s in self._input_shapes), max(s[3] for s in self._input_shapes)
        return int(w), int(h)

    def _compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        disp = self._infer(left, right)
        if self.lr_check:
            ## Mirrored and swapped, the right image is the left one of a valid pair.
            disp_r = self._infer(np.fliplr(right), np.fliplr(left))[:, ::-1]
            disp = lr_check(disp, disp_r, self.lr_max_diff)
        ## A match at x - d < 0 lies outside the right image: the net made it up (the
        ## classical matchers leave this left strip blank).
        x = np.arange(disp.shape[1], dtype=np.float32)[None, :]
        with np.errstate(invalid="ignore"):
            disp[~(disp > 0) | (x - disp < 0)] = np.nan
        return disp

    def _infer(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        h, w = left.shape
        mw, mh = self.input_size
        if (w, h) == (mw, mh):
            return np.ascontiguousarray(self._run(left, right), np.float32)
        interp = cv.INTER_AREA if mw < w else cv.INTER_LINEAR
        small = [cv.resize(np.ascontiguousarray(i), (mw, mh), interpolation=interp) for i in (left, right)]
        disp = self._run(*small).astype(np.float32)
        return cv.resize(disp, (w, h), interpolation=cv.INTER_LINEAR) * (w / mw)

    def _run(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(model={self.model}, provider={self.provider}, "
                f"lr_check={self.lr_check})")


class HITNet(OnnxMatcher):
    """Input: left and right stacked as channels, scaled to 0..1 (2 channels for the
    grayscale ETH3D model, 6 for the RGB ones, which get the grey image three times)."""
    name = "hitnet"
    default_model = config.HITNET_MODEL
    default_provider = "cpu"  # 184 ms vs 274 ms with CoreML

    def _run(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        channels = self._input_shapes[0][1]
        reps = channels // 2
        x = np.concatenate([np.repeat(left[None], reps, 0), np.repeat(right[None], reps, 0)])
        out = self._session.run(None, {self._input_names[0]: x[None].astype(np.float32) / 255})
        return out[0][0, :, :, 0]


class CREStereo(OnnxMatcher):
    """The "combined" model: a coarse pass at half size, refined at full size. Inputs are
    RGB in 0..255, so the grey image is repeated three times. Output channel 0 is the
    disparity."""
    name = "crestereo"
    default_model = config.CRESTEREO_MODEL
    default_provider = "coreml"  # 315 ms vs 591 ms on the CPU

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        expected = {"init_left", "init_right", "next_left", "next_right"}
        if set(self._input_names) != expected:
            raise ValueError(f"{self.model}: expected a CREStereo 'combined' model with inputs "
                             f"{sorted(expected)}, got {self._input_names}")

    def _run(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        h, w = left.shape

        def rgb(img, size=None):
            if size is not None:
                img = cv.resize(img, size, interpolation=cv.INTER_AREA)
            return np.repeat(img[None, None], 3, axis=1).astype(np.float32)

        half = (w // 2, h // 2)
        feeds = {"init_left": rgb(left, half), "init_right": rgb(right, half),
                 "next_left": rgb(left), "next_right": rgb(right)}
        return self._session.run(None, feeds)[0][0, 0]
