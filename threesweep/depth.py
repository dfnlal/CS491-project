"""Depth suggestions from Depth Anything V2 Small, run through ONNX Runtime.

A single photo leaves one thing open for every tilted part: whether it
leans toward the camera or away from it (the "Flip depth" option). The
network's relative depth map decides between the two. The result is only
a suggestion; nothing changes until the user accepts it.

The model file is not in the repository; get it with
    python tools/download_models.py
"""

from pathlib import Path

import cv2
import numpy as np

from .geometry import project
from .segmentation import MODEL_DIR, SegmenterUnavailable

DEPTH_FILE = "depth_anything_v2_small.onnx"
INPUT_SIZE = 518
PATCH = 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def input_size(h, w):
    """Shorter side about 518 pixels, both sides a multiple of 14."""
    s = INPUT_SIZE / min(h, w)
    return max(PATCH, round(h * s / PATCH) * PATCH), max(PATCH, round(w * s / PATCH) * PATCH)


class DepthAnything:
    """nearness(image) -> map the size of the image; larger values are closer to the camera."""

    def __init__(self, model_dir=MODEL_DIR):
        path = Path(model_dir) / DEPTH_FILE
        if not path.is_file():
            raise SegmenterUnavailable("The depth model is not installed.\nRun:  python tools/download_models.py")
        try:
            import onnxruntime as ort
        except ImportError as err:
            raise SegmenterUnavailable("ONNX Runtime is missing.\nRun:  pip install onnxruntime") from err
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._image = None
        self._map = None

    def nearness(self, image_bgr):
        if self._image is image_bgr:
            return self._map
        h, w = image_bgr.shape[:2]
        ih, iw = input_size(h, w)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0]
        self._image, self._map = image_bgr, cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        return self._map


def depth_trend(result, nearness, radius=2):
    """How nearness changes along the part's axis, and how clearly (|correlation|)."""
    pts = np.rint(project(result.centers)).astype(int)
    h, w = nearness.shape
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if inside.sum() < 5:
        return 0.0, 0.0
    pts = pts[inside]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    vals = np.array([
        np.median(nearness[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]) for x, y in pts
    ])
    if np.ptp(s) < 1e-6 or np.std(vals) < 1e-9:
        return 0.0, 0.0
    slope = np.polyfit(s, vals, 1)[0]
    return float(slope), float(abs(np.corrcoef(s, vals)[0, 1]))


def z_trend(result):
    c = result.centers
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1))])
    if np.ptp(s) < 1e-6:
        return 0.0
    return float(np.polyfit(s, c[:, 2], 1)[0])


def should_flip(current, flipped, nearness, min_tilt=0.1, min_clarity=0.6):
    """True when the depth map supports the flipped part, False when it supports
    the current one, None when it cannot tell (flat part, unclear map)."""
    z_now, z_alt = z_trend(current), z_trend(flipped)
    if abs(z_now) < min_tilt or np.sign(z_now) == np.sign(z_alt):
        return None
    slope, clarity = depth_trend(current, nearness)
    if clarity < min_clarity:
        return None
    return bool(np.sign(slope) != np.sign(z_now))
