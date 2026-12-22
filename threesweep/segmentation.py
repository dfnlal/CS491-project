"""Object selection from clicks with MobileSAM, run through ONNX Runtime.

The network has two halves. The encoder is slow and runs once per photo;
the decoder is fast and runs on every click. Nothing here knows about the
UI, and everything runs on this computer: the photo is never sent anywhere.

The model files are not in the repository; get them with
    python tools/download_models.py
"""

import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
ENCODER_FILE = "mobile_sam_image_encoder.onnx"
DECODER_FILE = "sam_mask_decoder_single.onnx"
INPUT_SIZE = 1024
PIXEL_MEAN = np.array([123.675, 116.28, 103.53], np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], np.float32)


class SegmenterUnavailable(RuntimeError):
    """The model files or ONNX Runtime are missing; the message says how to fix it."""


def scaled_size(h, w):
    s = INPUT_SIZE / max(h, w)
    return round(h * s), round(w * s)


def clean_mask(mask, points, labels, min_fraction=0.002):
    """Keep the blobs the user clicked on and fill pinholes.

    Real holes, like the one inside a mug handle, are larger and stay open.
    """
    mask = mask.astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask > 0
    h, w = mask.shape
    keep = set()
    for (x, y), label in zip(points, labels):
        if label:
            keep.add(int(comp[int(np.clip(round(y), 0, h - 1)), int(np.clip(round(x), 0, w - 1))]))
    keep.discard(0)
    if not keep:  # the click fell just outside the mask: take the largest blob
        keep = {1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))}
    out = np.isin(comp, list(keep))

    n, comp, stats, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    limit = min_fraction * out.sum()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < limit:
            out[comp == i] = True
    return out


class MobileSam:
    """segment(image, points, labels) -> boolean mask of the clicked object."""

    def __init__(self, model_dir=MODEL_DIR):
        encoder, decoder = Path(model_dir) / ENCODER_FILE, Path(model_dir) / DECODER_FILE
        if not (encoder.is_file() and decoder.is_file()):
            raise SegmenterUnavailable(
                "The object selection model is not installed.\nRun:  python tools/download_models.py"
            )
        try:
            import onnxruntime as ort
        except ImportError as err:
            raise SegmenterUnavailable("ONNX Runtime is missing.\nRun:  pip install onnxruntime") from err
        self.encoder = ort.InferenceSession(str(encoder), providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(decoder), providers=["CPUExecutionProvider"])
        self._image = None
        self._embedding = None
        self._lock = threading.Lock()

    def encode(self, image_bgr):
        with self._lock:  # a click and the part guide can ask at the same time
            return self._encode(image_bgr)

    def _encode(self, image_bgr):
        if self._image is image_bgr:
            return self._embedding
        h, w = scaled_size(*image_bgr.shape[:2])
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        inp = self.encoder.get_inputs()[0]
        if len(inp.shape) == 4:  # plain export: normalize and pad here
            padded = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.float32)
            padded[:h, :w] = (x - PIXEL_MEAN) / PIXEL_STD
            x = padded.transpose(2, 0, 1)[None]
        # otherwise H x W x 3: normalization and padding are inside the model
        embedding = self.encoder.run(None, {inp.name: x})[0]
        self._image, self._embedding = image_bgr, embedding
        return embedding

    def segment(self, image_bgr, points, labels):
        """points: (x, y) image pixels; labels: 1 = on the object, 0 = not the object."""
        logits, _ = self.segment_logits(image_bgr, points, labels)
        return clean_mask(logits > 0, points, labels)

    def segment_logits(self, image_bgr, points, labels):
        """(logits, predicted IoU): the raw mask scores at image size (> 0 is
        on the object) and the decoder's own estimate of the mask's quality,
        None when the exported decoder does not give one. The photo is
        encoded once, so many prompts on one photo are cheap."""
        embedding = self.encode(image_bgr)
        h, w = image_bgr.shape[:2]
        sh, sw = scaled_size(h, w)
        pts = np.asarray(points, np.float32).reshape(-1, 2) * np.array([sw / w, sh / h], np.float32)
        feeds = {
            "image_embeddings": embedding,
            # SAM expects a padding point labelled -1 when there is no box
            "point_coords": np.vstack([pts, np.zeros((1, 2), np.float32)])[None].astype(np.float32),
            "point_labels": np.append(np.asarray(labels, np.float32), np.float32(-1))[None],
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array([h, w], np.float32),
        }
        names = {o.name for o in self.decoder.get_outputs()}
        wanted = ["low_res_masks"] + (["iou_predictions"] if "iou_predictions" in names else [])
        out = self.decoder.run(wanted, feeds)
        iou = float(np.ravel(out[1])[0]) if len(out) > 1 else None
        # The exported graph's own upscaling can be tied to one aspect ratio,
        # so the padding is cropped and the mask resized here.
        full = cv2.resize(out[0][0, 0], (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)[:sh, :sw]
        return cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR), iou
