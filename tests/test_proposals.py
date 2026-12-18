"""Foreground detection and proposing part regions (pipeline steps B and C).

A fake segmenter returns the scene's part masks for clicked points, so the
tests do not need the AI model files. One test uses the real model when it
is installed.
"""

import cv2
import numpy as np
import pytest

from threesweep import synthetic
from threesweep.edges import EdgeMap, load_image_alpha
from threesweep.foreground import resolve_foreground
from threesweep.proposals import NEEDS_MODELS, propose_parts
from threesweep.segmentation import DECODER_FILE, ENCODER_FILE, MODEL_DIR, MobileSam


class FakePartSegmenter:
    """segment_logits that returns a scene part's mask for a click inside it.

    The smallest containing part wins. For the first `fuse_first` prompts on
    a multi-part scene, the union of every part is returned instead, so the
    containment-and-split path is exercised (a whole bottle that still holds
    a body and a cap answer).
    """

    def __init__(self, scene, fuse_first=0):
        self.parts = list(scene.parts)
        self.fused = np.any([p.full_mask for p in self.parts], axis=0)
        self.fuse_left = fuse_first
        self.calls = []

    def segment_logits(self, image, points, labels):
        self.calls.append((points, labels))
        x, y = (int(round(v)) for v in points[0])
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return np.full((h, w), -10.0, np.float32), 0.0
        containing = [p for p in self.parts if p.full_mask[y, x]]
        if not containing:
            return np.full((h, w), -10.0, np.float32), 0.0
        if self.fuse_left > 0 and len(self.parts) > 1:
            self.fuse_left -= 1
            mask = self.fused
            iou = 0.9
        else:
            mask = min(containing, key=lambda p: int(p.full_mask.sum())).full_mask
            iou = 0.95
        # Stable logits: inside clearly above +1, outside clearly below -1.
        logits = np.where(mask, 4.0, -4.0).astype(np.float32)
        return logits, iou


def run(scene, segmenter=None, fuse_first=0):
    image = scene.image if scene.image.shape[2] == 3 else scene.image[:, :, :3]
    alpha = scene.image[:, :, 3] if scene.image.ndim == 3 and scene.image.shape[2] == 4 else None
    fg = resolve_foreground(image, alpha=alpha)
    assert fg is not None
    seg = segmenter if segmenter is not None else FakePartSegmenter(scene, fuse_first)
    return propose_parts(image, fg.mask, seg, EdgeMap(image)), fg, seg


def part_names(props, scene):
    """Best-matching scene part name for each proposed region."""
    names = []
    for r in props.parts:
        best = max(scene.parts, key=lambda p: iou(r.mask, p.full_mask))
        names.append(best.name)
    return names


def iou(a, b):
    inter = np.count_nonzero(a & b)
    return inter / max(np.count_nonzero(a) + np.count_nonzero(b) - inter, 1)


# --- foreground ---------------------------------------------------------------


def test_foreground_from_plain_background():
    scene = synthetic.bottle_with_cap()
    fg = resolve_foreground(scene.image)
    assert fg is not None and fg.source == "plain background"
    assert iou(fg.mask, scene.foreground()) > 0.98


def test_foreground_from_alpha(tmp_path):
    scene = synthetic.sprite_rgba()
    path = tmp_path / "sprite.png"
    cv2.imwrite(str(path), scene.image)
    image, alpha = load_image_alpha(path)
    fg = resolve_foreground(image, alpha=alpha)
    assert fg.source == "alpha" and iou(fg.mask, scene.parts[0].visible_mask) > 0.98


def test_foreground_prefers_selection():
    scene = synthetic.crate()
    selection = scene.parts[0].visible_mask
    fg = resolve_foreground(scene.image, selection=selection)
    assert fg.source == "selection" and np.array_equal(fg.mask, selection)


def test_foreground_none_on_busy_photo():
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8)
    assert resolve_foreground(img) is None


# --- proposals with a fake segmenter ------------------------------------------


def test_bottle_splits_into_body_and_cap():
    scene = synthetic.bottle_with_cap()
    props, _, seg = run(scene, fuse_first=3)
    assert len(props.parts) == 2 and not props.message
    assert set(part_names(props, scene)) == {"body", "cap"}
    # they touch, for joins later
    assert props.parts[0].contacts and props.parts[1].contacts
    assert seg.calls  # the segmenter was asked


def test_crate_stays_one_part():
    scene = synthetic.crate()
    props, _, _ = run(scene)
    assert len(props.parts) == 1
    assert part_names(props, scene) == ["crate"]
    assert not props.parts[0].contacts


def test_mug_splits_body_and_handle_and_keeps_the_gap():
    scene = synthetic.mug_parts()
    props, _, _ = run(scene, fuse_first=4)
    assert len(props.parts) == 2
    assert set(part_names(props, scene)) == {"body", "handle"}
    handle = next(r for r, n in zip(props.parts, part_names(props, scene)) if n == "handle")
    truth = scene.part("handle").full_mask
    assert iou(handle.mask, truth) > 0.75
    # the geometric centre of the handle's C is empty background, not filled in
    assert not handle.mask[225, 300]


def test_logo_on_a_can_stays_texture():
    scene = synthetic.can_with_logo()
    props, _, _ = run(scene)
    assert len(props.parts) == 1
    assert part_names(props, scene) == ["can"]
    # the logo pixels are still part of the can, not a second region
    logo = scene.part("logo").full_mask
    assert (props.parts[0].mask & logo).sum() / logo.sum() > 0.9


def test_without_models_each_component_is_one_part():
    scene = synthetic.bottle_with_cap()
    image = scene.image
    fg = resolve_foreground(image)
    props = propose_parts(image, fg.mask, segmenter=None)
    assert len(props.parts) == 1 and props.prompts == 0
    assert NEEDS_MODELS in props.message


def test_empty_foreground():
    img = np.full((40, 40, 3), 200, np.uint8)
    props = propose_parts(img, np.zeros((40, 40), bool), FakePartSegmenter(synthetic.crate()))
    assert props.regions == [] and "No object" in props.message


# --- real model, skipped when files are missing --------------------------------


@pytest.mark.skipif(
    not all((MODEL_DIR / f).is_file() for f in (ENCODER_FILE, DECODER_FILE)),
    reason="model files not downloaded",
)
def test_real_model_splits_the_bottle():
    scene = synthetic.bottle_with_cap()
    props, _, _ = run(scene, segmenter=MobileSam())
    assert len(props.parts) == 2
    assert set(part_names(props, scene)) == {"body", "cap"}
    assert props.parts[0].contacts
