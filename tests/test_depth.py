"""Depth suggestion (FR16): deciding the lean of a part, and the accept/reject flow.

A made-up depth map stands in for the network. The last test uses the real
model when it is installed.
"""

import os
from dataclasses import replace

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from threesweep import synthetic  # noqa: E402
from threesweep.app import MainWindow  # noqa: E402
from threesweep.depth import DEPTH_FILE, DepthAnything, input_size, should_flip  # noqa: E402
from threesweep.model import Model, PartSpec  # noqa: E402
from threesweep.segmentation import MODEL_DIR, SegmenterUnavailable  # noqa: E402


def box_spec(flip=False):
    _, st, _ = synthetic.box()
    return PartSpec(
        kind=st["kind"], s1=list(st["s1"]), s2=list(st["s2"]), s3=list(st["s3"]),
        axis=[list(p) for p in st["axis"]], flip_depth=flip,
    )


@pytest.fixture
def box_model(tmp_path):
    path = tmp_path / "box.png"
    cv2.imwrite(str(path), synthetic.box()[0])
    m = Model()
    m.load_image(path)
    return m


def nearness_down(shape, sign=-1.0):
    """Nearness that falls (sign -1) or rises (+1) toward the bottom of the photo."""
    h, w = shape[:2]
    return sign * np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))


def test_input_size_is_a_multiple_of_14():
    for h, w in ((420, 400), (1600, 900), (100, 3000)):
        ih, iw = input_size(h, w)
        assert ih % 14 == 0 and iw % 14 == 0 and abs(min(ih, iw) - 518) <= 7


def test_flip_follows_the_depth_map(box_model):
    near = nearness_down(box_model.image.shape)
    right, wrong = box_model.build(box_spec(False)), box_model.build(box_spec(True))
    assert should_flip(right, wrong, near) is False
    assert should_flip(wrong, right, near) is True
    assert should_flip(right, wrong, -near) is True


def test_no_suggestion_without_a_clear_map(box_model):
    right, wrong = box_model.build(box_spec(False)), box_model.build(box_spec(True))
    flat = np.zeros(box_model.image.shape[:2], np.float32)
    noise = np.random.default_rng(0).normal(size=flat.shape).astype(np.float32)
    assert should_flip(right, wrong, flat) is None
    assert should_flip(right, wrong, noise) is None


def test_model_suggests_and_flips_only_the_wrong_part(box_model):
    box_model.add_part(box_spec(False))
    box_model.add_part(box_spec(True))
    near = nearness_down(box_model.image.shape)
    assert box_model.depth_suggestions(near) == [1]
    box_model.flip_parts([1])
    assert box_model.depth_suggestions(near) == []
    assert box_model.specs[1].flip_depth is False


def test_no_suggestion_when_flipping_changes_nothing(tmp_path):
    img, st, _ = synthetic.cone()
    path = tmp_path / "cone.png"
    cv2.imwrite(str(path), img)
    m = Model()
    m.load_image(path)
    spec = PartSpec(kind=st["kind"], s1=list(st["s1"]), s2=list(st["s2"]), s3=list(st["s3"]),
                    axis=[list(p) for p in st["axis"]], flip_depth=True)
    m.add_part(spec)
    near = nearness_down(m.image.shape)
    assert should_flip(m.results[0], m.build(replace(spec, flip_depth=False)), near) is True
    assert m.depth_suggestions(near) == []  # stood upright either way


def test_missing_model_says_how_to_install(tmp_path):
    with pytest.raises(SegmenterUnavailable, match="download_models"):
        DepthAnything(tmp_path)


class FakeDepth:
    def nearness(self, image):
        return nearness_down(image.shape)


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "box.png"
    cv2.imwrite(str(path), synthetic.box()[0])
    win = MainWindow(str(path))
    win.model.add_part(box_spec(True))
    win.parts_changed()
    win.depth_model = FakeDepth()
    yield win, app
    win.close()


def run_depth(win, app):
    win.suggest_depth()
    win.pool.waitForDone()
    app.processEvents()


def test_nothing_changes_until_accepted(window):
    win, app = window
    run_depth(win, app)
    assert win.depth_suggestion == [0] and win.canvas.highlight == {0} and win.accept_act.isEnabled()
    assert win.model.specs[0].flip_depth is True
    win.reject_suggestion()
    assert win.depth_suggestion is None and win.model.specs[0].flip_depth is True
    run_depth(win, app)
    win.accept_suggestion()
    assert win.model.specs[0].flip_depth is False and not win.canvas.highlight
    run_depth(win, app)
    assert win.depth_suggestion is None and "no change" in win.select_status.text()


def test_suggestion_is_dropped_when_parts_change(window):
    win, app = window
    run_depth(win, app)
    win.undo_part()
    assert win.depth_suggestion is None and not win.accept_act.isEnabled()


@pytest.mark.skipif(not (MODEL_DIR / DEPTH_FILE).is_file(), reason="model file not downloaded")
@pytest.mark.parametrize("name", ["box", "cone"])
def test_real_model_keeps_right_and_fixes_wrong(name, tmp_path):
    img, st, _ = getattr(synthetic, name)()
    path = tmp_path / f"{name}.png"
    cv2.imwrite(str(path), img)
    m = Model()
    m.load_image(path)
    spec = PartSpec(kind=st["kind"], s1=list(st["s1"]), s2=list(st["s2"]), s3=list(st["s3"]),
                    axis=[list(p) for p in st["axis"]])
    near = DepthAnything().nearness(m.image)
    right, wrong = m.build(spec), m.build(replace(spec, flip_depth=True))
    assert should_flip(right, wrong, near) is False
    assert should_flip(wrong, right, near) is True
