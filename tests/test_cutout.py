"""A part in front of a busy background, with a pattern and a handle: its own outline is
looked for while it is drawn (cutout.py, part_guide.py), so its sides are not mistaken."""

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication

import threesweep.part_guide as part_guide
from threesweep.app import MainWindow
from threesweep.cutout import find_part
from threesweep.edges import EdgeMap
from threesweep.model import Model, PartSpec, mask_to_text
from threesweep.segmentation import SegmenterUnavailable
from threesweep.sweep import SweepOptions, build_primitive, projected_outline

TOP, BOTTOM, MIDDLE = 90, 330, 190
YS = np.arange(TOP + 20, BOTTOM - 15, 20)


def half_width(y):
    return 62 + 14 * (y - TOP) / (BOTTOM - TOP)


def mug():
    """(photo, mask of the body): a striped mug with a handle on a wooden table."""
    yy, xx = np.mgrid[:420, :420]
    grain = 20 * np.sin(yy / 5 + 2 * np.sin(xx / 60)) + 25 * ((xx // 70) % 2)
    img = np.clip(np.stack([70 + grain, 120 + grain, 165 + grain], axis=-1), 0, 255).astype(np.uint8)
    body = (yy >= TOP) & (yy <= BOTTOM) & (np.abs(xx - MIDDLE) <= half_width(yy))
    stripes = ((xx + 10 * np.sin(yy / 14)) // 16) % 2 == 0
    cv2.ellipse(img, (262, 210), (62, 70), 0, 0, 360, (150, 60, 20), 18)
    img[body] = np.where(stripes[..., None], (200, 110, 50), (110, 40, 15)).astype(np.uint8)[body]
    return cv2.GaussianBlur(img, (0, 0), 0.8), body


def strokes(start, end, n=80):
    w = half_width(start)
    axis = np.linspace((MIDDLE, start), (MIDDLE, end), n)
    return (MIDDLE - w, start), (MIDDLE + w, start), (MIDDLE, start + 5), axis


def error(result):
    out = projected_outline(result)
    mids, size = out[..., 1].mean(axis=1), np.ptp(out[..., 0], axis=1)
    return max(abs(size[np.argmin(np.abs(mids - y))] - 2 * half_width(y)) for y in YS)


@pytest.mark.parametrize("start, end", [(TOP, BOTTOM), (BOTTOM, TOP)])
def test_sides_are_followed_past_pattern_and_handle(start, end):
    img, _ = mug()
    s1, s2, s3, axis = strokes(start, end)
    edges = EdgeMap(img)
    assert edges.mask is None  # not a plain background
    mask = find_part(img, (s1, s2), axis)
    assert mask is not None
    before = error(build_primitive("circle", s1, s2, s3, axis, edges, SweepOptions()))
    after = error(build_primitive("circle", s1, s2, s3, axis, edges.with_mask(mask), SweepOptions()))
    assert before > 20 and after < 10


def test_body_swept_up_does_not_follow_the_handle():
    img, body = mug()
    whole = body.copy()  # the handle belongs to what was found, as with one click on a mug
    ring = np.zeros(body.shape, np.uint8)
    cv2.ellipse(ring, (262, 210), (62, 70), 0, 0, 360, 1, 18)
    whole |= ring > 0
    s1, s2, s3, axis = strokes(BOTTOM, TOP)
    assert error(build_primitive("circle", s1, s2, s3, axis, EdgeMap(img).with_mask(whole), SweepOptions())) < 10


class Clicks:
    """Stands in for the object selection model."""

    def __init__(self, mask):
        self.mask, self.calls = mask, []

    def segment(self, image, points, labels):
        self.calls.append(points)
        return self.mask


def test_model_is_asked_first_and_its_answer_is_checked():
    img, body = mug()
    s1, s2, _, axis = strokes(TOP, BOTTOM)
    good = Clicks(body)
    assert find_part(img, (s1, s2), axis, good) is body
    assert all(body[round(y), round(x)] for x, y in good.calls[0])
    detail = np.zeros_like(body)
    detail[TOP:BOTTOM, MIDDLE - 8:MIDDLE + 8] = True  # one stripe, much narrower than the profile
    found = find_part(img, (s1, s2), axis, Clicks(detail))
    assert found is not None and (found & body).sum() > 0.8 * body.sum()


def test_nothing_is_made_up():
    s1, s2, _, axis = strokes(TOP, BOTTOM)
    flat = np.full((420, 420, 3), 128, np.uint8)
    assert find_part(flat, (s1, s2), axis[:1]) is None
    assert find_part(flat, (s1, s1), axis) is None
    assert find_part(flat, np.array([s1, s2]) + 5000, axis) is None


def test_outline_is_kept_with_the_part(tmp_path):
    img, body = mug()
    cv2.imwrite(str(tmp_path / "mug.png"), img)
    model = Model()
    model.load_image(tmp_path / "mug.png")
    s1, s2, s3, axis = strokes(TOP, BOTTOM)
    spec = PartSpec("circle", list(s1), list(s2), list(s3), [list(p) for p in axis])
    assert "region" not in spec.to_dict()  # such projects stay readable for older versions
    spec.region = mask_to_text(body)
    model.add_part(spec)
    assert error(model.results[0]) < 10
    model.set_sensitivity(1.5)
    assert error(model.results[0]) < 10
    model.save(tmp_path / "p.json")
    again = Model()
    again.load(tmp_path / "p.json")
    assert np.allclose(again.results[0].scales, model.results[0].scales)
    selected = np.zeros_like(body)
    selected[:, :MIDDLE + 40] = True
    model.set_mask(selected)
    assert not model.edges_for(model.specs[0]).mask[200, MIDDLE + 50]  # nothing outside the selection


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    def missing():
        raise SegmenterUnavailable("not installed")

    monkeypatch.setattr(part_guide, "MobileSam", missing)
    cv2.imwrite(str(tmp_path / "mug.png"), mug()[0])
    win = MainWindow(str(tmp_path / "mug.png"))
    yield win
    win.pool.waitForDone()
    win.close()


def draw(win, qapp, start=TOP, end=BOTTOM):
    canvas, left, none = win.canvas, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton

    def send(kind, p, button, held):
        at = QPointF(p[0] * canvas.zoom + canvas.pan.x(), p[1] * canvas.zoom + canvas.pan.y())
        QApplication.sendEvent(canvas, QMouseEvent(kind, at, at, button, held, Qt.KeyboardModifier.NoModifier))

    s1, s2, s3, axis = strokes(start, end)
    press, move, release = QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease
    send(press, s1, left, left)
    win.pool.waitForDone()
    qapp.processEvents()
    send(move, s2, none, left)
    send(release, s2, left, none)
    send(press, s3, left, left)
    send(release, s3, left, none)
    send(press, axis[0], left, left)
    seen = False
    for i, p in enumerate(axis[1:]):
        send(move, p, none, left)
        if i % 20 == 19:
            win.pool.waitForDone()
            qapp.processEvents()
            seen = seen or bool(win.guide.region)
    send(release, axis[-1], left, none)
    return seen


def test_drawing_with_the_mouse_finds_the_outline(window, qapp):
    assert draw(window, qapp)  # already in the preview
    assert window.model.specs[0].region and error(window.model.results[0]) < 10
    window.undo_part()
    assert not window.model.specs
    window.guide_box.setChecked(False)
    assert not draw(window, qapp)
    assert not window.model.specs[0].region and error(window.model.results[0]) > 20


def test_not_needed_on_a_plain_background(window, qapp, tmp_path):
    img, body = mug()
    img[~body] = 255
    cv2.imwrite(str(tmp_path / "plain.png"), img)
    window.load_image(str(tmp_path / "plain.png"))
    assert window.model.edge_map.mask is not None and not window.guide.wanted()
