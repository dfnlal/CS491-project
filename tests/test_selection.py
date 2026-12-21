"""Object selection: mask cleanup, snapping to the outline, and the accept/reject flow.

A fake segmenter stands in for the network, so no model files are needed.
The last test uses the real one when it is installed.
"""

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from threesweep import synthetic  # noqa: E402
from threesweep.app import MainWindow  # noqa: E402
from threesweep.edges import EdgeMap  # noqa: E402
from threesweep.model import Model  # noqa: E402
from threesweep.segmentation import (  # noqa: E402
    DECODER_FILE,
    ENCODER_FILE,
    MODEL_DIR,
    MobileSam,
    SegmenterUnavailable,
    clean_mask,
)


def disk(size=200, center=(100, 100), r=50):
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, center, r, 1, -1)
    return m > 0


def test_clean_mask_keeps_clicked_blob_and_real_holes():
    m = disk()
    m[100, 100:103] = False
    m[60:80, 90:110] = False
    m[5:10, 5:10] = True
    out = clean_mask(m, [(120, 120)], [1])
    assert out[100, 101] and not out[70, 100] and not out[7, 7]


def test_missing_model_says_how_to_install(tmp_path):
    with pytest.raises(SegmenterUnavailable, match="download_models"):
        MobileSam(tmp_path)


def test_mask_fills_missing_edges():
    flat = np.full((200, 200, 3), 128, np.uint8)
    assert EdgeMap(flat).cast_ray((100, 100), (1, 0), 10, 90) is None
    hit = EdgeMap(flat, mask=disk()).cast_ray((100, 100), (1, 0), 10, 90)
    assert hit == pytest.approx(50, abs=1.5)


def test_photo_edge_wins_over_slightly_wrong_mask():
    img = np.full((200, 200, 3), 230, np.uint8)
    cv2.circle(img, (100, 100), 50, (40, 40, 40), -1)
    plain = EdgeMap(img).cast_ray((100, 100), (1, 0), 10, 90)
    masked = EdgeMap(img, mask=disk(r=52)).cast_ray((100, 100), (1, 0), 10, 90, expected=52)
    assert masked == pytest.approx(plain, abs=0.6)


def test_rays_on_the_object_ignore_the_background():
    img = np.full((200, 200, 3), 128, np.uint8)
    cv2.rectangle(img, (170, 0), (199, 199), (255, 255, 255), -1)  # clutter beside the object
    ray = ((100, 100), (1, 0), 10, 90)
    assert EdgeMap(img).cast_ray(*ray, expected=68) == pytest.approx(69.5, abs=1.5)
    assert EdgeMap(img, mask=disk()).cast_ray(*ray, expected=68) == pytest.approx(50, abs=1.5)


def test_object_cut_by_photo_border_gets_no_edge_there():
    flat = np.full((200, 200, 3), 128, np.uint8)
    em = EdgeMap(flat, mask=disk(center=(0, 100)))
    assert em.edges.any() and not em.edges[60:140, :3].any()


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeSegmenter:
    def __init__(self, mask):
        self.mask, self.calls = mask, []

    def segment(self, image, points, labels):
        self.calls.append((points, labels))
        if self.mask is None:
            raise RuntimeError("boom")
        return self.mask


@pytest.fixture
def window(qapp, tmp_path):
    img, _, _ = synthetic.cylinder()
    path = tmp_path / "cyl.png"
    cv2.imwrite(str(path), img)
    win = MainWindow(str(path))
    mask = np.zeros(img.shape[:2], bool)
    mask[100:330, 150:251] = True
    win.segmenter = FakeSegmenter(mask)
    win.select_act.setChecked(True)
    yield win
    win.close()


def click(win, qapp, p=(200, 200), on_object=True):
    win.add_click(np.array(p, float), on_object)
    win.pool.waitForDone()
    qapp.processEvents()


def test_nothing_changes_until_accepted(window, qapp):
    before = window.model.edge_map
    click(window, qapp)
    assert window.suggestion is not None and window.accept_act.isEnabled()
    assert window.model.mask is None and window.model.edge_map is before
    window.reject_selection()
    assert window.suggestion is None and window.model.mask is None and window.model.edge_map is before
    click(window, qapp)
    window.accept_selection()
    assert np.array_equal(window.model.mask, window.segmenter.mask)
    assert window.model.edge_map.mask is not None and not window.canvas.selecting
    assert not window.canvas.grab().isNull()
    window.clear_selection()
    # Back to the photo's own outline (its background is plain), not the selection.
    assert window.model.mask is None
    assert np.array_equal(window.model.edge_map.mask, EdgeMap(window.model.image).mask)


def test_negative_clicks_and_late_results(window, qapp):
    click(window, qapp, on_object=False)
    assert window.segmenter.calls == []
    click(window, qapp)
    click(window, qapp, (30, 30), on_object=False)
    assert window.segmenter.calls[-1][1] == [1, 0]
    window.add_click(np.array([200.0, 200.0]), True)
    window.reject_selection()
    window.pool.waitForDone()
    qapp.processEvents()
    assert window.suggestion is None and window.canvas.suggestion_overlay is None


def test_segmenter_error_is_reported(window, qapp):
    window.segmenter.mask = None
    click(window, qapp)
    assert "boom" in window.select_status.text() and window.suggestion is None


def test_mask_is_saved_with_the_project(window, tmp_path):
    window.model.set_mask(window.segmenter.mask)
    window.model.save(tmp_path / "p.json")
    loaded = Model()
    loaded.load(tmp_path / "p.json")
    assert np.array_equal(loaded.mask, window.model.mask) and loaded.edge_map.mask is not None
    loaded.load_image(window.model.image_path)
    assert loaded.mask is None


@pytest.mark.skipif(
    not all((MODEL_DIR / f).is_file() for f in (ENCODER_FILE, DECODER_FILE)), reason="model files not downloaded"
)
def test_real_model_finds_the_cylinder():
    img, _, _ = synthetic.cylinder()
    truth = np.any(img != synthetic.BACKGROUND, axis=2)
    mask = MobileSam().segment(img, [(200, 220)], [1])
    assert (mask & truth).sum() / (mask | truth).sum() > 0.9
