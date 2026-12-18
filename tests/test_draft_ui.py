"""Suggest parts in the window: overlays, accept, undo, discard. No model files."""

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from threesweep import synthetic  # noqa: E402
from threesweep.app import MODE_DRAFT, MODE_NONE, MainWindow  # noqa: E402
from test_proposals import FakePartSegmenter  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def open_bottle(qapp, tmp_path):
    scene = synthetic.bottle_with_cap()
    path = tmp_path / "bottle.png"
    cv2.imwrite(str(path), scene.image)
    win = MainWindow(str(path))
    win.resize(1100, 800)
    win.segmenter = FakePartSegmenter(scene, fuse_first=3)
    return win, scene


def wait_until(qapp, win, ready, timeout=15.0):
    import time

    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        win.pool.waitForDone(30)
        qapp.processEvents()
        if ready():
            return True
    return False


def test_suggest_parts_shows_two_and_accepts_as_one_undo(qapp, tmp_path):
    win, scene = open_bottle(qapp, tmp_path)
    win.suggest_act.trigger()
    assert wait_until(qapp, win, lambda: win.draft is not None and all(p.fitted for p in win.draft.parts))
    assert win.mode == MODE_DRAFT
    assert win.draft_panel.list.count() == 2
    assert "round section" in win.draft_panel.list.item(0).text()
    assert win.canvas.draft_overlay is not None
    # hovering the cap highlights that row
    cap = min(scene.parts, key=lambda p: int(p.visible_mask.sum()))
    ys, xs = np.nonzero(cap.visible_mask)
    win.highlight_draft(win.canvas._draft_at(np.array([np.median(xs), np.median(ys)])), from_hover=True)
    assert win.draft_highlight is not None

    win.accept_suggestion()
    assert len(win.model.results) == 2
    assert win.mode == MODE_NONE and win.draft is None
    colors = [s.color for s in win.model.specs]
    win.undo_part()
    assert win.model.results == []
    win.close()
    assert colors == [0, 1]


def test_shape_override_changes_the_draft_part(qapp, tmp_path):
    scene = synthetic.crate()
    path = tmp_path / "crate.png"
    cv2.imwrite(str(path), scene.image)
    win = MainWindow(str(path))
    win.resize(1100, 800)
    win.segmenter = FakePartSegmenter(scene)
    win.suggest_parts()
    assert wait_until(qapp, win, lambda: win.draft is not None and all(p.fitted for p in win.draft.parts))
    assert win.draft.parts[0].chosen_candidate.kind == "rect"
    win.highlight_draft(0)
    win.draft_panel.kind_box.setCurrentIndex(1)  # Round
    assert win.draft.parts[0].chosen_candidate.kind == "circle"
    win.draft_panel.kind_box.setCurrentIndex(2)  # Box
    assert win.draft.parts[0].chosen_candidate.kind == "rect"
    win.close()


def test_escape_discards_the_draft(qapp, tmp_path):
    win, _ = open_bottle(qapp, tmp_path)
    win.suggest_parts()
    assert wait_until(qapp, win, lambda: win.draft is not None)
    win.reject_suggestion()
    assert win.draft is None and win.mode == MODE_NONE and win.model.results == []
    win.close()
