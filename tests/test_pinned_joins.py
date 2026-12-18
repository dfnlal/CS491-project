"""Pin one join and drag the other: the curve follows, the parent stays."""

import cv2
import numpy as np

import pytest

from threesweep import synthetic
from threesweep.draft import Draft, ProposedPart, end_is_join, reshape_axis
from threesweep.edges import EdgeMap
from threesweep.fitting import fit_part
from threesweep.model import Model, new_part_id
from test_assemblies import mug_draft


def test_pinned_end_stays_while_the_other_is_dragged(tmp_path):
    _, model, draft = mug_draft(tmp_path)
    body = max(draft.parts, key=lambda p: int(p.mask.sum()))
    handle = min(draft.parts, key=lambda p: int(p.mask.sum()))
    axis = np.asarray(handle.chosen_candidate.axis, float)
    lower = 0 if axis[0, 1] >= axis[-1, 1] else len(axis) - 1
    upper = len(axis) - 1 if lower == 0 else 0
    handle.pin_start = lower == 0
    handle.pin_end = lower != 0
    assert end_is_join(handle, 0, draft) and end_is_join(handle, 1, draft)
    before = axis[lower].copy()
    body_centers = draft.shown[body.id].centers.copy()
    moved = reshape_axis(
        axis, upper, axis[upper] + np.array([12.0, -8.0]), handle.pin_start, handle.pin_end,
    )
    assert np.allclose(moved[lower], before)
    assert not np.allclose(moved[upper], axis[upper])
    # the middle of the curve moved, but less than the dragged end
    mid = len(axis) // 2
    end_shift = np.linalg.norm(moved[upper] - axis[upper])
    mid_shift = np.linalg.norm(moved[mid] - axis[mid])
    assert 0 < mid_shift < end_shift
    handle.chosen_candidate.axis = [tuple(p) for p in moved]
    assert draft.rebuild(handle, model.edge_map)
    draft.preview_results()
    assert np.allclose(draft.shown[body.id].centers, body_centers)
    body.locked = True
    draft.accept(model)
    other = Model()
    model.save(tmp_path / "mug.json")
    other.load(tmp_path / "mug.json")
    saved = next(s for s in other.specs if s.id == handle.id)
    assert saved.parent == body.id
    assert saved.pin_start == handle.pin_start and saved.pin_end == handle.pin_end
    assert np.allclose(saved.axis[lower], before)


def test_both_pins_hold_the_ends_when_the_middle_moves():
    axis = np.array([[0, 0], [10, 20], [20, 0]], float)
    moved = reshape_axis(axis, 1, [10, 40], True, True)
    assert np.allclose(moved[0], axis[0])
    assert np.allclose(moved[-1], axis[-1])
    assert moved[1][1] == 40


def test_a_pipe_with_no_parent_has_no_join(tmp_path):
    img, _, _ = synthetic.bent_pipe()
    path = tmp_path / "pipe.png"
    cv2.imwrite(str(path), img)
    model = Model()
    model.load_image(path)
    mask = np.any(img != synthetic.BACKGROUND, axis=2)
    fit = fit_part(mask, EdgeMap(img))
    part = ProposedPart(id=new_part_id(), mask=mask, color=0, candidates=fit.candidates, fitted=True)
    draft = Draft([part])
    assert not end_is_join(part, 0, draft)
    assert not end_is_join(part, 1, draft)


def test_depth_drag_of_one_end_leaves_the_other(tmp_path):
    _, _, draft = mug_draft(tmp_path)
    handle = min(draft.parts, key=lambda p: int(p.mask.sum()))
    handle.pin_end = True
    before = draft.shown[handle.id].centers[:, 2].copy()
    handle.end_depth = [15.0, 0.0]
    draft.preview_results()
    after = draft.shown[handle.id].centers[:, 2]
    assert after[0] == pytest.approx(before[0] + 15.0)
    assert after[-1] == pytest.approx(before[-1])
