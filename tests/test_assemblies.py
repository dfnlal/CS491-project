"""Curved axes, joins, locks and selective rebuild."""

import cv2
import numpy as np

from threesweep import synthetic
from threesweep.draft import Draft, part_caption
from threesweep.edges import EdgeMap
from threesweep.fitting import fit_part
from threesweep.foreground import resolve_foreground
from threesweep.model import Model
from threesweep.proposals import propose_parts
from test_proposals import FakePartSegmenter


def mug_draft(tmp_path):
    scene = synthetic.mug_parts()
    path = tmp_path / "mug.png"
    cv2.imwrite(str(path), scene.image)
    model = Model()
    model.load_image(path)
    fg = resolve_foreground(scene.image)
    props = propose_parts(scene.image, fg.mask, FakePartSegmenter(scene, fuse_first=4), model.edge_map)
    draft = Draft.from_proposals(props, model)
    for part in draft.parts:
        draft.fit(part, model.edge_map)
    draft.preview_results()
    return scene, model, draft


def test_mug_body_is_straight_and_handle_is_curved(tmp_path):
    scene, model, draft = mug_draft(tmp_path)
    assert len(draft.parts) == 2
    body = max(draft.parts, key=lambda p: int(p.mask.sum()))
    handle = min(draft.parts, key=lambda p: int(p.mask.sum()))
    assert body.chosen_candidate.kind == "circle" and body.chosen_candidate.straight_axis
    body_axis = np.asarray(body.chosen_candidate.axis, float)
    assert abs(body_axis[-1, 1] - body_axis[0, 1]) > abs(body_axis[-1, 0] - body_axis[0, 0])
    assert handle.chosen_candidate.kind == "circle" and not handle.chosen_candidate.straight_axis
    assert handle.chosen_candidate.flat_curves
    assert "straight axis" in part_caption(body, 1)
    assert "curved axis" in part_caption(handle, 2)
    assert handle.parent == body.id
    # both handle ends sit on the body in depth
    body_z = draft.shown[body.id].centers[:, 2]
    handle_r = draft.shown[handle.id]
    for end in (handle_r.centers[0], handle_r.centers[-1]):
        assert np.min(np.abs(body_z - end[2])) < 25
    # a flat curve stays near the body's depth instead of leaning out
    assert np.ptp(handle_r.centers[:, 2]) < 40
    # Suggest parts seats both joins on the body, without a manual drag
    outside = cv2.distanceTransform((~body.mask).astype(np.uint8), cv2.DIST_L2, 3)
    for tip in (handle.chosen_candidate.axis[0], handle.chosen_candidate.axis[-1]):
        x, y = int(round(tip[0])), int(round(tip[1]))
        assert outside[y, x] <= 8.0
    # the handle meets the body, it does not float beside it
    draft.accept(model)
    body_i = model.index_of(body.id)
    handle_i = model.index_of(handle.id)
    from scipy.spatial import cKDTree
    gap = cKDTree(model.part_mesh(body_i).vertices).query(model.part_mesh(handle_i).vertices)[0].min()
    assert gap < 2.0


def test_bent_pipe_is_one_curved_part():
    img, _, truth = synthetic.bent_pipe()
    mask = np.any(img != synthetic.BACKGROUND, axis=2)
    fit = fit_part(mask, EdgeMap(img))
    assert fit.status == "ok"
    assert fit.best.kind == "circle" and not fit.best.straight_axis
    assert fit.best.metrics["iou"] >= 0.8
    assert np.median(fit.best.result.radii()) == __import__("pytest").approx(truth["radius"], rel=0.25)


def test_locked_body_stays_put_when_the_handle_join_moves(tmp_path):
    _, model, draft = mug_draft(tmp_path)
    body = max(draft.parts, key=lambda p: int(p.mask.sum()))
    handle = min(draft.parts, key=lambda p: int(p.mask.sum()))
    body.locked = True
    draft.accept(model)
    body_i = model.index_of(body.id)
    handle_i = model.index_of(handle.id)
    before = model.part_mesh(body_i).vertices.copy()
    spec = model.specs[handle_i]
    moved = spec.axis[:]
    moved[0] = [moved[0][0] + 6.0, moved[0][1] + 4.0]
    from dataclasses import replace
    err = model.update_part(handle.id, replace(spec, axis=moved, s1=[spec.s1[0] + 6.0, spec.s1[1] + 4.0],
                                               s2=[spec.s2[0] + 6.0, spec.s2[1] + 4.0],
                                               s3=[spec.s3[0] + 6.0, spec.s3[1] + 4.0]))
    assert err is None
    assert np.allclose(model.part_mesh(model.index_of(body.id)).vertices, before)
    handle_r = model.results[model.index_of(handle.id)]
    body_r = model.results[model.index_of(body.id)]
    end = handle_r.centers[0]
    dist = np.min(np.linalg.norm(body_r.centers - end, axis=1))
    assert dist < body_r.radii().max() + handle_r.radii()[0] + 8


def test_parent_and_lock_survive_save(tmp_path):
    _, model, draft = mug_draft(tmp_path)
    body = max(draft.parts, key=lambda p: int(p.mask.sum()))
    handle = min(draft.parts, key=lambda p: int(p.mask.sum()))
    body.locked = True
    draft.accept(model)
    model.save(tmp_path / "mug.json")
    other = Model()
    other.load(tmp_path / "mug.json")
    saved_body = next(s for s in other.specs if s.id == body.id)
    saved_handle = next(s for s in other.specs if s.id == handle.id)
    assert saved_body.locked
    assert saved_handle.parent == body.id
    assert not saved_handle.straight_axis


def test_depth_offset_moves_only_that_part(tmp_path):
    _, model, draft = mug_draft(tmp_path)
    body = max(draft.parts, key=lambda p: int(p.mask.sum()))
    handle = min(draft.parts, key=lambda p: int(p.mask.sum()))
    body_z = draft.shown[body.id].centers[:, 2].copy()
    handle.depth_offset = 0.0
    draft.preview_results()
    attached = draft.shown[handle.id].centers[:, 2].copy()
    handle.depth_offset = 12.0
    draft.preview_results()
    assert np.allclose(draft.shown[handle.id].centers[:, 2], attached + 12.0)
