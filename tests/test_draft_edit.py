"""Correcting a draft before it is accepted: override, split, and handle drag."""

import cv2
import numpy as np
import pytest

from threesweep import synthetic
from threesweep.draft import Draft, ProposedPart, label_point, split_mask
from threesweep.foreground import resolve_foreground
from threesweep.model import Model, new_part_id
from threesweep.proposals import propose_parts
from test_proposals import FakePartSegmenter


def loaded(tmp_path, name, scene):
    path = tmp_path / f"{name}.png"
    cv2.imwrite(str(path), scene.image)
    model = Model()
    model.load_image(path)
    return model


def crate_draft(tmp_path):
    scene = synthetic.crate()
    model = loaded(tmp_path, "crate", scene)
    fg = resolve_foreground(scene.image)
    props = propose_parts(scene.image, fg.mask, FakePartSegmenter(scene), model.edge_map)
    draft = Draft.from_proposals(props, model)
    part = draft.parts[0]
    draft.fit(part, model.edge_map)
    return scene, model, draft, part


def test_override_changes_kind_and_survives_save(tmp_path):
    scene, model, draft, part = crate_draft(tmp_path)
    assert part.chosen_candidate.kind == "rect"
    draft.apply_override(part, model.edge_map, kind="circle")
    assert part.chosen_candidate.kind == "circle"
    draft.accept(model)
    model.save(tmp_path / "crate.json")
    other = Model()
    other.load(tmp_path / "crate.json")
    assert other.specs[0].kind == "circle"


def test_crate_box_fit_matches_truth(tmp_path):
    scene, model, draft, part = crate_draft(tmp_path)
    draft.apply_override(part, model.edge_map, kind="rect")
    assert part.chosen_candidate.kind == "rect"
    res = part.chosen_candidate.result
    shape = res.profile.shape * np.median(res.scales)
    sides = np.linalg.norm(np.roll(shape, -1, axis=0) - shape, axis=1)
    dims = sorted([sides[0], sides[1], res.length()])
    truth = scene.parts[0].truth
    assert dims == pytest.approx(sorted([truth["width"], truth["height"], truth["depth"]]), rel=0.1)


def test_split_of_a_fused_bottle_yields_two_parts():
    scene = synthetic.bottle_with_cap()
    body, cap = scene.part("body"), scene.part("cap")
    fused = body.full_mask | cap.full_mask
    pieces = split_mask(fused, [(140, 170), (280, 170)], width=5)
    assert len(pieces) >= 2
    matched = set()
    for piece in pieces[:2]:
        body_iou = (piece & body.full_mask).sum() / max(int(piece.sum()), 1)
        cap_iou = (piece & cap.full_mask).sum() / max(int(piece.sum()), 1)
        matched.add("body" if body_iou >= cap_iou else "cap")
        assert max(body_iou, cap_iou) > 0.7
    assert matched == {"body", "cap"}


def test_handle_drag_changes_only_that_part(tmp_path):
    scene = synthetic.bottle_with_cap()
    model = loaded(tmp_path, "bottle", scene)
    fg = resolve_foreground(scene.image)
    props = propose_parts(scene.image, fg.mask, FakePartSegmenter(scene, fuse_first=3), model.edge_map)
    draft = Draft.from_proposals(props, model)
    for part in draft.parts:
        draft.fit(part, model.edge_map)
    draft.preview_results()
    small = min(draft.parts, key=lambda p: int(p.mask.sum()))
    other = max(draft.parts, key=lambda p: int(p.mask.sum()))
    before_other = draft.shown[other.id].centers.copy()
    before = np.array(small.chosen_candidate.s1, float)
    small.chosen_candidate.s1 = tuple(before + (8, 0))
    assert draft.rebuild(small, model.edge_map)
    draft.preview_results()
    assert small.edited
    assert not np.allclose(small.chosen_candidate.s1, before)
    assert np.allclose(draft.shown[other.id].centers, before_other)
    draft.accept(model)
    saved = next(s for s in model.specs if s.id == small.id)
    assert saved.s1 == [float(v) for v in small.chosen_candidate.s1]


def test_unresolved_blocks_accept_until_excluded():
    mask = np.zeros((80, 80), bool)
    mask[20:60, 20:60] = True
    part = ProposedPart(
        id=new_part_id(), mask=mask, color=0, status="unresolved",
        fitted=True, anchor=label_point(mask),
    )
    draft = Draft([part])
    assert draft.blocks_accept()
    part.prev_status = part.status
    part.status = "excluded"
    assert not draft.blocks_accept()
    part.status = part.prev_status
    assert draft.blocks_accept()
    # a drawn sweep clears the block
    part.status = "ok"
    part.candidates = [type("C", (), {"result": object()})()]
    part.chosen = 0
    assert not draft.blocks_accept()
