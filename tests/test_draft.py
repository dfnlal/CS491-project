"""Draft of proposed parts: order, attachment, and accepting as one undo step."""

import time

import cv2
import numpy as np
import pytest

from threesweep import synthetic
from threesweep.draft import Draft, part_caption
from threesweep.edges import EdgeMap
from threesweep.foreground import resolve_foreground
from threesweep.model import Model
from threesweep.proposals import propose_parts
from test_proposals import FakePartSegmenter


def bottle_draft(tmp_path, fuse_first=3):
    scene = synthetic.bottle_with_cap()
    path = tmp_path / "bottle.png"
    cv2.imwrite(str(path), scene.image)
    model = Model()
    model.load_image(path)
    fg = resolve_foreground(scene.image)
    props = propose_parts(scene.image, fg.mask, FakePartSegmenter(scene, fuse_first), model.edge_map)
    draft = Draft.from_proposals(props, model)
    for part in draft.parts:
        draft.fit(part, model.edge_map)
    draft.preview_results()
    return scene, model, draft


def test_bottle_draft_has_two_round_parts_and_attaches(tmp_path):
    scene, model, draft = bottle_draft(tmp_path)
    assert len(draft.parts) == 2
    assert all(p.chosen_candidate.kind == "circle" and p.status == "ok" for p in draft.parts)
    body = max(draft.parts, key=lambda p: p.mask.sum())
    cap = min(draft.parts, key=lambda p: p.mask.sum())
    assert draft.attachment_order()[0] is body
    assert cap.id in body.contacts and body.id in cap.contacts
    assert "round section" in part_caption(body, 1)
    body_r, cap_r = (draft.shown[body.id], draft.shown[cap.id])
    # the cap's lower end sits on the body, in depth too
    assert abs(cap_r.centers[-1, 2] - body_r.centers[0, 2]) < 8 or abs(cap_r.centers[0, 2] - body_r.centers[0, 2]) < 8


def test_accept_is_one_undo_and_survives_save(tmp_path):
    _, model, draft = bottle_draft(tmp_path)
    ids = [p.id for p in draft.attachment_order()]
    colors = [p.color for p in draft.attachment_order()]
    added = draft.accept(model)
    assert added == ids
    assert [s.id for s in model.specs] == ids
    assert [s.color for s in model.specs] == colors
    assert all(s.source == "proposed" and s.mask for s in model.specs)
    model.save(tmp_path / "bottle.json")
    other = Model()
    other.load(tmp_path / "bottle.json")
    assert [s.id for s in other.specs] == ids
    assert [s.color for s in other.specs] == colors
    assert np.allclose(other.results[0].centers, model.results[0].centers, atol=1e-6)
    assert model.undo()
    assert model.specs == [] and model.results == []


def test_excluded_part_is_not_accepted(tmp_path):
    _, model, draft = bottle_draft(tmp_path)
    keep, skip = draft.parts
    skip.status = "excluded"
    added = draft.accept(model)
    assert added == [keep.id]
    assert len(model.specs) == 1


def test_draft_of_two_parts_is_fast(tmp_path):
    scene = synthetic.bottle_with_cap()
    path = tmp_path / "bottle.png"
    cv2.imwrite(str(path), scene.image)
    model = Model()
    model.load_image(path)
    fg = resolve_foreground(scene.image)
    seg = FakePartSegmenter(scene, fuse_first=3)
    start = time.perf_counter()
    props = propose_parts(scene.image, fg.mask, seg, model.edge_map)
    draft = Draft.from_proposals(props, model)
    for part in draft.parts:
        draft.fit(part, model.edge_map)
    assert time.perf_counter() - start < 5.0


def test_crate_draft_is_one_box(tmp_path):
    scene = synthetic.crate()
    cv2.imwrite(str(tmp_path / "crate.png"), scene.image)
    model = Model()
    model.load_image(tmp_path / "crate.png")
    fg = resolve_foreground(scene.image)
    props = propose_parts(scene.image, fg.mask, FakePartSegmenter(scene), EdgeMap(scene.image))
    draft = Draft.from_proposals(props, model)
    draft.fit(draft.parts[0], model.edge_map)
    assert len(draft.parts) == 1
    assert draft.parts[0].chosen_candidate.kind == "rect"
    assert draft.parts[0].status == "ok"
