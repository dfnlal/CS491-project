"""Surface attachments: two joins, two targets, one join, and no join."""

import copy

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from threesweep.attachments import _hermite_end, resolve_attachments
from threesweep.draft import Draft, ProposedPart
from threesweep.edges import EdgeMap
from threesweep.geometry import normalize, project
from threesweep.mesh import primitive_mesh
from threesweep.model import Model, PartSpec, new_part_id
from threesweep.synthetic import BACKGROUND, bent_pipe, mug_parts


def _part(mask, color=0):
    return ProposedPart(id=new_part_id(), mask=mask, color=color)


def _fit(image, masks):
    edge = EdgeMap(image)
    parts = [_part(mask, i) for i, mask in enumerate(masks)]
    draft = Draft(parts)
    for i, a in enumerate(parts):
        a.contacts = [b.id for j, b in enumerate(parts) if j != i]
    draft.assign_parents()
    for part in parts:
        draft.fit(part, edge)
    draft.preview_results()
    return draft, edge


def _bands(body, child):
    grown = cv2.dilate(child.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    touch = grown & body
    count, labels = cv2.connectedComponents(touch.astype(np.uint8), 8)
    bands = []
    for label in range(1, count):
        ys, xs = np.nonzero(labels == label)
        if len(xs) < 3:
            continue
        bands.append((float(xs.mean()), float(ys.min()), float(ys.max()), float(ys.mean())))
    return bands


def _end_report(part, name, parent_result):
    att = getattr(part, f"attach_{name}")
    result = part.chosen_candidate.result
    index = 0 if name == "start" else -1
    radius = float(result.radii()[index])
    seam = np.asarray(att["seam"], float)
    tangent = normalize(np.asarray(att["tangent"], float))
    into = normalize(np.asarray(att["into"], float))
    ring = project(result.rings()[index])
    normal = np.array([-tangent[1], tangent[0]])
    rel = (ring - ring.mean(axis=0)) @ normal
    sides = (ring[int(np.argmax(rel))], ring[int(np.argmin(rel))])
    side_err = 0.0
    half = 0.5 * float(att["span"])
    for side in sides:
        offset = side - seam
        along = abs(float(offset @ tangent))
        across = abs(float(offset @ normal))
        side_err = max(side_err, max(0.0, along - half) + across)
    axis = np.asarray(part.chosen_candidate.axis, float)
    arrival = axis[0] - axis[1] if index == 0 else axis[-1] - axis[-2]
    align = float(np.dot(normalize(arrival), into))
    parent_verts, _ = primitive_mesh(parent_result)
    gap = cKDTree(parent_verts).query(result.rings()[index])[0]
    return {
        "radius": radius,
        "seam_err": side_err / radius,
        "align": align,
        "gap": float(np.median(gap)) / radius,
        "seam_y": float(seam[1]),
    }


def test_default_mug_has_two_distinct_seated_joins():
    scene = mug_parts()
    body = scene.part("body").visible_mask
    handle = scene.part("handle").visible_mask
    bands = _bands(body, handle)
    assert len(bands) == 2
    draft, _ = _fit(scene.image, [body, handle])
    cup = max(draft.parts, key=lambda p: int(p.mask.sum()))
    grip = min(draft.parts, key=lambda p: int(p.mask.sum()))
    assert grip.attach_start["state"] == "attached"
    assert grip.attach_end["state"] == "attached"
    assert grip.attach_start["target"] == grip.attach_end["target"] == cup.id
    assert abs(grip.attach_start["seam"][1] - grip.attach_end["seam"][1]) > 100
    shown = draft.shown[cup.id]
    for name in ("start", "end"):
        report = _end_report(grip, name, shown)
        assert report["align"] > 0.94
        assert report["seam_err"] < 0.35
        assert report["gap"] < 0.6


def test_scaled_mug_uses_the_same_relative_tolerances():
    scene = mug_parts(
        size=(780, 660),
        body=(180, 450, 135, 540),
        handle_center=(450, 338),
        handle_radius=(105, 120),
        thickness=42,
    )
    body = scene.part("body").visible_mask
    handle = scene.part("handle").visible_mask
    draft, _ = _fit(scene.image, [body, handle])
    cup = max(draft.parts, key=lambda p: int(p.mask.sum()))
    grip = min(draft.parts, key=lambda p: int(p.mask.sum()))
    shown = draft.shown[cup.id]
    for name in ("start", "end"):
        report = _end_report(grip, name, shown)
        assert report["align"] > 0.94
        assert report["seam_err"] < 0.35
        assert report["gap"] < 0.6


@pytest.mark.parametrize("rotation", [0, 28])
def test_noisy_contact_mask_uses_the_visible_support_wall(rotation):
    scene = mug_parts()
    body = scene.part("body").visible_mask.copy()
    handle = scene.part("handle").visible_mask.copy()
    h, w = body.shape
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), rotation, 1.0)
    def rotate_mask(mask):
        return cv2.warpAffine(mask.astype(np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST) > 0

    image = cv2.warpAffine(scene.image, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
    draft, edges = _fit(image, [rotate_mask(body), rotate_mask(handle)])
    support, child = draft.parts
    assert not child.chosen_candidate.straight_axis
    y, x = np.indices(body.shape)
    # A mask bleeds a few pixels into the handle at opposite corners.
    # The long exposed wall still gives its orientation in both cases.
    for wall_x, top, bottom, center in _bands(body, handle):
        bleed = handle & (y >= top) & (y <= bottom) & (x <= wall_x + 2 + 0.1 * (y - center))
        body[bleed] = True
        handle[bleed] = False
    # Isolate the join refit from the upstream straight/curved classifier.
    support.mask, child.mask = rotate_mask(body), rotate_mask(handle)
    assert resolve_attachments(draft, child, edges)
    draft.preview_results()
    wall_normal = transform[:, 0]
    for idx, att in [(0, child.attach_start), (-1, child.attach_end)]:
        assert att["state"] == "attached"
        ring = project(draft.shown[child.id].rings()[idx])
        _, _, directions = np.linalg.svd(ring - ring.mean(axis=0), full_matrices=False)
        assert abs(directions[0] @ wall_normal) < np.sin(np.radians(1.0))


def test_terminal_blend_is_independent_of_axis_order():
    path = np.column_stack((np.arange(9) * 3.0, np.sin(np.arange(9) / 2)))
    forward, reverse = path.copy(), path[::-1].copy()
    tip, into = np.array([-1., 1.]), normalize(np.array([-1., -0.15]))
    _hermite_end(forward, 0, tip, into, 14)
    _hermite_end(reverse, len(reverse) - 1, tip, into, 14)
    np.testing.assert_allclose(forward, reverse[::-1])
    assert np.all(np.diff(forward[:, 0]) > 0)
    np.testing.assert_allclose(normalize(forward[0] - forward[1]), into)


def _paint(mask, color, image):
    """Flat fill with a round highlight, so a tube is not read as a box."""
    if not mask.any():
        return mask
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    peak = max(float(dt.max()), 1.0)
    shade = 0.45 + 0.55 * (dt / peak)
    for channel, value in enumerate(color):
        plane = image[:, :, channel]
        plane[mask] = np.clip(value * shade[mask], 0, 255).astype(np.uint8)
    return mask


def _bar_scene(kind):
    h, w = 360, 520
    image = np.full((h, w, 3), BACKGROUND, np.uint8)
    left = np.zeros((h, w), np.uint8)
    right = np.zeros((h, w), np.uint8)
    bar = np.zeros((h, w), np.uint8)
    cv2.rectangle(left, (30, 42), (110, 318), 1, -1)
    cv2.ellipse(left, (70, 42), (40, 12), 0, 0, 360, 1, -1)
    cv2.ellipse(left, (70, 318), (40, 12), 0, 0, 360, 1, -1)
    cv2.rectangle(right, (400, 62), (480, 298), 1, -1)
    cv2.ellipse(right, (440, 62), (40, 12), 0, 0, 360, 1, -1)
    cv2.ellipse(right, (440, 298), (40, 12), 0, 0, 360, 1, -1)
    if kind == "oblique":
        # Rounded caps touch the post faces. The posts themselves stay intact.
        cv2.line(bar, (122, 78), (388, 242), 1, 22)
    elif kind == "one":
        cv2.line(bar, (110, 180), (300, 180), 1, 22)
        right[:] = 0
    elif kind == "cross":
        cv2.line(bar, (20, 180), (500, 180), 1, 22)
        right[:] = 0
    elif kind == "graze":
        # Arrives along the post face, so the join is ambiguous.
        cv2.line(bar, (112, 220), (200, 80), 1, 16)
        right[:] = 0
    left, right, bar = left > 0, right > 0, bar > 0
    left_vis, right_vis, bar_vis = left.copy(), right.copy(), bar.copy()
    if kind == "cross":
        left_vis &= ~bar
    elif kind == "oblique":
        bar_vis &= ~left
        bar_vis &= ~right
    else:
        bar_vis &= ~left
        bar_vis &= ~right
    _paint(left_vis, (40, 40, 180), image)
    _paint(right_vis, (40, 40, 160), image)
    _paint(bar_vis, (40, 80, 180), image)
    masks = [m for m in (left_vis, right_vis, bar_vis) if m.any()]
    return image, masks


def test_oblique_bar_attaches_to_two_different_supports():
    image, masks = _bar_scene("oblique")
    draft, edge = _fit(image, masks)
    bar = min(draft.parts, key=lambda p: int(p.mask.sum()))
    assert bar.chosen_candidate is not None
    if bar.chosen_candidate.kind != "circle":
        draft.apply_override(bar, edge, kind="circle")
        draft.seat_joins(bar, edge)
        draft.preview_results()
    assert bar.chosen_candidate.kind == "circle"
    assert bar.attach_start.get("state") == "attached"
    assert bar.attach_end["state"] == "attached"
    assert bar.attach_start["target"] != bar.attach_end["target"]
    for name in ("start", "end"):
        into = normalize(np.asarray(bar.__getattribute__(f"attach_{name}")["into"], float))
        axis = np.asarray(bar.chosen_candidate.axis, float)
        arrival = axis[0] - axis[1] if name == "start" else axis[-1] - axis[-2]
        assert float(np.dot(normalize(arrival), into)) > 0.7
    # Moving one support updates the end attached to it.
    moved_id = bar.attach_start["target"]
    other_id = bar.attach_end["target"]
    support = draft.part(moved_id)
    before_other = list(bar.attach_end["seam"])
    before_moved = list(bar.attach_start["seam"])
    shift = np.array([12.0, 0.0])
    shifted = np.zeros_like(support.mask)
    shifted[:, 12:] = support.mask[:, :-12]
    support.mask = shifted
    cand = support.chosen_candidate
    cand.axis = [tuple(np.asarray(p, float) + shift) for p in cand.axis]
    cand.s1 = tuple(np.asarray(cand.s1, float) + shift)
    cand.s2 = tuple(np.asarray(cand.s2, float) + shift)
    cand.s3 = tuple(np.asarray(cand.s3, float) + shift)
    from threesweep.sweep import build_primitive
    cand.result = build_primitive(cand.kind, cand.s1, cand.s2, cand.s3, cand.axis, None, cand.options())
    draft.follow_children(support, None)
    assert bar.attach_start["target"] == moved_id
    assert bar.attach_end["target"] == other_id
    assert abs(bar.attach_start["seam"][0] - before_moved[0]) > 4.0
    assert abs(bar.attach_end["seam"][0] - before_other[0]) < 4.0


def test_one_end_attaches_and_a_free_pipe_does_not():
    image, masks = _bar_scene("one")
    draft, _ = _fit(image, masks)
    bar = min(draft.parts, key=lambda p: int(p.mask.sum()))
    states = {bar.attach_start["state"], bar.attach_end["state"]}
    assert "attached" in states
    assert "free" in states
    pipe, _, _ = bent_pipe()
    mask = np.any(pipe != BACKGROUND, axis=2)
    draft, _ = _fit(pipe, [mask])
    part = draft.parts[0]
    assert part.attach_start.get("state", "free") == "free"
    assert part.attach_end.get("state", "free") == "free"
    assert part.parent == ""


def test_a_bar_that_crosses_another_part_stays_free():
    image, masks = _bar_scene("cross")
    draft, edge = _fit(image, masks)

    def width(part):
        xs = np.nonzero(part.mask)[1]
        return int(xs.max() - xs.min())

    bar = max(draft.parts, key=width)
    if bar.chosen_candidate is None or bar.chosen_candidate.kind != "circle":
        draft.apply_override(bar, edge, kind="circle")
        draft.seat_joins(bar, edge)
    assert bar.attach_start.get("state", "free") == "free"
    assert bar.attach_end.get("state", "free") == "free"


def test_a_grazing_end_is_reviewable_or_free():
    image, masks = _bar_scene("graze")
    draft, _ = _fit(image, masks)
    bar = min(draft.parts, key=lambda p: int(p.mask.sum()))
    near = bar.attach_start if bar.attach_start.get("target") else bar.attach_end
    assert near.get("state") in ("review", "free", "proposed")
    assert near.get("state") != "attached"


def test_reversing_the_axis_keeps_a_pin_on_the_same_seam():
    scene = mug_parts()
    draft, edge = _fit(scene.image, [scene.part("body").visible_mask, scene.part("handle").visible_mask])
    grip = min(draft.parts, key=lambda p: int(p.mask.sum()))
    grip.pin_start = True
    upper = min(grip.attach_start["seam"][1], grip.attach_end["seam"][1])
    grip.chosen_candidate.axis = list(reversed(grip.chosen_candidate.axis))
    assert resolve_attachments(draft, grip, edge)
    pinned = grip.attach_start if grip.pin_start else grip.attach_end
    assert pinned["state"] == "attached"
    assert abs(pinned["seam"][1] - upper) < 30 or abs(pinned.get("at", pinned["seam"])[1] - upper) < 40


def test_pin_drag_lock_save_and_reopen(tmp_path):
    scene = mug_parts()
    draft, _ = _fit(scene.image, [scene.part("body").visible_mask, scene.part("handle").visible_mask])
    cup = max(draft.parts, key=lambda p: int(p.mask.sum()))
    grip = min(draft.parts, key=lambda p: int(p.mask.sum()))
    cup.locked = True
    grip.pin_end = True
    before = np.asarray(grip.chosen_candidate.axis[-1], float).copy()
    from threesweep.draft import reshape_axis
    axis = np.asarray(grip.chosen_candidate.axis, float)
    moved = reshape_axis(axis, 0, axis[0] + np.array([0.0, -12.0]), False, True)
    assert np.allclose(moved[-1], before)
    grip.chosen_candidate.axis = [tuple(p) for p in moved]
    model = Model()
    path = tmp_path / "mug.png"
    cv2.imwrite(str(path), scene.image)
    model.load_image(path)
    draft.accept(model)
    model.save(tmp_path / "mug.json")
    other = Model()
    other.load(tmp_path / "mug.json")
    saved = next(s for s in other.specs if s.id == grip.id)
    assert saved.parent == cup.id
    assert saved.pin_end
    assert saved.attach_start["target"] == cup.id
    assert saved.attach_end["target"] == cup.id
    body = other.part_mesh(other.index_of(cup.id)).vertices
    assert np.allclose(body, model.part_mesh(model.index_of(cup.id)).vertices)


def test_legacy_project_loads_without_inventing_anchors():
    spec = PartSpec.from_dict({
        "kind": "circle",
        "s1": [0.0, 0.0],
        "s2": [10.0, 0.0],
        "s3": [5.0, 4.0],
        "axis": [[5.0, 0.0], [5.0, 40.0]],
        "parent": "body",
        "pin_start": True,
    })
    assert spec.parent == "body" and spec.pin_start
    assert spec.attach_start == {} and spec.attach_end == {}


def test_a_failed_join_solve_keeps_the_previous_sweep():
    scene = mug_parts()
    draft, edge = _fit(scene.image, [scene.part("body").visible_mask, scene.part("handle").visible_mask])
    grip = min(draft.parts, key=lambda p: int(p.mask.sum()))
    saved_axis = copy.deepcopy(grip.chosen_candidate.axis)
    saved_result = copy.deepcopy(grip.chosen_candidate.result)
    import threesweep.attachments as attachments
    real = attachments.build_primitive

    def fail(*_args, **_kwargs):
        raise ValueError("cannot build")

    attachments.build_primitive = fail
    try:
        assert resolve_attachments(draft, grip, edge) is False
    finally:
        attachments.build_primitive = real
    assert grip.chosen_candidate.axis == saved_axis
    assert np.allclose(grip.chosen_candidate.result.centers, saved_result.centers)
