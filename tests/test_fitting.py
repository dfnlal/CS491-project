"""Inferring a straight part's strokes from its image region, and ranking
the readings (NFR11: sizes within 10% of the truth)."""

import time

import cv2
import numpy as np
import pytest

from threesweep import synthetic
from threesweep.edges import EdgeMap
from threesweep.fitting import fit_part
from threesweep.geometry import project
from threesweep.model import Model, PartSpec
from threesweep.scoring import ScoreWeights, metrics, rank, rasterize
from threesweep.sweep import build_primitive


def foreground(img):
    return np.any(img != synthetic.BACKGROUND, axis=2)


def single(name):
    img, _, _ = getattr(synthetic, name)()
    return img, foreground(img), None


def scene_part(scene_name, part_name):
    scene = synthetic.SCENES[scene_name]()
    part = scene.part(part_name)
    others = [p.visible_mask for p in scene.parts if p is not part]
    return scene.image, part.visible_mask, np.any(others, axis=0) if others else None


CASES = {
    "cylinder": lambda: single("cylinder"),
    "cone": lambda: single("cone"),
    "box": lambda: single("box"),
    "bottle body": lambda: scene_part("bottle_with_cap", "body"),
    "bottle cap": lambda: scene_part("bottle_with_cap", "cap"),
    "crate": lambda: scene_part("crate", "crate"),
}
# Round parts: radius at the top, radius at the bottom, image length between the end centers.
ROUND_TRUTH = {
    "cylinder": (50, 50, 230),
    "cone": (60, 30, 230),
    "bottle body": (60, 60, 250),
    "bottle cap": (25, 25, 50),
}
BOX_TRUTH = {"box": (120, 150, 80), "crate": (160, 110, 120)}


def fit(name):
    img, mask, exclude = CASES[name]()
    return fit_part(mask, EdgeMap(img), exclude), mask


def length_2d(result):
    return float(np.linalg.norm(np.diff(result.centers[:, :2], axis=0), axis=1).sum())


def runs_down(result):
    """The profile is at the top of the image and the axis runs down."""
    ends = project(result.centers[[0, -1]])
    return ends[0, 1] < ends[1, 1]


@pytest.mark.parametrize("name", sorted(ROUND_TRUTH))
def test_round_parts_are_found_with_their_size(name):
    result_fit, _ = fit(name)
    best = result_fit.best
    assert result_fit.status == "ok"
    assert best.kind == "circle" and best.straight_axis
    assert best.metrics["iou"] >= 0.9
    r_top, r_bottom, length = ROUND_TRUTH[name]
    r = best.result.radii()
    assert r[0] == pytest.approx(r_top, rel=0.1)
    assert r[-1] == pytest.approx(r_bottom, rel=0.1)
    assert length_2d(best.result) == pytest.approx(length, rel=0.1)
    # the visible rim (the top) is the profile, as an artist would draw it
    assert runs_down(best.result)


def test_cone_is_linear_and_cylinder_constant():
    assert fit("cone")[0].best.radius_mode == "linear"
    assert fit("cylinder")[0].best.radius_mode == "constant"


@pytest.mark.parametrize("name", sorted(BOX_TRUTH))
def test_boxes_are_found_with_their_size(name):
    result_fit, _ = fit(name)
    best = result_fit.best
    assert best.kind == "rect" and best.straight_axis
    assert best.metrics["iou"] >= 0.9
    res = best.result
    shape = res.profile.shape * np.median(res.scales)
    sides = np.linalg.norm(np.roll(shape, -1, axis=0) - shape, axis=1)
    dims = sorted([sides[0], sides[1], res.length()])
    assert dims == pytest.approx(sorted(BOX_TRUTH[name]), rel=0.1)
    # the visible face is the top one, so the box leans the right way
    assert runs_down(res)


@pytest.mark.parametrize("name", sorted(CASES))
def test_round_and_box_are_not_confused(name):
    """The best reading of the other kind scores clearly lower."""
    result_fit, _ = fit(name)
    best = result_fit.best
    other = [c for c in result_fit.candidates if c.kind != best.kind]
    assert best.kind == ("rect" if name in BOX_TRUTH else "circle")
    assert all(c.score < best.score for c in other)


def test_fitting_one_part_is_fast():
    img, mask, exclude = CASES["bottle body"]()
    edge_map = EdgeMap(img)
    fit_part(mask, edge_map, exclude)  # warm up
    times = []
    for _ in range(3):
        t = time.perf_counter()
        fit_part(mask, edge_map, exclude)
        times.append(time.perf_counter() - t)
    assert min(times) < 0.5


def test_nothing_to_fit_is_unresolved():
    img, _, _ = synthetic.cylinder()
    edge_map = EdgeMap(img)
    empty = np.zeros(img.shape[:2], bool)
    assert fit_part(empty, edge_map).status == "unresolved"
    dot = empty.copy()
    dot[200:205, 200:205] = True
    result = fit_part(dot, edge_map)
    assert result.status == "unresolved" and result.best is None


def test_fitted_part_is_added_like_a_drawn_one(tmp_path):
    scene = synthetic.crate()
    cv2.imwrite(str(tmp_path / "crate.png"), scene.image)
    model = Model()
    model.load_image(tmp_path / "crate.png")
    best = fit_part(scene.parts[0].visible_mask, model.edge_map).best
    model.add_part(PartSpec(**best.spec_fields(), source="proposed"))
    assert model.results[0].kind == "rect"
    assert np.allclose(model.results[0].centers[:, :2], best.result.centers[:, :2])


# --- scoring ------------------------------------------------------------------


def test_rasterized_part_covers_its_image():
    img, strokes, _ = synthetic.cylinder()
    res = build_primitive(strokes["kind"], strokes["s1"], strokes["s2"], strokes["s3"], strokes["axis"], EdgeMap(img))
    pred, mask = rasterize(res, img.shape), foreground(img)
    # the drawn axis stops 10 px short of the bottom rim
    assert (pred & mask).sum() / (pred | mask).sum() > 0.9
    assert not (pred & ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).any()


def test_parts_in_front_do_not_count_against_a_part():
    scene = synthetic.bottle_with_cap()
    body, cap = scene.part("body"), scene.part("cap")
    s = body.strokes
    res = build_primitive(s["kind"], s["s1"], s["s2"], s["s3"], s["axis"], EdgeMap(scene.image))
    hidden = metrics(res, body.visible_mask)
    seen = metrics(res, body.visible_mask, exclude=cap.visible_mask)
    assert seen["iou"] > hidden["iou"]
    assert seen["boundary"] < hidden["boundary"]


def test_status_follows_the_weights():
    img, mask, _ = CASES["cylinder"]()
    edge_map = EdgeMap(img)
    candidates = fit_part(mask, edge_map).candidates
    assert rank(candidates, mask, edges=edge_map.fine_edges())[1] == "ok"
    # a box reading within the margin asks for a look
    assert rank(candidates, mask, weights=ScoreWeights(review_margin=1.0))[1] == "review"
    assert rank(candidates, mask, weights=ScoreWeights(min_iou=0.999))[1] == "unresolved"
    assert rank([], mask)[1] == "unresolved"
