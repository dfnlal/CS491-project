"""Swept parts that get their depth and texture from the other photos, with few common points."""

import json

import cv2
import numpy as np
import pytest
import trimesh
from PyQt6.QtCore import Qt

from test_app import mouse, qapp  # noqa: F401
from test_base_sweep import drag
from test_multiview import CAMERAS, click, key, marks, opened, spot, volume  # noqa: F401
from threesweep.adjust import editable_outline, fit_part, place_photos, with_outline, without_corrections
from threesweep.edges import EdgeMap
from threesweep.files import work_state
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders
from threesweep.mesh import primitive_mesh
from threesweep.model import Model, PartSpec
from threesweep.multiview import MultiView
from threesweep.multiview_window import ADJUST
from threesweep.refine import ACROSS, part_pixels, placed

COLORS = {"front": (60, 60, 200), "right": (60, 190, 60), "back": (200, 90, 60), "left": (40, 200, 220)}
MIDDLE, TOP, BOTTOM = 220, -60, -460
# half sizes at the top and the bottom: wide from the front, narrow from the side
HALF = {0: (80, 60), 2: (35, 50)}


def photo(view, half=HALF, seed=0):
    """A body on a background that is brighter to one side, with a strip on the body to mislead the edge search."""
    rng = np.random.default_rng(seed)
    camera, k = CAMERAS[view], ACROSS[view][0]
    shift = np.array({"right": (700, 60), "back": (1000, 60)}.get(view, (0, 0)), float)  # into the picture
    # Enough contrast in front to sweep along the edges; hardly any in the others.
    light = (225, 250) if view == "front" else (120, 180)
    img = np.linspace(*light, 800)[None, :, None] * np.ones((760, 1, 3))

    def fill(width, color, y=(TOP, BOTTOM)):
        middle = MIDDLE if k == 0 else 0
        t = [(v - TOP) / (BOTTOM - TOP) for v in y]
        w = [width * (half[k][0] * (1 - s) + half[k][1] * s) for s in t]
        p = np.array([(middle - w[0], y[0]), (middle + w[0], y[0]), (middle + w[1], y[1]), (middle - w[1], y[1])])
        pixels = camera.project(np.column_stack([p[:, 0], p[:, 1], p[:, 0]])) + shift
        cv2.fillConvexPoly(img, np.rint(pixels * 16).astype(np.int32), color, cv2.LINE_AA, 4)

    fill(1.0, COLORS[view])
    fill(0.6, tuple(0.8 * c for c in COLORS[view]), (-200, -300))
    return np.clip(cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8), shift


def mark(view, p):
    return (CAMERAS[view].project(np.array(p, float)) + photo(view)[1]).tolist()


def model_with(tmp_path, kind="rect", views=("right", "back", "left"), half=HALF):
    """The body swept in the front photo only, and two points per photo: in the middle of its top and its bottom."""
    model = Model()
    for view in ("front", *views):
        cv2.imwrite(str(tmp_path / f"{view}.png"), photo(view, half)[0])
    model.load_image(tmp_path / "front.png")
    model.multiview.photos = {v: str(tmp_path / f"{v}.png") for v in views}
    spots = [(MIDDLE, TOP, 0), (MIDDLE, BOTTOM, 0)]
    model.multiview.points = {i + 1: {v: mark(v, p) for v in ("front", *views)} for i, p in enumerate(spots)}
    a, b = (mark("front", (MIDDLE + s * 80, TOP, 0)) for s in (-1, 1))
    third = [b[0], b[1] - 50] if kind == "rect" else [MIDDLE, a[1] + 6]
    axis = [mark("front", (MIDDLE, y, 0)) for y in (TOP, BOTTOM)]
    model.add_part(PartSpec(kind, a, b, third, axis=axis, straight_axis=True))
    return model


def fitted(model, part=0):
    edges = {v: EdgeMap(cv2.imread(p)) for v, p in model.multiview.photos.items()}
    spec, found, unclear = fit_part(model.multiview.align(), model.specs[part], model.results[part],
                                    {"front": model.edge_map, **edges})
    model.specs[part] = spec
    model.rebuild()
    return found, unclear


def size_at(result, height):
    """Width and depth of a part, at a height."""
    rings = result.rings()
    size, y = np.ptp(rings, axis=1), rings[..., 1].mean(axis=1)
    order = np.argsort(y)
    return np.array([np.interp(height, y[order], size[order, k]) for k in (0, 2)])


def test_two_points_per_photo_are_enough_to_get_the_depth(tmp_path):
    model = model_with(tmp_path)
    found, unclear = fitted(model)
    assert set(found) == {"right", "back", "left"} and not unclear
    result = model.results[0]
    assert result.measured
    for y in (-100, -260, -420):
        t = (y - TOP) / (BOTTOM - TOP)
        expected = [2 * (a * (1 - t) + b * t) for a, b in (HALF[0], HALF[2])]
        assert size_at(result, y) == pytest.approx(expected, rel=0.07)  # the sketch began a little too high
    assert volume(result) == pytest.approx(400 * 4 * (80 * 35 + 60 * 50 + (80 * 50 + 60 * 35) / 2) / 3, rel=0.07)


def test_a_round_part_becomes_oval_if_the_side_says_so(tmp_path):
    model = model_with(tmp_path, "circle", half={0: (80, 60), 2: (50, 38)})
    before = size_at(model.results[0], -260)
    assert before[0] == pytest.approx(before[1])
    fitted(model)
    assert size_at(model.results[0], -260) == pytest.approx([140, 88], rel=0.05)
    assert len(part_colliders(model.results[0], "p")) >= 1


def test_every_side_of_a_fitted_part_has_its_own_photo(tmp_path):
    from test_atlas import side_color

    model = model_with(tmp_path)
    fitted(model)
    mesh = model.part_mesh(0)
    for view, toward in (("front", (0, 0, 1)), ("right", (1, 0, 0)), ("back", (0, 0, -1)), ("left", (-1, 0, 0))):
        assert np.allclose(side_color(model, mesh, toward), COLORS[view], atol=12), view


def test_hollow_parts_lods_and_colliders_of_a_fitted_part(tmp_path):
    model = model_with(tmp_path)
    fitted(model)
    result = model.results[0]
    full = volume(result)
    for level in LOD_LEVELS:
        v, f = primitive_mesh(result, **lod_args(result, level))
        assert trimesh.Trimesh(v, f, process=True).volume == pytest.approx(full, rel=0.06)
    v, f = primitive_mesh(result, hollow=(0.2, "start"))
    hollow = trimesh.Trimesh(v, f, process=True)
    assert hollow.is_watertight and 0.2 * full < hollow.volume < 0.8 * full
    hull = part_colliders(result, "p")[0]
    hull = trimesh.Trimesh(hull.vertices, hull.faces)
    assert hull.is_convex and hull.volume == pytest.approx(full, rel=0.1)


def test_a_line_moved_in_one_photo_changes_only_what_that_photo_shows(tmp_path):
    model = model_with(tmp_path)
    fitted(model)
    before = size_at(model.results[0], -260)
    alignment = model.multiview.align()
    outline = editable_outline(alignment, model.specs[0], model.results[0], "right")
    x = outline[:, 0]
    outline[x > x.mean(), 0] += 10 / CAMERAS["right"].scale
    model.specs[0] = with_outline(model.specs[0], "right", outline)
    model.rebuild()
    assert size_at(model.results[0], -260) == pytest.approx(before + [0, 10], abs=1.5)
    # The opposite photo of one that gave the shape only says where its texture is.
    shape = model.results[0].rings()
    for view in ("left", "back"):
        seen = alignment.project(view, model.results[0].as_drawn(view, shape[5]))
        outline = editable_outline(alignment, model.specs[0], model.results[0], view)
        model.specs[0] = with_outline(model.specs[0], view, outline + [5, 0])
        model.rebuild()
        assert np.allclose(model.results[0].rings(), shape)
        assert np.allclose(alignment.project(view, model.results[0].as_drawn(view, shape[5])), seen + [5, 0], atol=0.1)
    model.specs[0] = without_corrections(model.specs[0])
    model.rebuild()
    assert not model.specs[0].outlines


def test_a_stray_outline_does_not_wreck_the_part(tmp_path):
    model = model_with(tmp_path)
    fitted(model)
    good = model.results[0].rings()
    model.specs[0] = with_outline(model.specs[0], "back", [(5, 5), (30, 5), (30, 9), (5, 9)])
    model.rebuild()
    assert np.allclose(model.results[0].rings(), good)


def test_a_photo_without_edges_is_reported(tmp_path):
    model = model_with(tmp_path, views=("right",))
    cv2.imwrite(str(tmp_path / "right.png"), np.full((760, 800, 3), 128, np.uint8))
    found, unclear = fitted(model)
    assert not found and unclear == ["right"] and not model.specs[0].outlines


def test_fitted_parts_are_saved_and_one_photo_projects_do_not_change(tmp_path):
    model = model_with(tmp_path)
    assert not model.specs[0].outlines and "outlines" not in json.dumps(work_state(model))
    fitted(model)
    model.save(tmp_path / "fit.json")
    again = Model()
    again.load(tmp_path / "fit.json")
    assert set(again.specs[0].outlines) == {"right", "back", "left"}
    assert np.allclose(again.results[0].rings(), model.results[0].rings())


def test_a_handle_is_where_the_cup_is(tmp_path):
    model = model_with(tmp_path)
    start = [mark("front", (MIDDLE + x, y, 0)) for x, y in ((75, -200), (120, -200), (120, -300), (72, -300))]
    model.add_part(PartSpec("circle", [start[0][0], start[0][1] - 8], [start[0][0], start[0][1] + 8], start[0], axis=start))
    model.add_part(PartSpec("circle", [600, 100], [640, 100], [620, 105], axis=[[620, 100], [620, 200]]))
    assert placed(model.results) == [model.results[0].measured, model.results[0].measured, False]
    fitted(model)
    assert placed(model.results) == [True, True, False]


# --- in the window ---------------------------------------------------------


@pytest.fixture
def rocket(opened):  # noqa: F811
    """The rocket's hull swept in the main window, and its tip and its end marked in every photo."""
    win, mv = opened
    a, b = spot("front", -60, 120, 0), spot("front", 60, 120, 0)
    win.model.add_part(PartSpec("circle", list(a), list(b), [spot("front", 0, 0, 0)[0], a[1] + 5],
                                axis=[list(spot("front", 0, 120, 0)), list(spot("front", 0, 690, 0))], straight_axis=True))
    win.parts_changed()
    for s in ((0, 700, 0), (0, 70, 0)):
        for view in ("front", "right"):
            click(mv, view, spot(view, *s))
        key(mv, Qt.Key.Key_Return)
    mv.modes.button(ADJUST).click()
    return win, mv


def test_fitting_correcting_and_undoing_in_the_window(rocket):
    win, mv = rocket
    tool = mv.tools[ADJUST]
    assert tool.part == 0 and win.parts_panel.list.currentRow() == 0
    tool.fit([0])
    assert "right" in win.model.specs[0].outlines
    assert not any(pane.grab().isNull() for pane in mv.panes.values())
    before = [list(p) for p in win.model.specs[0].outlines["right"]]

    outline = tool.outline("right")
    i = int(np.argmax(outline[:, 0]))
    target = outline[i] + [25, 0]
    drag(mv.panes["right"], outline[i], outline[i] + [10, 0], target)  # a point
    assert np.allclose(win.model.specs[0].outlines["right"][i], target)
    wider = np.ptp(win.model.results[0].rings()[..., 2])
    key(mv, Qt.Key.Key_Delete)
    assert len(win.model.specs[0].outlines["right"]) == len(before) - 1
    assert np.ptp(win.model.results[0].rings()[..., 2]) < wider
    win.undo_part()
    win.undo_part()
    assert win.model.specs[0].outlines["right"] == before

    outline = tool.outline("right")
    sides = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
    i = int(np.argmax(sides))
    j = (i + 1) % len(outline)
    middle = 0.5 * (outline[i] + outline[j])
    mouse(mv.panes["right"], "press", middle)  # a whole side
    mouse(mv.panes["right"], "move", middle + [9, 0])
    mouse(mv.panes["right"], "release", middle + [9, 0])
    moved = np.array(win.model.specs[0].outlines["right"])
    assert np.allclose(np.delete(moved, [i, j], axis=0), np.delete(outline, [i, j], axis=0))
    assert not np.allclose(moved[[i, j]], outline[[i, j]])
    tool.clear()
    assert not win.model.specs[0].outlines


def test_a_correction_that_cannot_be_built_changes_nothing(rocket):
    win, mv = rocket
    tool = mv.tools[ADJUST]
    specs, steps = list(win.model.specs), len(win.history.steps)
    assert not tool.apply({0: with_outline(specs[0], "right", [(10, 10), (60, 60), (60, 10), (10, 60)])})
    assert mv.status.text() and win.model.specs == specs
    assert len(win.history.steps) == steps  # so undo takes back what was before it


def test_fitting_without_aligned_photos_explains_what_to_do(opened):  # noqa: F811
    win, mv = opened
    mv.modes.button(ADJUST).click()
    mv.tools[ADJUST].fit([])
    assert "mark 2 points" in mv.status.text()


def test_a_photo_that_shares_no_point_with_the_opposite_one_is_placed_by_the_parts(tmp_path):
    """The back shares points with the right photo only, so nothing tells where it is from left to right."""
    model = model_with(tmp_path)
    model.multiview.points = {
        1: {"front": mark("front", (MIDDLE, TOP, 0)), "right": mark("right", (MIDDLE, TOP, 0))},
        2: {"front": mark("front", (MIDDLE, BOTTOM, 0)), "right": mark("right", (MIDDLE, BOTTOM, 0))},
        3: {"right": mark("right", (290, TOP, 0)), "back": mark("back", (290, TOP, 0))},
        4: {"right": mark("right", (270, BOTTOM, 0)), "back": mark("back", (270, BOTTOM, 0))}}
    model.rebuild()
    a = model.multiview.align()
    middle = np.array([[MIDDLE, -260, 0]], float)
    assert a.assumed == {"back": "front"}
    assert abs(a.project("back", middle)[0, 0] - mark("back", middle[0])[0]) > 50  # centered on its two points
    edges = {"front": model.edge_map, "back": EdgeMap(cv2.imread(str(tmp_path / "back.png")))}
    model.multiview.beside = place_photos(a, model.specs, model.results, edges)
    a = model.multiview.align()
    assert a.project("back", middle)[0, 0] == pytest.approx(mark("back", middle[0])[0], abs=6)
    assert a.points[3][0] == pytest.approx(290, abs=8)
    model.save(tmp_path / "beside.json")
    again = Model()
    again.load(tmp_path / "beside.json")
    assert again.multiview.beside == model.multiview.beside
    # A point marked in both photos says it better.
    model.multiview.points[1]["back"] = mark("back", (MIDDLE, TOP, 0))
    assert not model.multiview.align().assumed
    with pytest.raises(ValueError, match="damaged"):
        MultiView.from_dict({"beside": {"back": [float("nan"), "front", 3]}}, tmp_path)


def test_the_photo_a_base_was_drawn_in_keeps_the_height_of_the_part():
    """Perspective shows a knob higher or lower in the other photos. That moves the texture, not the knob."""
    from test_base_sweep import swept

    knob = swept("front", "circle", [(170, -130, 0), (230, -130, 0), (200, -160, 0)], "right", (0, -130, 20), (0, -130, 60))
    mv = marks()
    before = mv.build(knob)
    alignment = mv.align()
    outline = editable_outline(alignment, knob, before, "right") + [0, 12]
    after = mv.build(with_outline(knob, "right", outline))
    assert np.allclose(after.rings(), before.rings(), atol=0.3)
    seen = part_pixels(alignment, "right", after.rings().reshape(-1, 3), after, True)
    assert np.allclose([seen.min(axis=0), seen.max(axis=0)], [outline.min(axis=0), outline.max(axis=0)], atol=0.5)
    cone = outline.copy()  # but a knob that gets thinner there really does
    far = cone[:, 0] == cone[:, 0].min()
    middle = cone[:, 1].mean()
    cone[far, 1] = middle + 0.5 * (cone[far, 1] - middle)
    heights = np.ptp(mv.build(with_outline(knob, "right", cone)).rings()[..., 1], axis=1)
    assert heights.max() == pytest.approx(60, rel=0.03) and heights.min() == pytest.approx(30, rel=0.06)


def test_a_corner_that_was_clicked_twice_is_one_corner(tmp_path):
    model = model_with(tmp_path)
    fitted(model)
    points = model.specs[0].outlines["right"]
    model.specs[0] = with_outline(model.specs[0], "right", [points[0], *points])
    model.rebuild()
    assert len(editable_outline(model.multiview.align(), model.specs[0], model.results[0], "right")) == len(points)


def test_a_shiny_knob_that_looks_like_the_wall_is_kept():
    from threesweep.atlas import _keep_whole

    body, knob = [np.array([(10, 10), (60, 10), (60, 60)]), np.array([(10, 10), (60, 60), (10, 60)])], [
        np.array([(50, 20), (80, 20), (80, 40)]), np.array([(50, 20), (80, 40), (50, 40)])]
    for sure in (True, False):
        found = np.zeros((90, 90), bool)
        found[10:61, 10:61] = True
        _keep_whole(found, [body, knob], [True, sure])
        assert found[30, 70] == sure and not found[70, 70]
