"""Parts swept from a base that is drawn on any of the photos (kind "mv_sweep")."""

import cv2
import numpy as np
import pytest
import trimesh
from PyQt6.QtCore import Qt

from test_app import mouse, qapp  # noqa: F401
from test_multiview import CAMERAS, HULL, SPOTS, click, key, marks, opened, spec, spot, volume  # noqa: F401
from threesweep.adjust import editable_outline, is_circle, with_outline, without_corrections
from threesweep.freeform import is_simple
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders
from threesweep.mesh import primitive_mesh, signed_volume
from threesweep.model import Model
from threesweep.multiview_window import ADJUST, SWEEP
from threesweep.refine import ACROSS
from threesweep.shapes import base_outline, ellipse, freehand_points, guess_shape

MID = np.array([0, 0, SPOTS[:, 2].mean()])  # where the alignment puts depth 0


def pixel(view, *p):
    return CAMERAS[view].project(np.array(p, float)).tolist()


def swept(base_view, tool, points, sweep_view, start, end, **fields):
    return spec("mv_sweep", base={"view": base_view, "tool": tool, "points": [pixel(base_view, *p) for p in points]},
                sweep={"view": sweep_view, "line": [pixel(sweep_view, *start), pixel(sweep_view, *end)]}, **fields)


# --- the four ways to give a base ------------------------------------------


def test_circle_from_three_points():
    center, _, a, b = ellipse([(10, 50), (90, 50), (50, 88)])
    assert np.allclose(center, (50, 50)) and a == b == pytest.approx(39)  # nearly round was meant as round
    _, _, a, b = ellipse([(10, 50), (90, 50), (50 + 40 * 0.6, 50 + 20 * 0.8)])  # the third point may be anywhere on the edge
    assert (a, b) == pytest.approx((40, 20))
    with pytest.raises(ValueError, match="third point"):
        ellipse([(10, 50), (90, 50), (60, 50)])


def test_freehand_keeps_the_shape_but_not_the_trembling():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2 * np.pi, 250)
    r = 60 + 15 * np.cos(3 * t)
    stroke = 200 + np.stack([r * np.cos(t), r * np.sin(t)], axis=1) + rng.normal(0, 0.6, (250, 2))
    out = freehand_points(stroke)
    assert is_simple(out) and 8 < len(out) < 60
    assert cv2.contourArea(out.astype(np.float32)) == pytest.approx(np.pi * (60 ** 2 + 15 ** 2 / 2), rel=0.03)


@pytest.mark.parametrize("tool, size", [("circle", 60), ("corners", 60), ("circle", 25)])
def test_a_click_finds_the_shape(tool, size):
    rng = np.random.default_rng(2)
    img = np.full((500, 600, 3), (170, 180, 185), np.uint8)
    cv2.rectangle(img, (60, 40), (540, 460), (120, 105, 95), -1)
    center = np.array([300, 240])
    if tool == "circle":
        cv2.circle(img, (300, 240), size, (60, 70, 190), -1)
        cv2.line(img, (300, 240), (300 + size // 2, 235), (20, 20, 20), 3)  # a mark on the dial
        area = np.pi * size ** 2
    else:
        corners = np.array([(-size, -40), (size, -44), (size - 5, 40), (-size + 4, 42)]) + center
        cv2.fillConvexPoly(img, corners.astype(np.int32), (60, 70, 190))
        area = cv2.contourArea(corners.astype(np.float32))
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 1) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    guesses = guess_shape(img, center + [-size // 3, 12])
    assert guesses[0]["tool"] == tool
    outline = base_outline(guesses[0])[0]
    assert cv2.contourArea(outline.astype(np.float32)) == pytest.approx(area, rel=0.06)
    assert np.allclose(outline.mean(axis=0), center, atol=3)
    assert any(cv2.contourArea(base_outline(g)[0].astype(np.float32)) > 5 * area for g in guesses)  # the plate it is on
    assert guess_shape(img, (-5, 20)) == []


# --- sweeping --------------------------------------------------------------


@pytest.mark.parametrize("base_view, sweep_view", [("front", "right"), ("back", "left"), ("right", "front"), ("left", "back")])
@pytest.mark.parametrize("tool", ["corners", "circle"])
def test_a_base_facing_its_photo_is_swept_in_another(base_view, sweep_view, tool):
    """A knob: 60 across, 40 long, wherever it sticks out."""
    h = ACROSS[base_view][0]
    k = 2 - h

    def at(across, y, depth):
        p = np.zeros(3)
        p[h], p[1], p[k] = across, y, depth
        return p

    if tool == "corners":
        base, area = [at(170, -100, 0), at(230, -100, 0), at(230, -160, 0), at(170, -160, 0)], 3600
    else:
        base, area = [at(170, -130, 0), at(230, -130, 0), at(200, -160, 0)], np.pi * 900
    part = swept(base_view, tool, base, sweep_view, at(0, -130, 20), at(0, -126, 60))
    mv = marks()
    result = mv.build(part)
    assert volume(result) == pytest.approx(area * 40, rel=0.01)
    points = result.rings().reshape(-1, 3) + MID
    assert np.allclose(points.min(axis=0), np.minimum(at(170, -160, 20), at(230, -100, 60)), atol=0.6)
    assert np.allclose(points.max(axis=0), np.maximum(at(170, -160, 20), at(230, -100, 60)), atol=0.6)
    assert result.measured and (result.kind == "circle") == (tool == "circle")
    for level in LOD_LEVELS:
        v, f = primitive_mesh(result, **lod_args(result, level))
        assert signed_volume(v, f) == pytest.approx(area * 40, rel=0.12)
    assert len(part_colliders(result, "p")) == 1
    v, f = primitive_mesh(result, hollow=(0.2, "end"))
    assert trimesh.Trimesh(v, f, process=True).is_watertight


def test_a_concave_base():
    star = [(200 + r * np.cos(a), -200 + r * np.sin(a), 0) for r, a in zip([60, 25] * 5, np.arange(10) * np.pi / 5)]
    result = marks().build(swept("front", "freehand", star, "left", (0, -200, 0), (0, -200, -30)))
    poly = np.array([p[:2] for p in star], np.float32)
    assert volume(result) == pytest.approx(cv2.contourArea(poly) * 30, rel=0.01)


@pytest.mark.parametrize("view", ["front", "right"])
def test_a_top_seen_at_a_slant_is_swept_down_in_its_own_photo(view):
    h = ACROSS[view][0]
    spots = np.vstack([SPOTS, [[200, -100, 0.0]]])  # a point on the rim's middle gives the part its place

    def at(across, y):
        p = np.zeros(3)
        p[h], p[1], p[2 - h] = across, y, 200 * (h == 2)
        return p

    side = 200 if h == 0 else 0
    rim = [at(side - 50, -100), at(side + 50, -100), at(side, -110)]  # an ellipse 100 wide, 20 high
    part = swept(view, "circle", rim, view, at(side, -100), at(side + 1, -300))
    mv = marks(spots)
    a = mv.align()
    result = mv.build(part)
    assert result.measured and result.kind == "circle"
    assert volume(result) == pytest.approx(np.pi * 2500 * 200, rel=0.03)
    ring = result.rings()[0]
    assert np.ptp(ring[:, 1]) < 1e-6  # upright
    seen = a.project(view, result.as_drawn(view, ring))  # but its top is still where it was drawn
    outline = base_outline(part.base)[0]
    assert np.allclose(seen.min(axis=0), outline.min(axis=0), atol=1) and np.allclose(seen.max(axis=0), outline.max(axis=0), atol=1)


def test_unusable_sweeps_are_refused():
    mv = marks(views=("front", "right"))
    base = [(170, -130, 0), (230, -130, 0), (200, -160, 0)]
    with pytest.raises(ValueError, match="too short"):
        mv.build(swept("front", "circle", base, "right", (0, -130, 20), (0, -130, 21)))
    with pytest.raises(ValueError, match="back photo is not aligned"):
        mv.build(swept("right", "circle", [(0, -130, -30), (0, -130, 30), (0, -160, 0)], "back", (200, -130, 0), (260, -130, 0)))
    with pytest.raises(ValueError, match="away from the base"):
        mv.build(swept("front", "corners", [(170, -100, 0), (230, -100, 0), (230, -160, 0)], "front",
                       (200, -60, 0), (200, -120, 0)))  # ends where the base already is
    with pytest.raises(ValueError, match="crosses itself"):
        mv.build(swept("front", "corners", [(170, -100, 0), (230, -160, 0), (230, -100, 0), (170, -160, 0)], "right",
                       (0, -130, 0), (0, -130, 50)))


# --- in the window, with the sample rocket ---------------------------------


def drag(pane, *points):
    mouse(pane, "press", points[0])
    for p in points[1:]:
        mouse(pane, "move", p)
    mouse(pane, "release", points[-1])


@pytest.fixture
def aligned(opened):  # noqa: F811
    win, mv = opened
    for s in ((0, 700, 0), (190, 40, 0), (0, 40, 190)):
        for view in ("front", "right", "left"):
            click(mv, view, spot(view, *s))
        key(mv, Qt.Key.Key_Return)
    mv.modes.button(SWEEP).click()
    return win, mv


def test_the_window_is_swept_by_clicking(aligned, tmp_path):
    """The rocket's round window, 80 across, from its photo out to the front."""
    win, mv = aligned
    tool = mv.tools[SWEEP]
    for p in ((-40, 420, 0), (40, 420, 0), (0, 460, 0)):
        click(mv, "front", spot("front", *p))
    assert tool.base and not win.model.results
    start, end = spot("right", 0, 420, 60), spot("right", 0, 420, 107)
    mouse(mv.panes["right"], "press", start)
    mouse(mv.panes["right"], "move", end)
    assert tool.preview is not None  # all photos show it while the mouse still moves
    assert not any(pane.grab().isNull() for pane in mv.panes.values())
    mouse(mv.panes["right"], "release", end)
    assert "size of its base" in mv.status.text()  # most of it is inside the body, so its edges cannot be seen
    assert win.model.part_name(0) == "part_0_sweep"
    size = np.ptp(win.model.part_mesh(0).vertices, axis=0)
    assert size == pytest.approx([88, 88, 47 * 1.1], rel=0.03)
    win.model.save(tmp_path / "photos" / "window.json")
    again = Model()
    again.load(tmp_path / "photos" / "window.json")
    assert np.allclose(again.part_mesh(0).vertices, win.model.part_mesh(0).vertices)


def test_the_other_tools_in_the_window(aligned):
    win, mv = aligned
    tool = mv.tools[SWEEP]
    tool.kinds.setCurrentIndex(1)  # corners
    for p in ((-40, 500, 0), (40, 500, 0), (30, 440, 0)):
        click(mv, "front", spot("front", *p))
    click(mv, "right", (50, 50))
    assert "front photo" in mv.status.text()
    key(mv, Qt.Key.Key_Return)
    assert tool.base["tool"] == "corners"
    corner = np.array(tool.base["points"][2])
    drag(mv.panes["front"], corner, corner + [5, 0], corner + [10, 0])  # correcting the base is not a sweep
    assert np.allclose(tool.base["points"][2], corner + [10, 0]) and not win.model.results
    key(mv, Qt.Key.Key_Escape)
    assert tool.base is None

    tool.kinds.setCurrentIndex(2)  # freehand
    t = np.linspace(0, 2 * np.pi, 60)
    drag(mv.panes["front"], *(np.stack([300 + 50 * np.cos(t), 400 + 30 * np.sin(t)], axis=1)))
    assert tool.base["tool"] == "freehand"
    key(mv, Qt.Key.Key_Escape)

    tool.kinds.setCurrentIndex(3)  # automatic: the blue pane of the window
    click(mv, "front", spot("front", 5, 425, 0))
    assert tool.base["tool"] == "circle"
    _, _, a, _ = ellipse(tool.base["points"])
    assert min(abs(a - 29 * 1.1), abs(a - 40 * 1.1)) < 2.5
    before = cv2.contourArea(base_outline(tool.base)[0].astype(np.float32))
    button = tool.larger if tool.larger.isEnabled() else tool.smaller
    button.click()
    assert cv2.contourArea(base_outline(tool.base)[0].astype(np.float32)) != before
    drag(mv.panes["left"], spot("left", 0, 420, 60), spot("left", 0, 420, 105))
    assert len(win.model.results) == 1


def test_enter_takes_the_sweep_from_common_points(aligned):
    win, mv = aligned
    mv.modes.button(0).click()
    for s in ((-30, 420, 60), (30, 420, 110)):
        key(mv, Qt.Key.Key_Return)
        for view in ("front", "right"):
            click(mv, view, spot(view, *s))
    mv.modes.button(SWEEP).click()
    for p in ((-40, 420, 0), (40, 420, 0), (0, 460, 0)):
        click(mv, "front", spot("front", *p))
    key(mv, Qt.Key.Key_Return)
    assert len(win.model.results) == 1
    assert np.ptp(win.model.part_mesh(0).vertices[:, 2]) == pytest.approx(50 * 1.1, rel=0.05)


def test_a_photo_with_a_base_is_not_replaced(aligned):
    win, mv = aligned
    for p in ((-40, 420, 0), (40, 420, 0), (0, 460, 0)):
        click(mv, "front", spot("front", *p))
    drag(mv.panes["right"], spot("right", 0, 420, 60), spot("right", 0, 420, 107))
    mv.set_photo("right", win.model.multiview.photos["left"])
    assert "not replaced" in mv.status.text()
    mv.modes.button(ADJUST).click()
    assert mv.tools[ADJUST].part == 0


# --- following the edges, as in the main window ------------------------------


def body_radius(height):
    r, h = np.array(HULL[::-1], float).T
    return np.interp(height, h, r)


def sweep_body(mv, start, end, view="front", steps=8):
    """The rocket's body from a circle around it, seen nearly flat in the front photo."""
    r = body_radius(start)
    for p in ((-r, start), (r, start), (0, start - 12)):
        click(mv, "front", spot("front", *p, 0))
    a, b = np.array(spot(view, 0, start, 0)), np.array(spot(view, 0, end, 0))
    drag(mv.panes[view], *(a + (b - a) * t for t in np.linspace(0, 1, steps)))


def radii_of(result, heights):
    """Left to right and front to back, in the units of the sample rocket."""
    rings = result.rings() / 1.1  # the front photo's pixels per unit
    y = rings[..., 1].mean(axis=1)
    y, order = y - y.min(), np.argsort(y)
    return [np.interp(heights, y[order], np.ptp(rings[..., k], axis=1)[order] / 2) for k in (0, 2)]


@pytest.mark.parametrize("start, end, view", [(130, 650, "front"), (640, 130, "front"), (130, 650, "right")])
def test_a_body_that_gets_wider_and_narrower_is_followed(aligned, start, end, view):
    """From 63 to 98 to 38, past fins that are as bright as the body, and with no common point on the base."""
    win, mv = aligned
    sweep_body(mv, start, end, view)
    assert mv.status.text() == "" and len(win.model.results) == 1
    heights = np.array([150, 230, 300, 340, 440, 500, 560, 600])
    for radii in radii_of(win.model.results[0], heights - min(start, end)):
        assert np.abs(radii - body_radius(heights)).max() < 6


def test_following_can_be_switched_off(aligned):
    win, mv = aligned
    mv.tools[SWEEP].follow.setChecked(False)
    sweep_body(mv, 130, 650)
    assert mv.status.text() == ""
    assert np.ptp(radii_of(win.model.results[0], np.array([20, 200, 500]))[0]) < 0.5


def test_the_line_of_a_followed_body_is_corrected_not_its_base(aligned, tmp_path):
    win, mv = aligned
    sweep_body(mv, 130, 650)
    model, base = win.model, [list(p) for p in win.model.specs[0].base["points"]]
    alignment = model.multiview.align()
    line = editable_outline(alignment, model.specs[0], model.results[0], "front")
    assert len(line) > 6 and not is_circle(model.specs[0], "front")
    wider = with_outline(model.specs[0], "front", (line - line.mean(axis=0)) * [1.2, 1.0] + line.mean(axis=0))
    assert wider.base["points"] == base
    grown = np.ptp(model.build(wider).rings()[..., 0]) / np.ptp(model.results[0].rings()[..., 0])
    assert grown == pytest.approx(1.2, rel=0.02)
    plain = without_corrections(model.specs[0])
    assert editable_outline(alignment, plain, model.build(plain), "front").tolist() == base
    model.save(tmp_path / "photos" / "body.json")
    again = Model()
    again.load(tmp_path / "photos" / "body.json")
    assert np.allclose(again.results[0].rings(), model.results[0].rings())


def test_fitting_finds_a_followed_body_whose_depth_is_not_known(aligned):
    win, mv = aligned
    sweep_body(mv, 130, 650)  # in the front photo, and no common point is on its base
    assert not win.model.results[0].measured
    mv.modes.button(ADJUST).click()
    mv.tools[ADJUST].fit([0])
    assert set(win.model.specs[0].outlines) >= {"front", "right", "left"}
    result = win.model.results[0]
    middle = win.model.multiview.align().project("right", result.centers)[:, 0].mean()
    assert result.measured and middle == pytest.approx(spot("right", 0, 0, 0)[0], abs=4)
    heights = np.array([150, 230, 300, 340, 440, 500, 560, 600])
    for radii in radii_of(result, heights - 130):
        assert np.abs(radii - body_radius(heights)).max() < 8
