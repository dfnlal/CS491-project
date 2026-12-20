"""Modeling from several photos: common points, bodies and flat parts."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, Qt  # noqa: E402
from PyQt6.QtGui import QKeyEvent  # noqa: E402

from test_app import mouse, qapp  # noqa: E402, F401
from threesweep.app import MainWindow  # noqa: E402
from threesweep.files import work_state  # noqa: E402
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders  # noqa: E402
from threesweep.mesh import primitive_mesh, signed_volume  # noqa: E402
from threesweep.model import Model, PartSpec  # noqa: E402
from threesweep.freeform import is_simple  # noqa: E402
from threesweep.multiview import Camera, MultiView, build_body, build_plate, change  # noqa: E402
from threesweep.multiview_window import BODY, PLATE  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "multiview"
CAMERAS = {"front": Camera("front"), "right": Camera("right", 1.3, -400, 20),
           "back": Camera("back", 0.7, -330, -15), "left": Camera("left", 1.1, 260, 5)}
SPOTS = np.array([[200, -50, 0], [200, -450, 10], [260, -250, 0], [140, -250, 0], [200, -250, 70],
                  [200, -250, -50], [300, -400, 30], [90, -380, -60]], float)


def marks(spots=SPOTS, views=CAMERAS, noise=0.0):
    rng = np.random.default_rng(1)
    return MultiView(points={i + 1: {v: (CAMERAS[v].project(p) + rng.normal(0, noise, 2)).tolist() for v in views}
                             for i, p in enumerate(spots)})


def rectangle(view, x, y):
    """Outline of a world rectangle as seen in one photo."""
    corners = np.array([(x[0], y[0], x[0]), (x[1], y[0], x[1]), (x[1], y[1], x[1]), (x[0], y[1], x[0])], float)
    return CAMERAS[view].project(corners).tolist()


def volume(result):
    v, f = primitive_mesh(result)
    assert trimesh.Trimesh(v, f, process=True).is_watertight
    return signed_volume(v, f)


def spec(kind, **fields):
    return PartSpec(kind, [0, 0], [0, 0], [0, 0], **fields)


@pytest.mark.parametrize("views", [("front", "right"), ("front", "left"), ("front", "right", "left"), tuple(CAMERAS)])
def test_common_points_place_the_photos_and_get_their_true_positions(views):
    a = marks(views=views).align()
    assert set(a.cameras) == set(views) and not a.missing
    found = np.array([a.points[i + 1] for i in range(len(SPOTS))])
    expected = SPOTS - [0, 0, SPOTS[:, 2].mean()]
    assert np.allclose(found, expected, atol=1e-4)
    for v in views:
        assert a.cameras[v].scale == pytest.approx(CAMERAS[v].scale)
        assert np.allclose(a.cameras[v].project(found), CAMERAS[v].project(SPOTS), atol=1e-3)
    assert not any(a.suspicious(i) for i in a.points)


def test_clicks_that_are_a_little_off_average_out():
    a = marks(noise=1.5).align()
    found = np.array([a.points[i + 1] for i in range(len(SPOTS))])
    assert np.abs(found - SPOTS + [0, 0, SPOTS[:, 2].mean()]).max() < 5


def test_one_wrong_mark_is_found_and_does_not_bend_the_rest():
    mv = marks()
    mv.points[3]["right"][1] += 60
    a = mv.align()
    assert [i for i in a.points if a.suspicious(i)] == [3]
    assert a.cameras["right"].scale == pytest.approx(1.3, rel=0.01)


def test_what_is_missing_is_told():
    assert "front" in MultiView().align().cameras
    one = marks(SPOTS[:1]).align()
    assert set(one.cameras) == {"front"} and "2 points" in one.missing["right"]
    level = marks(SPOTS[2:5], ("front", "right")).align()
    assert "different heights" in level.missing["right"]
    back = marks(views=("front", "back")).align()  # the back shows no depth that the front does not
    assert set(back.cameras) == {"front", "back"} and not any(back.solved(i) for i in back.points)
    upside_down = marks(SPOTS[:2], ("front", "right"))
    p = upside_down.points
    p[1]["right"], p[2]["right"] = p[2]["right"], p[1]["right"]
    assert "contradict" in upside_down.align().missing["right"]


@pytest.mark.parametrize("views", [("front", "right"), ("back", "left")])
@pytest.mark.parametrize("kind, share", [("mv_box", 1.0), ("mv_round", np.pi / 4)])
def test_body_has_the_width_of_one_photo_and_the_depth_of_the_other(views, kind, share):
    a = marks().align()
    mid = SPOTS[:, 2].mean()
    outlines = {views[0]: rectangle(views[0], (150, 250), (-50, -450)), views[1]: rectangle(views[1], (-30, 50), (-50, -450))}
    body = build_body(a, outlines, kind)
    assert volume(body) == pytest.approx(100 * 80 * 400 * share, rel=0.01)
    v, _ = primitive_mesh(body)
    assert np.allclose(v.min(axis=0), [150, -450, -30 - mid], atol=0.2)
    assert np.allclose(v.max(axis=0), [250, -50, 50 - mid], atol=0.2)
    for level in LOD_LEVELS:
        v, f = primitive_mesh(body, **lod_args(body, level))
        assert signed_volume(v, f) == pytest.approx(100 * 80 * 400 * share, rel=0.12)
    assert all(trimesh.Trimesh(c.vertices, c.faces).is_convex for c in part_colliders(body, "p"))


def test_lower_detail_keeps_a_change_that_only_the_side_shows():
    a = marks().align()
    front = rectangle("front", (150, 250), (-50, -450))
    side = CAMERAS["right"].project(np.array([(0, -50, -10), (0, -50, 10), (0, -250, 80), (0, -450, 10), (0, -450, -10),
                                              (0, -250, -80)], float)).tolist()
    body = build_body(a, {"front": front, "right": side}, "mv_box")
    for level in LOD_LEVELS:
        v, f = primitive_mesh(body, **lod_args(body, level))
        assert signed_volume(v, f) == pytest.approx(signed_volume(*primitive_mesh(body)), rel=0.03)


def test_a_base_clicked_askew_still_ends_on_the_axis():
    a = marks().align()
    front, side = rectangle("front", (150, 250), (-50, -450)), rectangle("right", (-30, 50), (-50, -450))
    front[2][1] += 6
    side[3][1] += 5
    for kind in ("mv_round", "mv_box"):
        body = build_body(a, {"front": front, "right": side}, kind)
        assert np.ptp(body.centers[:, [0, 2]], axis=0).max() < 2
        assert body.scales.min() > 0.95 * body.scales.max()


def test_body_needs_matching_outlines():
    a = marks().align()
    front = rectangle("front", (150, 250), (-50, -450))
    with pytest.raises(ValueError, match="in a side photo"):
        build_body(a, {}, "mv_box")
    with pytest.raises(ValueError, match="nearest and its farthest edge"):  # no common point on it
        build_body(a, {"front": rectangle("front", (500, 600), (-50, -450))}, "mv_box")
    with pytest.raises(ValueError, match="same heights"):
        build_body(a, {"front": front, "right": rectangle("right", (0, 50), (-50, -250))}, "mv_box")
    with pytest.raises(ValueError, match="not aligned"):
        build_body(MultiView().align(), {"front": front, "right": front}, "mv_box")


@pytest.mark.parametrize("order", [(1, 2, 3, 4), (4, 3, 2, 1)])
def test_plate_lies_where_its_corners_are_also_when_it_is_tilted(order):
    corners = np.array([[100, -100, 0], [200, -100, 50], [200, -300, 50], [100, -300, 0]], float)
    a = marks(corners).align()
    plate = build_plate(a, order, thickness=0.1)
    size = np.linalg.norm(corners[0] - corners[2])
    assert volume(plate) == pytest.approx(np.hypot(100, 50) * 200 * 0.1 * size, rel=1e-3)
    middle = plate.rings().mean(axis=0)
    assert np.allclose(sorted(map(tuple, middle.round(2))), sorted(map(tuple, (corners - [0, 0, 25]).round(2))), atol=0.02)


def test_unusable_plates_are_refused():
    a = marks().align()
    for corners in ([1, 2], [1, 2, 2], [1, 2, 99]):
        with pytest.raises(ValueError):
            build_plate(a, corners)
    with pytest.raises(ValueError, match="one line"):
        build_plate(marks(np.array([[0, 0, 0], [0, -100, 0], [0, -200, 0.0]])).align(), [1, 2, 3])
    with pytest.raises(ValueError, match="flat"):
        build_plate(marks(np.array([[0, 0, 0], [100, 0, 100], [100, -100, 0], [0, -100, 100.0]])).align(), [1, 2, 3, 4])


# Marks a user made on close-up photos of a coffee grinder, which agree only roughly.
# The right and the left photo have no point in common.
GRINDER = {
    "front": {6: (188, 104), 18: (282, 99), 17: (311, 122), 16: (324, 132), 12: (175, 140), 14: (324, 276), 21: (177, 309)},
    "right": {18: (142, 78), 3: (221, 83), 16: (128, 106), 17: (170, 100), 20: (214, 98), 19: (230, 106), 15: (199, 153),
              14: (178, 289)},
    "back": {3: (203, 30), 5: (311, 33), 20: (167, 53), 19: (150, 60), 11: (326, 71), 15: (136, 105), 14: (153, 233),
             8: (326, 286)},
    "left": {5: (122, 13), 6: (220, 15), 11: (108, 50), 12: (236, 49), 8: (106, 260), 21: (234, 261)},
}


@pytest.fixture
def grinder(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "front.png"), np.full((340, 426, 3), 200, np.uint8))
    model = Model()
    model.load_image(tmp_path / "front.png")
    for view, spots in GRINDER.items():
        for pid, p in spots.items():
            model.multiview.points.setdefault(pid, {})[view] = list(map(float, p))
    return model


def test_every_mark_is_used_in_photos_that_agree_only_roughly(grinder):
    a = grinder.multiview.align()
    assert set(a.cameras) == set(GRINDER) and a.assumed == {"left": "right"}
    for pid, marks_ in grinder.multiview.points.items():
        assert a.solved(pid) and not a.suspicious(pid)
        for view, pixel in marks_.items():  # each photo is bent until its marks are on the common points
            assert np.allclose(a.to_world(view, pixel), a.points[pid][[0 if view in ("front", "back") else 2, 1]], atol=1e-3)
            assert np.allclose(a.project(view, a.points[pid]), pixel, atol=1.0)


def test_parts_drawn_in_one_photo_take_their_depth_from_the_points(grinder):
    body = [[176, 131], [324, 131], [324, 309], [177, 309]]
    grinder.add_part(spec("plate", section=body))
    grinder.add_part(spec("mv_box", outlines={"front": body}))
    grinder.add_part(spec("lathe", section=[[327, 160], [335, 160], [335, 180], [327, 180]]))  # the knob
    grinder.add_part(spec("plate", section=[[10, 10], [40, 10], [40, 40]]))  # no point on it
    flat, box, knob, other = grinder.part_meshes()
    for mesh in (flat, box):
        assert np.ptp(mesh.vertices[:, 2]) == pytest.approx(106, abs=4)
    assert knob.vertices[:, 2].mean() == pytest.approx(grinder.multiview.align().points[15][2], abs=1)
    assert [r.measured for r in grinder.results] == [True, True, True, False]
    change(grinder, lambda mv: mv.points[21].update(left=[260.0, 261.0]))
    assert np.ptp(grinder.part_mesh(0).vertices[:, 2]) > 115  # corrected marks reach these parts too


def test_a_knob_on_the_back_makes_the_part_no_deeper_and_moves_no_photo():
    box = [(x, y, z) for x in (150, 250) for y in (-50, -450) for z in (-40, 40)]
    knob = [(190, -200, -70), (210, -210, -70)]  # sticks out at the back, marked in the right and back photos
    mv = MultiView()
    for p in box + knob:
        views = ("back", "right") if p in knob else ("front" if p[2] > 0 else "back", "right" if p[0] > 200 else "left")
        mv.points[mv.new_point()] = {v: CAMERAS[v].project(np.array(p, float)).tolist() for v in views}
    a = mv.align()
    assert a.assumed == {"back": "front", "left": "right"}
    assert a.points[1][2] == pytest.approx(a.points[5][2], abs=0.5)  # the left and the right rear edge are in line
    assert a.points[2][2] == pytest.approx(a.points[6][2], abs=0.5)
    body = build_body(a, {"front": rectangle("front", (150, 250), (-50, -450))}, "mv_box")
    assert volume(body) == pytest.approx(100 * 80 * 400, rel=0.01)


def test_a_point_on_the_surface_of_a_round_part_is_in_front_of_its_axis():
    spots = np.array([[200, -50, 0], [200, -450, 0], [200, -250, 50]], float)
    mv = marks(spots, ("front", "right"))
    from threesweep.outline import build_from_outline

    body = build_from_outline("lathe", [(150, 50), (250, 50), (250, 450), (150, 450)])
    body = mv.refine(body)
    axis_depth = mv.align().points[1][2]
    assert np.allclose(body.centers[:, 2], axis_depth, atol=1)


def test_sides_on_one_line_do_not_cross():
    notched = np.array([(0, 0), (9, 0), (9, 3), (7, 3), (7, 6), (9, 6), (9, 9), (0, 9)], float)
    assert is_simple(notched)
    assert not is_simple(np.array([(0, 0), (9, 0), (9, 6), (7, 6), (7, 3), (9, 3), (9, 9), (0, 9)], float))


# --- whole program, with the sample rocket ---------------------------------


def spot(view, x, y, z):
    """Pixel of a point of the sample rocket, from the tool that drew the photos."""
    from tools.make_multiview_samples import ACROSS, PHOTOS

    _, _, scale, cx, cy = PHOTOS[view]
    axis, sign = ACROSS[view]
    return sign * (x, y, z)[axis] * scale + cx, cy - y * scale


FIN = [(75, 290), (185, 170), (190, 40), (150, 70), (72, 160)]
HULL = [(0, 700), (28, 660), (58, 600), (82, 530), (95, 440), (98, 340), (88, 230), (70, 150), (60, 120)]


def key(window, k):
    window.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier))


def click(window, view, p):
    mouse(window.panes[view], "press", p)
    mouse(window.panes[view], "release", p)


@pytest.fixture
def opened(qapp, tmp_path):  # noqa: F811
    folder = tmp_path / "photos"
    shutil.copytree(SAMPLES, folder)
    win = MainWindow(str(folder / "rocket_front.png"))
    win.show_multiview()
    for view in ("right", "back", "left"):
        win.multiview_window.set_photo(view, folder / f"rocket_{view}.png")
    qapp.processEvents()
    yield win, win.multiview_window
    win.close()


def model_rocket(mv):
    spots = [(0, 700, 0), (0, 420, 107)]
    spots += [(r, h, 0) for r, h in FIN] + [(0, h, r) for r, h in FIN]
    for s in spots:
        for view in ("front", "right", "left"):
            click(mv, view, spot(view, *s))
        key(mv, Qt.Key.Key_Return)
    mv.modes.button(BODY).click()
    ring = HULL + [(-r, h) for r, h in HULL[:0:-1]]
    for r, h in ring:
        click(mv, "front", spot("front", r, h, 0))
    for r, h in ring:
        click(mv, "right", spot("right", 0, h, r))
    key(mv, Qt.Key.Key_Return)
    mv.modes.button(PLATE).click()
    for first in (3, 8):
        for pid in range(first, first + 5):
            mv.list_clicked(pid)
        key(mv, Qt.Key.Key_Return)


def test_rocket_is_modeled_by_clicking(opened, tmp_path):
    win, mv = opened
    model_rocket(mv)
    assert mv.status.text() == ""
    assert [win.model.part_name(i) for i in range(3)] == ["part_0_round", "part_1_plate", "part_2_plate"]
    body, side_fin, front_fin = (m.vertices for m in win.model.part_meshes())
    k = 1.1  # the front photo's pixels per unit
    assert np.ptp(body, axis=0) == pytest.approx([196 * k, 580 * k, 196 * k], rel=0.03)
    assert np.ptp(side_fin[:, 0]) == pytest.approx(118 * k, rel=0.03)
    assert np.ptp(front_fin[:, 2]) == pytest.approx(118 * k, rel=0.03)  # its depth: measured, not guessed
    middle = 0.5 * (body.min(axis=0) + body.max(axis=0))
    assert front_fin[:, 2].max() - middle[2] == pytest.approx(190 * k, rel=0.03)
    assert abs(front_fin[:, 0].mean() - middle[0]) < 3

    win.model.save(tmp_path / "photos" / "rocket.json")
    shutil.move(tmp_path / "photos", tmp_path / "moved")
    again = Model()
    again.load(tmp_path / "moved" / "rocket.json")
    assert Path(again.multiview.photos["left"]).exists()
    for a, b in zip(win.model.part_meshes(), again.part_meshes()):
        assert np.allclose(a.vertices, b.vertices)
    for pane in mv.panes.values():
        assert not pane.grab().isNull()


def test_correcting_a_mark_updates_parts_but_cannot_destroy_them(opened):
    win, mv = opened
    model_rocket(mv)
    before = win.model.part_mesh(2).vertices
    at = np.array(win.model.multiview.points[10]["right"])
    mv.set_mark(10, "right", at + [-12, 0])  # the tip of the front fin, further to the front
    assert win.model.part_mesh(2).vertices[:, 2].max() > before[:, 2].max() + 3
    state = work_state(win.model)

    def lose_the_side_photos(multiview):
        for marks_ in multiview.points.values():
            marks_.pop("right", None), marks_.pop("left", None)

    with pytest.raises(ValueError, match="depends"):
        change(win.model, lose_the_side_photos)
    mv.modes.button(0).click()
    mv.select_point(10)
    key(mv, Qt.Key.Key_Delete)
    assert "corner of a flat part" in mv.status.text()
    mv.set_photo("right", win.model.multiview.photos["left"])
    assert "not replaced" in mv.status.text()
    assert work_state(win.model) == state and len(win.model.results) == 3


def test_marks_alone_count_as_unsaved_work(opened):
    win, mv = opened
    assert win.has_unsaved_parts()
    click(mv, "front", (100, 100))
    click(mv, "front", (200, 200))  # this photo already has the first point, so it starts another
    assert list(win.model.multiview.points) == [1, 2]
    mouse(mv.panes["front"], "press", (200, 200))
    mouse(mv.panes["front"], "move", (220, 240))
    mouse(mv.panes["front"], "release", (220, 240))
    assert win.model.multiview.points[2]["front"] == pytest.approx([220, 240])
    key(mv, Qt.Key.Key_Delete)
    assert list(win.model.multiview.points) == [1]


def test_points_behind_each_other_can_both_be_marked(opened):
    win, mv = opened
    for z in (190, -190):  # tips of the front and the back fin: one place in the front photo
        for view in ("front", "right", "left"):
            click(mv, view, spot(view, 0, 40, z))
        key(mv, Qt.Key.Key_Return)
    points = win.model.multiview.points
    assert [set(m) for m in points.values()] == [{"right", "left", "front"}] * 2
    mv.list_clicked(2)
    click(mv, "right", spot("right", 0, 40, 190))  # point 2 is marked here already, so this selects
    assert mv.current == 1 and len(points) == 2


def test_projects_with_one_photo_are_saved_as_before():
    saved = spec("circle").to_dict()
    assert not {"outlines", "corners", "thickness"} & set(saved)
    PartSpec(**spec("mv_plate", corners=[1, 2, 3]).to_dict())


def test_damaged_marks_are_refused():
    with pytest.raises((ValueError, TypeError)):
        MultiView.from_dict({"points": {"1": {"front": [float("nan"), 2]}}}, ".")
