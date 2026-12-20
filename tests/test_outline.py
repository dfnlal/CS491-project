"""Parts made from an outline clicked on the photo: flat plates and round bodies."""

import os

import cv2
import numpy as np
import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, Qt  # noqa: E402
from PyQt6.QtGui import QKeyEvent  # noqa: E402

from test_app import mouse, qapp  # noqa: E402, F401
from threesweep import synthetic  # noqa: E402
from threesweep.app import MainWindow  # noqa: E402
from threesweep.freeform import polygon_area  # noqa: E402
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders  # noqa: E402
from threesweep.mesh import primitive_mesh, signed_volume  # noqa: E402
from threesweep.model import Model, PartSpec  # noqa: E402
from threesweep.outline import build_from_outline, symmetry_axis  # noqa: E402

FIN = [(100, 100), (170, 180), (172, 310), (150, 300), (140, 225), (85, 190)]


def rotated(points, degrees, center=(200, 200)):
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.array(points, float) - center) @ r.T + center


def closed(v, f):
    return signed_volume(v, f) > 0 and trimesh.Trimesh(v, f, process=True).is_watertight


@pytest.mark.parametrize("points", [FIN, FIN[::-1], [(0, 0), (50, 0), (20, 60)]])
def test_plate_is_the_outline_with_a_thickness(points):
    res = build_from_outline("plate", points)
    expected = abs(polygon_area(np.array(points, float))) * res.length()
    for level in LOD_LEVELS:
        v, f = primitive_mesh(res, **lod_args(res, level))
        assert closed(v, f)
        assert signed_volume(v, f) == pytest.approx(expected, rel=0.08)
    v, _ = primitive_mesh(res)
    assert np.allclose(sorted({(round(x), round(-y)) for x, y, _ in v}), sorted(set(points)))
    assert all(trimesh.Trimesh(c.vertices, c.faces).is_convex for c in part_colliders(res, "p"))


@pytest.mark.parametrize("angle", [0, 25, 90, 140])
def test_cone_has_the_true_volume_in_any_direction(angle):
    res = build_from_outline("lathe", rotated([(200, 60), (260, 300), (140, 300)], angle))
    v, f = primitive_mesh(res)
    assert closed(v, f)
    assert signed_volume(v, f) == pytest.approx(np.pi * 60**2 * 240 / 3, rel=0.03)


def test_hand_clicked_points_still_give_an_upright_axis():
    rng = np.random.default_rng(3)
    body = np.array([(200, 30), (150, 120), (140, 220), (165, 320), (235, 320), (260, 220), (250, 120)], float)
    _, d = symmetry_axis((body + rng.uniform(-3, 3, body.shape)) * [1, -1] if polygon_area(body * [1, -1]) > 0
                         else (body + rng.uniform(-3, 3, body.shape))[::-1] * [1, -1])
    assert abs(d[1]) == pytest.approx(1)


@pytest.mark.parametrize("bad", [[], [(0, 0), (9, 9)], [(0, 0), (50, 50), (50, 0), (0, 50)], "xy", [(0, 0), (1, 0), (0, 1)]])
@pytest.mark.parametrize("kind", ["plate", "lathe"])
def test_unusable_outlines_are_refused(kind, bad):
    with pytest.raises(ValueError):
        build_from_outline(kind, bad)


def test_plate_alone_keeps_facing_the_camera_and_survives_saving(tmp_path):
    cv2.imwrite(str(tmp_path / "p.png"), synthetic.cylinder()[0])
    model = Model()
    model.load_image(tmp_path / "p.png")
    model.add_part(PartSpec("plate", list(FIN[0]), list(FIN[0]), list(FIN[0]), section=[list(p) for p in FIN]))
    assert np.allclose(model.level_rotation(), np.eye(3))
    model.save(tmp_path / "p.json")
    again = Model()
    again.load(tmp_path / "p.json")
    assert again.part_name(0) == "part_0_plate"
    assert np.allclose(again.part_mesh(0).vertices, model.part_mesh(0).vertices)


def test_draw_outlines_with_the_mouse(qapp, tmp_path):  # noqa: F811
    cv2.imwrite(str(tmp_path / "p.png"), synthetic.cylinder()[0])
    win = MainWindow(str(tmp_path / "p.png"))
    win.canvas.resize(900, 650)
    win.canvas.fit_view()

    def key(k):
        win.canvas.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier))

    def click(p):
        mouse(win.canvas, "move", p)
        mouse(win.canvas, "press", p)
        mouse(win.canvas, "release", p)

    win.kind_box.setCurrentIndex(3)
    for p in FIN + [(10, 10)]:
        click(p)
    win.canvas.grab()
    key(Qt.Key.Key_Backspace)
    click(FIN[0])  # on the first point: closes
    assert len(win.model.results) == 1 and win.model.specs[0].kind == "plate"
    assert np.allclose(win.model.specs[0].section, FIN)

    win.kind_box.setCurrentIndex(4)
    for p in [(150, 100), (250, 100), (250, 320), (150, 320)]:
        click(p)
    key(Qt.Key.Key_Return)
    assert win.model.results[1].radii().max() == pytest.approx(50, abs=1)

    for p in [(0, 0), (90, 90), (90, 0), (0, 90)]:
        click(p)
    key(Qt.Key.Key_Return)  # crosses itself: refused, points stay
    assert len(win.model.results) == 2 and len(win.canvas.outline) == 4
    key(Qt.Key.Key_Escape)
    assert not win.canvas.outline
    win.canvas.grab()
    win.close()
