"""The keys of the main window, with key and mouse events as they come from the system."""

import os
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QKeyEvent, QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from test_app import qapp  # noqa: E402, F401
from test_multiview import opened  # noqa: E402, F401
from threesweep import shortcuts, synthetic  # noqa: E402
from threesweep.app import MainWindow, recent_files  # noqa: E402
from threesweep.workspace import BESIDE, HIDDEN  # noqa: E402

K, NONE, SHIFT = Qt.Key, Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier


@pytest.fixture
def win(qapp, tmp_path):  # noqa: F811
    cv2.imwrite(str(tmp_path / "photo.png"), synthetic.cylinder()[0])
    w = MainWindow(str(tmp_path / "photo.png"))
    w.resize(1300, 860)
    w.show()
    w.canvas.setFocus()
    yield w
    w.close()


def down(win, key, text="", mod=NONE, repeat=False):
    QApplication.sendEvent(win.page(), QKeyEvent(QEvent.Type.KeyPress, key, mod, text, repeat))


def up(win, key, text=""):
    QApplication.sendEvent(win.page(), QKeyEvent(QEvent.Type.KeyRelease, key, NONE, text))


def tap(win, key, text=""):
    down(win, key, text)
    up(win, key, text)


def move(win, kind, p, mod=NONE):
    c = win.canvas
    q = QPointF(p[0] * c.zoom + c.pan.x(), p[1] * c.zoom + c.pan.y())
    kinds = {"press": (QEvent.Type.MouseButtonPress, c.mousePressEvent), "move": (QEvent.Type.MouseMove, c.mouseMoveEvent),
             "release": (QEvent.Type.MouseButtonRelease, c.mouseReleaseEvent)}
    left = Qt.MouseButton.LeftButton
    kinds[kind][1](QMouseEvent(kinds[kind][0], q, q, left, left, mod))


def drag(win, *points, mod=NONE, release=True):
    move(win, "press", points[0], mod)
    for a, b in zip(points[:-1], points[1:]):
        for t in np.linspace(0, 1, 10)[1:]:
            move(win, "move", np.array(a) * (1 - t) + np.array(b) * t, mod)
    if release:
        move(win, "release", points[-1], mod)


def click(win, p):
    for kind in ("move", "press", "release"):
        move(win, kind, p)


def draw(win, x, half=20, wiggle=0):
    drag(win, (x - half, 100), (x + half, 100))
    click(win, (x, 105))
    drag(win, (x, 102), (x + wiggle, 180), (x, 260))


def wait(qapp, seconds):  # noqa: F811
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(shortcuts, "HOLD", 150)
    monkeypatch.setattr(shortcuts, "SHOW_AFTER", 40)


# --- drawing ---------------------------------------------------------------


def test_shift_makes_the_axis_straight_while_it_is_held(win):
    drag(win, (80, 100), (120, 100))
    click(win, (100, 105))
    drag(win, (100, 102), (112, 180), (100, 260), release=False)
    c = win.canvas
    assert not c.current_spec().straight_axis
    down(win, K.Key_Shift)
    assert c.current_spec().straight_axis and win.straight_box.held
    up(win, K.Key_Shift)
    assert not c.current_spec().straight_axis and not win.straight_box.held
    down(win, K.Key_Shift)
    move(win, "release", (100, 260), SHIFT)
    up(win, K.Key_Shift)
    assert win.model.specs[0].straight_axis and not win.straight_box.isChecked()  # for this part only
    draw(win, 250)
    assert not win.model.specs[1].straight_axis


def test_shift_levels_the_first_line(win):
    drag(win, (80, 100), (140, 109), mod=SHIFT)
    assert win.canvas.s2[1] == pytest.approx(win.canvas.s1[1])
    tap(win, K.Key_Escape)
    drag(win, (80, 100), (140, 152), mod=SHIFT)
    assert win.canvas.s2[1] - win.canvas.s1[1] == pytest.approx(win.canvas.s2[0] - win.canvas.s1[0])


def test_backspace_goes_back_one_stroke_at_a_time(win):
    draw(win, 100)
    drag(win, (230, 100), (270, 100))
    click(win, (250, 105))
    states = [win.canvas.state]
    for _ in range(2):
        tap(win, K.Key_Backspace)
        states.append(win.canvas.state)
    assert states == [3, 2, 0] and len(win.model.specs) == 1
    tap(win, K.Key_Backspace)
    assert not win.model.specs


def test_backspace_removes_the_last_outline_point(win):
    tap(win, K.Key_4, "4")
    for p in ((300, 60), (380, 60), (380, 120), (310, 150)):
        click(win, p)
    tap(win, K.Key_Backspace)
    assert len(win.canvas.outline) == 3
    tap(win, K.Key_Return)
    assert win.model.specs[0].kind == "plate" and len(win.model.specs[0].section) == 3


# --- deleting --------------------------------------------------------------


def test_holding_backspace_deletes_everything_and_one_undo_brings_it_back(win, qapp, quick):  # noqa: F811
    for x in (60, 160, 260):
        draw(win, x)
    before = [s.to_dict() for s in win.model.specs]
    down(win, K.Key_Backspace)
    assert len(win.model.specs) == 2
    down(win, K.Key_Backspace, repeat=True)  # the keyboard repeats a key that is held
    assert len(win.model.specs) == 2
    wait(qapp, 0.09)
    assert win.keys.bar.isVisible() and "all 3 parts" in win.keys.bar.text
    wait(qapp, 0.15)
    assert not win.model.specs and not win.keys.bar.isVisible()
    up(win, K.Key_Backspace)
    win.undo_part()
    assert [s.to_dict() for s in win.model.specs] == before
    win.redo()
    assert not win.model.specs


@pytest.mark.parametrize("end", ["release", "other window"])
def test_letting_go_early_deletes_one_part(win, qapp, quick, end):  # noqa: F811
    for x in (60, 160, 260):
        draw(win, x)
    down(win, K.Key_Backspace)
    wait(qapp, 0.07)
    if end == "release":
        up(win, K.Key_Backspace)
    else:
        qapp.sendEvent(win, QEvent(QEvent.Type.WindowDeactivate))
    wait(qapp, 0.2)
    assert len(win.model.specs) == 2 and not win.keys.bar.isVisible()


def test_holding_backspace_while_drawing_cancels_the_drawing_only(win, qapp, quick):  # noqa: F811
    draw(win, 60)
    tap(win, K.Key_5, "5")
    for p in ((300, 60), (380, 60), (380, 120)):
        click(win, p)
    down(win, K.Key_Backspace)
    wait(qapp, 0.25)
    up(win, K.Key_Backspace)
    assert not win.canvas.outline and len(win.model.specs) == 1


# --- choosing and changing -------------------------------------------------


def test_a_click_chooses_a_part_and_the_options_belong_to_it(win):
    draw(win, 100)
    draw(win, 260)
    click(win, (100, 180))
    assert win.selected == 0 and win.parts_panel.list.currentRow() == 0
    assert "1. Cylinder" in win.options.title
    tap(win, K.Key_S, "s")
    tap(win, K.Key_X, "x")
    assert (win.model.specs[0].radius_mode, win.model.specs[0].flip_depth) == ("constant", True)
    assert (win.model.specs[1].radius_mode, win.model.specs[1].flip_depth) == ("free", False)
    win.undo_part()
    assert not win.model.specs[0].flip_depth and not win.flip_box.isChecked()
    tap(win, K.Key_Down)
    assert win.selected == 1
    tap(win, K.Key_Escape)
    assert win.selected is None and win.radius_box.currentIndex() == 0  # what the next part will have
    tap(win, K.Key_Up)
    tap(win, K.Key_Delete)
    assert len(win.model.specs) == 1
    click(win, (350, 20))
    assert win.selected is None


def test_undo_takes_the_drawing_first(win):
    draw(win, 100)
    drag(win, (230, 100), (270, 100))
    win.undo_part()
    assert win.canvas.state == 0 and len(win.model.specs) == 1
    win.undo_part()
    assert not win.model.specs


def test_space_moves_the_photo_instead_of_drawing(win):
    c = win.canvas
    down(win, K.Key_Space, " ")
    left, before = Qt.MouseButton.LeftButton, QPointF(c.pan)
    c.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(50, 50), QPointF(50, 50), left, left, NONE))
    c.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, QPointF(90, 70), QPointF(90, 70), left, left, NONE))
    c.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(90, 70), QPointF(90, 70), left, left, NONE))
    up(win, K.Key_Space, " ")
    assert (c.pan - before) == QPointF(40, 20) and c.state == 0


def test_keys_with_ctrl_are_left_to_the_menus(win):
    draw(win, 100)
    down(win, K.Key_Backspace, mod=Qt.KeyboardModifier.ControlModifier)
    down(win, K.Key_2, "2", mod=Qt.KeyboardModifier.ControlModifier)
    assert len(win.model.specs) == 1 and win.kind() == "circle"


def test_every_shortcut_of_the_menus_is_used_once(win):
    used = [a.shortcut().toString() for m in win.menuBar().actions() for a in m.menu().actions() if not a.shortcut().isEmpty()]
    assert len(used) == len(set(used))
    listed = {k for _, rows in shortcuts.SHORTCUTS for k, _ in rows if k.startswith("Ctrl+")}
    assert listed <= set(used)
    assert shortcuts.ShortcutsDialog(win).sizeHint().height() < 760


# --- several photos --------------------------------------------------------


def test_the_same_keys_with_several_photos(opened, qapp, quick):  # noqa: F811
    win, mv = opened
    assert win.page() is mv
    tap(win, K.Key_2, "2")
    assert mv.mode() == 1
    tap(win, K.Key_1, "1")
    from test_multiview import click as mark

    mark(mv, "front", (350, 80))
    mark(mv, "right", (350, 80))
    tap(win, K.Key_Return)
    n = len(win.model.multiview.points)
    tap(win, K.Key_Backspace)
    assert n and len(win.model.multiview.points) == n - 1
    win.undo_part()
    assert len(win.model.multiview.points) == n
    win.show_one_photo()
    assert win.page() is win.canvas


# --- files and panes -------------------------------------------------------


def test_save_writes_to_the_open_project_and_recent_files_remember_it(win, monkeypatch, tmp_path):
    from threesweep import app as app_module

    asked = []
    target = tmp_path / "mug.json"
    monkeypatch.setattr(app_module.QFileDialog, "getSaveFileName", lambda *a: asked.append(a) or (str(target), ""))
    draw(win, 100)
    assert win.save_project() and len(asked) == 1
    draw(win, 250)
    assert win.isWindowModified()
    assert win.save_project() and len(asked) == 1 and not win.isWindowModified()
    assert win.save_project_as() and len(asked) == 2
    assert [os.path.basename(p) for p in recent_files()] == ["mug.json", "photo.png"]
    win.open_path(str(target))
    assert len(win.model.specs) == 2 and not win.history.can_undo()


def test_3d_stays_in_the_window(win):
    draw(win, 100)
    win.show_3d()
    if win.view3d is None:
        pytest.skip("no OpenGL here")
    assert win.workspace.solid_mode == BESIDE and win.page() is win.canvas
    win.select_part(0)
    win.view3d.spins[("translate", 0)].setValue(12)
    assert win.model.specs[0].translate[0] == 12
    win.undo_part()
    assert win.model.specs[0].translate[0] == 0 and win.view3d.spins[("translate", 0)].value() == 0
    win.toggle_3d()
    assert win.workspace.solid_mode == HIDDEN


def test_a_new_part_does_not_take_the_options_of_the_chosen_one(win):
    draw(win, 100)
    click(win, (100, 180))
    tap(win, K.Key_S, "s")
    draw(win, 260)
    assert [s.radius_mode for s in win.model.specs] == ["constant", "free"]
    tap(win, K.Key_4, "4")
    assert win.options.isHidden()  # outlines have none of them
    tap(win, K.Key_S, "s")
    tap(win, K.Key_1, "1")
    assert not win.options.isHidden() and win.radius_box.currentIndex() == 0
