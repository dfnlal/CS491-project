"""Cross-section editor and free-form parts in the window (FR17, FR19)."""

import os

import cv2
import numpy as np
import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QDialog  # noqa: E402

from test_app import draw_part, qapp  # noqa: E402, F401
from threesweep import app as app_module  # noqa: E402
from threesweep import synthetic  # noqa: E402
from threesweep.app import ExportDialog, MainWindow  # noqa: E402
from threesweep.section_editor import DEFAULT_SECTION, SectionEditor, left_half, mirrored  # noqa: E402

DROP = [[0, -1], [0.5, 0.2], [0.35, 0.8], [-0.35, 0.8], [-0.5, 0.2]]


def symmetric(points):
    p = np.array(points)
    return np.linalg.norm(p[:, None] * [-1, 1] - p[None], axis=-1).min(axis=1).max() < 1e-6


def test_default_section_opens_mirrored_and_unchanged(qapp):  # noqa: F811
    ed = SectionEditor()
    assert ed.mirror_box.isChecked() and ed.use_button.isEnabled()
    assert len(ed.section()) == len(DEFAULT_SECTION) and symmetric(ed.section())


def test_mirror_follows_either_side(qapp):  # noqa: F811
    ed = SectionEditor()
    c = ed.canvas
    right = next(i for i, p in enumerate(c.points) if p[0] > 0.8)
    c.move_point(right, (0.7, 0.1))
    assert [-0.7, 0.1] in c.points and [0.7, 0.1] in c.points
    c.move_point(0, (0.5, -0.3))  # a point on the line stays on it
    assert c.points[0] == [0.0, -0.3]
    n = len(c.points)
    c.add_point((0.75, -0.3))
    assert len(c.points) == n + 2 and symmetric(c.points)
    c.delete_point(1)
    assert len(c.points) == n and symmetric(c.points)


def test_editing_without_mirror(qapp):  # noqa: F811
    ed = SectionEditor(section=[[-0.8, -0.2], [0.5, -0.7], [0.9, 0.3], [-0.2, 0.6]])
    assert not ed.mirror_box.isChecked()  # opening a section never changes it
    c = ed.canvas
    c.delete_point(0)
    c.delete_point(0)
    assert len(c.points) == 3  # three is the minimum
    c.move_point(0, (5, 5))
    assert max(c.points[0]) < 1
    ed.mirror_box.setChecked(True)
    assert symmetric(c.points) == ed.mirror_box.isChecked()


def test_crossing_curve_cannot_be_used(qapp):  # noqa: F811
    ed = SectionEditor(section=[[-0.8, -0.8], [0.8, 0.8], [0.8, -0.8], [-0.8, 0.8]])
    assert not ed.use_button.isEnabled() and "crosses" in ed.message.text()
    ed.mirror_box.setChecked(True)
    assert not ed.mirror_box.isChecked() and "mirrored" in ed.message.text()


def test_left_half_round_trip():
    half = left_half(DROP)
    assert half is not None and half[0][0] == half[-1][0] == 0.0
    assert symmetric(mirrored(half))


@pytest.fixture
def win(qapp, tmp_path):  # noqa: F811
    path = tmp_path / "cyl.png"
    cv2.imwrite(str(path), synthetic.cylinder()[0])
    w = MainWindow(str(path))
    w.canvas.resize(900, 650)
    w.canvas.fit_view()
    yield w
    w.close()


def test_cancelled_first_curve_returns_to_cylinder(win, monkeypatch):
    monkeypatch.setattr(app_module, "edit_section", lambda *a: None)
    win.kind_box.setCurrentIndex(2)
    assert win.kind() == "circle" and not win.section


def draw_freeform(win, monkeypatch):
    monkeypatch.setattr(app_module, "edit_section", lambda *a: DROP)
    win.kind_box.setCurrentIndex(2)
    draw_part(win.canvas, synthetic.cylinder()[1])


def test_draw_a_freeform_part(win, monkeypatch):
    draw_freeform(win, monkeypatch)
    assert win.model.results[0].kind == "free"
    assert win.model.specs[0].section == DROP
    win.canvas.grab()
    win.kind_box.setCurrentIndex(0)
    draw_part(win.canvas, synthetic.cylinder()[1])
    assert win.model.specs[1].kind == "circle" and win.model.specs[1].section == []


def export_with(win, monkeypatch, target, merge):
    def choose(dialog):
        dialog.merge.setChecked(merge)
        return QDialog.DialogCode.Accepted

    shown = []
    monkeypatch.setattr(ExportDialog, "exec", choose)
    monkeypatch.setattr(app_module.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    monkeypatch.setattr(app_module.QMessageBox, "information", lambda *a: shown.append(a[-1]))
    win.export_model()
    return [n for n in trimesh.load(target).geometry if "col" not in n], shown[-1]


def test_export_merged_or_separate(win, monkeypatch, tmp_path):
    pytest.importorskip("manifold3d")
    draw_freeform(win, monkeypatch)
    win.kind_box.setCurrentIndex(0)
    draw_part(win.canvas, synthetic.cylinder()[1])
    names, _ = export_with(win, monkeypatch, tmp_path / "a.glb", False)
    assert sorted(names) == ["part_0_freeform", "part_1_cylinder"]
    names, text = export_with(win, monkeypatch, tmp_path / "b.glb", True)
    assert names == ["b"] and "separate pieces" not in text
    assert len(win.model.results) == 2

    win.model.specs[1].translate = [500.0, 0.0, 0.0]
    _, text = export_with(win, monkeypatch, tmp_path / "c.glb", True)
    assert "2 separate pieces" in text
