"""Export with both "Merge parts into one closed mesh" and "All levels in one file":
every detail level is merged on its own, and the levels form one Unity LOD Group."""

import os

import cv2
import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402

from threesweep.app import ExportDialog, MainWindow  # noqa: E402
from threesweep.export import CONVEX_COLLIDER_SUFFIX  # noqa: E402

from test_unity_export import can_spec, glb_json  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def export(qapp, tmp_path, monkeypatch, suffix, detail, colliders=True):
    img, spec = can_spec()
    cv2.imwrite(str(tmp_path / "photo.png"), img)
    win = MainWindow(str(tmp_path / "photo.png"))
    win.model.add_part(spec)

    def accept(dialog):
        dialog.detail.setCurrentIndex(detail(dialog))
        dialog.colliders.setChecked(colliders)
        dialog.merge.setChecked(True)
        return QDialog.DialogCode.Accepted

    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(ExportDialog, "exec", accept)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / f"can{suffix}"), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[2]))
    win.export_model()
    win.close()
    return out


@pytest.mark.parametrize("suffix", [".glb", ".obj"])
def test_merged_levels_in_one_file(qapp, tmp_path, monkeypatch, suffix):
    out = export(qapp, tmp_path, monkeypatch, suffix, lambda d: d.detail.count() - 1)
    levels = [f"part_0_merged_LOD{i}" for i in range(3)]
    if suffix == ".obj":
        names = [line[2:] for line in (out / "can.obj").read_text().splitlines() if line.startswith("o ")]
    else:
        names = [n["name"] for n in glb_json(out / "can.glb")["nodes"] if "mesh" in n]
    assert names == levels + ["part_0_cylinder_col0" + CONVEX_COLLIDER_SUFFIX]
    if suffix == ".glb":
        scene = trimesh.load(out / "can.glb")
        meshes = [scene.geometry[n] for n in levels]
        for m in meshes:  # .glb splits corners at texture seams; the shape itself is closed
            m.merge_vertices(merge_tex=True, merge_norm=True)
            assert m.is_watertight
        assert len(meshes[0].faces) > len(meshes[1].faces) > len(meshes[2].faces)


def test_merged_levels_in_separate_files_keep_the_file_name(qapp, tmp_path, monkeypatch):
    out = export(qapp, tmp_path, monkeypatch, ".glb", lambda d: d.detail.count() - 2, colliders=False)
    assert sorted(p.name for p in out.iterdir()) == ["can_LOD0.glb", "can_LOD1.glb", "can_LOD2.glb"]
    names = [n["name"] for n in glb_json(out / "can_LOD1.glb")["nodes"] if "mesh" in n]
    assert names == ["can"]
