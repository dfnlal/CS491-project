"""Export for Unity: all detail levels in one file, and collider objects in both formats."""

import json
import os
import struct

import cv2
import numpy as np
import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402

from threesweep import synthetic  # noqa: E402
from threesweep.app import ExportDialog, MainWindow  # noqa: E402
from threesweep.export import CONVEX_COLLIDER_SUFFIX, export_frame, export_model, lod_group_parts  # noqa: E402
from threesweep.gameready import LOD_LEVELS  # noqa: E402
from threesweep.model import Model, PartSpec  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def can_spec():
    img, strokes, _ = synthetic.cylinder()
    spec = PartSpec(kind="circle", s1=list(strokes["s1"]), s2=list(strokes["s2"]),
                    s3=list(strokes["s3"]), axis=[list(p) for p in strokes["axis"]])
    return img, spec


@pytest.fixture
def can(tmp_path):
    img, spec = can_spec()
    cv2.imwrite(str(tmp_path / "photo.png"), img)
    model = Model()
    model.load_image(tmp_path / "photo.png")
    model.add_part(spec)
    return model, img


def all_levels(model):
    return lod_group_parts([model.part_meshes(i) for i in range(len(LOD_LEVELS))])


def glb_json(path):
    data = path.read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20 : 20 + length])


def test_lod_group_parts_are_named_by_level(can):
    model, _ = can
    parts = all_levels(model)
    assert [p.name for p in parts] == [f"part_0_cylinder_LOD{i}" for i in range(3)]
    assert len(parts[0].faces) > len(parts[1].faces) > len(parts[2].faces)
    assert model.part_meshes(0)[0].name == "part_0_cylinder"  # the model's own parts keep their names


def test_one_glb_holds_every_level_and_the_colliders(can, tmp_path):
    model, img = can
    frame = export_frame(model.part_meshes(0))
    written = export_model(tmp_path / "can.glb", all_levels(model), img, model.colliders(), frame)
    assert [p.name for p in written] == ["can.glb", "can_colliders.json"]

    data = glb_json(tmp_path / "can.glb")
    names = [n["name"] for n in data["nodes"] if "mesh" in n]
    assert names == [
        "part_0_cylinder_LOD0", "part_0_cylinder_LOD1", "part_0_cylinder_LOD2",
        "part_0_cylinder_col0" + CONVEX_COLLIDER_SUFFIX,
    ]
    # the photo is stored once, however many levels use it
    assert len(data["images"]) == 1 and len(data["materials"]) == 1

    # every level sits in the same place, so Unity can swap one for another
    scene = trimesh.load(tmp_path / "can.glb")
    full = scene.geometry["part_0_cylinder_LOD0"].bounds
    for name in ("part_0_cylinder_LOD1", "part_0_cylinder_LOD2"):
        assert np.abs(scene.geometry[name].bounds - full).max() < 0.03
    assert full[0][1] == pytest.approx(0, abs=1e-6)


def test_obj_gets_the_same_collider_objects_as_glb(can, tmp_path):
    model, img = can
    colliders = model.colliders()
    frame = export_frame(model.part_meshes(0))
    export_model(tmp_path / "can.obj", all_levels(model), img, colliders, frame)
    export_model(tmp_path / "can.glb", all_levels(model), img, colliders, frame)

    text = (tmp_path / "can.obj").read_text()
    name = "part_0_cylinder_col0" + CONVEX_COLLIDER_SUFFIX
    objects = [line[2:] for line in text.splitlines() if line.startswith("o ")]
    assert objects == [f"part_0_cylinder_LOD{i}" for i in range(3)] + [name]
    # Unity splits an .obj only at "g" lines; without them it imports one mesh called "default"
    lines = text.splitlines()
    assert [lines[i + 1] for i, line in enumerate(lines) if line.startswith("o ")] == [f"g {o}" for o in objects]
    assert "newmtl collider" in (tmp_path / "can.mtl").read_text()

    # the collider's faces point at its own vertices, after all the parts' vertices
    block = text.split(f"o {name}\n")[1].splitlines()
    count = sum(line.startswith("v ") for line in text.splitlines())
    own = sum(line.startswith("v ") for line in block)
    faces = np.array([line.split()[1:] for line in block if line.startswith("f ")], dtype=int)
    assert faces.min() == count - own + 1 and faces.max() == count

    vertices = np.array([line.split()[1:] for line in block if line.startswith("v ")], dtype=float)
    hull = trimesh.Trimesh(vertices, faces - faces.min(), process=False)
    assert hull.is_convex and hull.volume > 0
    in_glb = trimesh.load(tmp_path / "can.glb").geometry[name]
    assert np.abs(hull.bounds - in_glb.bounds).max() < 1e-5


def test_obj_without_colliders_is_unchanged(can, tmp_path):
    model, img = can
    export_model(tmp_path / "can.obj", model.part_meshes(0), img)
    assert CONVEX_COLLIDER_SUFFIX not in (tmp_path / "can.obj").read_text()
    assert "collider" not in (tmp_path / "can.mtl").read_text()
    assert not (tmp_path / "can_colliders.json").exists()


def test_export_dialog_offers_all_levels_in_one_file(qapp, can):
    model, _ = can
    dialog = ExportDialog(None, model)
    assert dialog.values() == ([0], True, False)
    dialog.detail.setCurrentIndex(len(LOD_LEVELS))
    assert dialog.values() == ([0, 1, 2], True, False)
    dialog.detail.setCurrentIndex(len(LOD_LEVELS) + 1)
    assert "Unity" in dialog.detail.currentText()
    assert dialog.values() == ([0, 1, 2], True, True)


@pytest.mark.parametrize("suffix", [".glb", ".obj"])
def test_app_exports_one_file_for_unity(qapp, tmp_path, monkeypatch, suffix):
    img, spec = can_spec()
    cv2.imwrite(str(tmp_path / "photo.png"), img)
    win = MainWindow(str(tmp_path / "photo.png"))
    win.model.add_part(spec)

    def accept_one_file(dialog):
        dialog.detail.setCurrentIndex(dialog.detail.count() - 1)
        return QDialog.DialogCode.Accepted

    out = tmp_path / "out"
    out.mkdir()
    shown = []
    monkeypatch.setattr(ExportDialog, "exec", accept_one_file)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / f"can{suffix}"), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    win.export_model()
    win.close()

    extra = ["can.mtl", "can_texture.png"] if suffix == ".obj" else []
    assert sorted(p.name for p in out.iterdir()) == sorted([f"can{suffix}", "can_colliders.json"] + extra)
    assert len(shown) == 1 and "can_colliders.json" in shown[0]
    if suffix == ".obj":
        names = [line[2:] for line in (out / "can.obj").read_text().splitlines() if line.startswith("o ")]
    else:
        names = [n["name"] for n in glb_json(out / "can.glb")["nodes"] if "mesh" in n]
    assert names == [f"part_0_cylinder_LOD{i}" for i in range(3)] + ["part_0_cylinder_col0" + CONVEX_COLLIDER_SUFFIX]
