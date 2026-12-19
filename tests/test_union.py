"""Merging parts into one closed mesh (FR19)."""

import builtins

import cv2
import numpy as np
import pytest
import trimesh

from threesweep import synthetic
from threesweep.export import export_model
from threesweep.mesh import PartMesh, signed_volume
from threesweep.model import Model, PartSpec
from threesweep.union import MergeError, merge_parts

pytest.importorskip("manifold3d")


def from_trimesh(mesh, name="p", kind="rect"):
    v = np.asarray(mesh.vertices, float)
    return PartMesh(name, kind, v, np.asarray(mesh.faces), np.stack([v[:, 0], v[:, 1]], 1))


def box(size, at):
    m = trimesh.creation.box(size)
    m.apply_translation(at)
    return from_trimesh(m)


def check_closed(mesh):
    t = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    t.merge_vertices(merge_tex=True, merge_norm=True)
    assert t.is_watertight and t.is_winding_consistent
    return t.volume


def test_table_has_the_true_volume():
    top = box((10, 1, 6), (0, 5, 0))
    legs = [box((1, 5, 1), (x, 2.4, z)) for x in (-4, 4) for z in (-2, 2)]  # 0.4 up into the top
    merged = merge_parts([top] + legs)
    assert merged.pieces == 1
    assert check_closed(merged.mesh) == pytest.approx(60 + 4 * (4.6), rel=1e-6)


def test_crossing_cylinders_have_the_true_volume():
    """Two equal cylinders crossing at a right angle share 16 r^3 / 3."""
    r, h = 1.0, 6.0
    a = trimesh.creation.cylinder(r, h, sections=96)
    b = a.copy()
    b.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    merged = merge_parts([from_trimesh(a), from_trimesh(b)])
    assert check_closed(merged.mesh) == pytest.approx(2 * np.pi * r**2 * h - 16 * r**3 / 3, rel=0.05)


def test_texture_stays_on_its_surface():
    merged = merge_parts([box((4, 4, 4), (0, 0, 0)), box((2, 2, 6), (1, 1, 2))]).mesh
    assert np.allclose(merged.uv, merged.vertices[:, :2], atol=1e-6)


def test_flat_sides_keep_their_hard_edges():
    """Corners stay split, one copy per side, when the box came in that way."""
    b = trimesh.creation.box((2, 2, 2))
    v = b.vertices[b.faces].reshape(-1, 3)
    part = PartMesh("b", "rect", v, np.arange(36).reshape(-1, 3), v[:, :2])
    assert len(merge_parts([part]).mesh.vertices) >= 24


def test_parts_that_do_not_touch_are_counted():
    assert merge_parts([box((1, 1, 1), (0, 0, 0)), box((1, 1, 1), (5, 0, 0))]).pieces == 2


def test_open_mesh_is_refused_by_name():
    b = box((1, 1, 1), (0, 0, 0))
    b.name, b.faces = "part_3_cuboid", b.faces[:-1]
    with pytest.raises(MergeError, match="part_3_cuboid"):
        merge_parts([b])
    with pytest.raises(MergeError):
        merge_parts([])


def test_missing_library_gives_a_message(monkeypatch):
    real = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "manifold3d":
            raise ImportError("blocked by policy")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(MergeError, match="separate objects"):
        merge_parts([box((1, 1, 1), (0, 0, 0))])


def part(strokes, **kw):
    return PartSpec(kind=kw.pop("kind", None) or strokes["kind"], s1=list(strokes["s1"]), s2=list(strokes["s2"]),
                    s3=list(strokes["s3"]), axis=[list(p) for p in strokes["axis"]], **kw)


@pytest.mark.parametrize("hollow", [False, True])
def test_modeled_parts_merge_at_every_detail_level(tmp_path, hollow):
    img, strokes, _ = synthetic.cylinder()
    cv2.imwrite(str(tmp_path / "photo.png"), img)
    model = Model()
    model.load_image(tmp_path / "photo.png")
    model.add_part(part(strokes, hollow=hollow))
    handle = {"s1": (235, 150), "s2": (235, 170), "s3": (235, 160), "axis": [(235, 160), (300, 170), (310, 220), (235, 260)]}
    model.add_part(part(handle, kind="circle"))
    foot = {"s1": (160, 300), "s2": (240, 300), "s3": (200, 310), "axis": [(200, 300), (200, 350)]}
    model.add_part(part(foot, kind="free", section=[[0, -1], [1, 0], [0.3, 0.8], [-0.3, 0.8], [-1, 0]]))
    assert len(model.results) == 3

    for lod in range(3):
        parts = model.part_meshes(lod)
        merged = merge_parts(parts)
        assert merged.pieces == 1
        volume = check_closed(merged.mesh)
        each = [signed_volume(p.vertices, p.faces) for p in parts]
        assert max(each) < volume < sum(each)

    written = export_model(tmp_path / "one.glb", [merged.mesh], model.texture_image(), model.colliders())
    scene = trimesh.load(written[0])
    solid = [n for n in scene.geometry if "col" not in n]
    assert solid == ["merged"]
    assert len(model.part_meshes()) == 3  # the project keeps its parts
