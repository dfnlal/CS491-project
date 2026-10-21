import json

import cv2
import numpy as np
import pytest
import trimesh

from threesweep import synthetic
from threesweep.edges import EdgeMap
from threesweep.export import export_frame, export_model
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders, simplify_slices
from threesweep.mesh import primitive_mesh, signed_volume, transform_vertices
from threesweep.model import Model, PartSpec
from threesweep.sweep import SweepOptions, build_primitive


def build(maker, **opts):
    img, strokes, truth = maker()
    res = build_primitive(strokes["kind"], strokes["s1"], strokes["s2"], strokes["s3"], strokes["axis"],
                          EdgeMap(img), SweepOptions(**opts))
    return img, strokes, truth, res


def test_straight_even_part_needs_only_its_ends():
    _, _, _, res = build(synthetic.cylinder, radius_mode="constant")
    assert list(simplify_slices(res, 0.01)) == [0, len(res.centers) - 1]


def test_curved_part_keeps_enough_slices():
    _, _, _, res = build(synthetic.bent_pipe)
    idx = simplify_slices(res, 0.01)
    assert 4 < len(idx) < len(res.centers)
    # the simplified axis stays within tolerance of the full one
    full = res.centers
    approx = np.array([np.interp(np.arange(len(full)), idx, full[idx, k]) for k in range(3)]).T
    size = np.ptp(full, axis=0).max()
    assert np.linalg.norm(full - approx, axis=1).max() < 0.03 * size


@pytest.mark.parametrize("maker", [synthetic.cylinder, synthetic.bent_pipe, synthetic.box])
def test_lod_levels_get_smaller_and_stay_closed(maker):
    _, _, _, res = build(maker)
    counts = []
    for level in LOD_LEVELS:
        v, f = primitive_mesh(res, **lod_args(res, level))
        assert signed_volume(v, f) > 0
        assert trimesh.Trimesh(v, f, process=True).is_watertight
        counts.append(len(f))
    assert counts[0] > counts[1] > counts[2] or res.kind == "rect" and counts[0] >= counts[1] >= counts[2]
    assert counts[2] < counts[0] / 4


def test_cylinder_collider_matches_part():
    _, strokes, truth, res = build(synthetic.cylinder, radius_mode="constant")
    cols = part_colliders(res, "can")
    assert len(cols) == 1 and cols[0].kind == "cylinder"
    c = cols[0]
    assert c.radius == pytest.approx(truth["radius"], rel=0.05)
    assert c.height == pytest.approx(res.length(), rel=0.05)
    assert trimesh.Trimesh(c.vertices, c.faces).is_convex
    # the collider's axis (local Y) follows the part's axis
    assert abs(c.rotation[:, 1] @ res.axes[0]) > 0.99


def test_box_collider_matches_box():
    _, _, truth, res = build(synthetic.box, radius_mode="constant", straight_axis=True)
    cols = part_colliders(res, "box")
    assert len(cols) == 1 and cols[0].kind == "box"
    got = sorted(2 * cols[0].half_extents)
    want = sorted([truth["width"], truth["height"], truth["depth"]])
    assert got == pytest.approx(want, rel=0.1)
    assert np.allclose(cols[0].rotation.T @ cols[0].rotation, np.eye(3), atol=1e-9)


def test_bent_pipe_gets_several_convex_pieces():
    _, _, truth, res = build(synthetic.bent_pipe)
    cols = part_colliders(res, "pipe")
    assert len(cols) >= 3
    hull_volume = sum(trimesh.Trimesh(c.vertices, c.faces).volume for c in cols)
    v, f = primitive_mesh(res)
    assert hull_volume == pytest.approx(signed_volume(v, f), rel=0.2)


def test_colliders_follow_3d_edits():
    _, _, _, res = build(synthetic.cylinder, radius_mode="constant")
    plain = part_colliders(res, "can")[0]
    place = lambda v: transform_vertices(v, (50, 0, 0), (0, 0, 0), (2, 2, 2), pivot=res.pivot())
    moved = part_colliders(res, "can", place=place)[0]
    assert moved.center[0] == pytest.approx(plain.center[0] + 50, abs=1e-6)
    assert moved.radius == pytest.approx(2 * plain.radius, rel=1e-6)


def test_export_with_lods_and_colliders(tmp_path):
    img, strokes, _ = synthetic.cylinder()
    cv2.imwrite(str(tmp_path / "photo.png"), img)
    model = Model()
    model.load_image(tmp_path / "photo.png")
    model.add_part(PartSpec(kind="circle", s1=list(strokes["s1"]), s2=list(strokes["s2"]),
                            s3=list(strokes["s3"]), axis=[list(p) for p in strokes["axis"]]))
    assert model.triangle_count(0) > model.triangle_count(1) > model.triangle_count(2)

    colliders = model.colliders()
    frame = export_frame(model.part_meshes(0))
    written = export_model(tmp_path / "can.glb", model.part_meshes(2), img, colliders, frame)
    assert [p.name for p in written] == ["can.glb", "can_colliders.json"]

    scene = trimesh.load(tmp_path / "can.glb")
    names = list(scene.geometry)
    assert any(n.endswith("-convcolonly") for n in names)
    assert any(n.startswith("part_0") and "col" not in n for n in names)

    data = json.loads((tmp_path / "can_colliders.json").read_text())
    c = data["colliders"][0]
    assert c["type"] == "cylinder" and 0 < c["radius"] < 0.5 and 0.5 < c["height"] <= 1.0
    assert np.linalg.norm(c["rotation_quaternion_xyzw"]) == pytest.approx(1)
