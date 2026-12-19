"""Free-form cross-sections (FR17)."""

import json

import cv2
import numpy as np
import pytest
import trimesh

from threesweep import synthetic
from threesweep.export import export_frame, export_model
from threesweep.freeform import (
    convex_pieces,
    inner_radius,
    inset_outline,
    is_simple,
    placed_outline,
    polygon_area,
    section_outline,
    simplify_outline,
    triangulate,
)
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders
from threesweep.geometry import project
from threesweep.mesh import primitive_mesh, signed_volume
from threesweep.model import Model, PartSpec, upright_rotation
from threesweep.sweep import SweepOptions, build_primitive

ROUND = [[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
PEANUT = [[0, -0.45], [0.6, -0.8], [1, 0], [0.6, 0.8], [0, 0.45], [-0.6, 0.8], [-1, 0], [-0.6, -0.8]]
KIDNEY = [[-1, 0], [-0.6, -0.7], [0, -0.9], [0.6, -0.7], [1, 0], [0.6, 0.5], [0, 0.0], [-0.6, 0.5]]
DROP = [[0, -1], [0.5, 0.2], [0.35, 0.8], [-0.35, 0.8], [-0.5, 0.2]]
SECTIONS = {"round": ROUND, "peanut": PEANUT, "kidney": KIDNEY, "drop": DROP}


def build(section, strokes=None, **opts):
    strokes = strokes or synthetic.cylinder()[1]
    return build_primitive("free", strokes["s1"], strokes["s2"], strokes["s3"], strokes["axis"], None,
                           SweepOptions(section=section, **opts))


def closed(v, f):
    return signed_volume(v, f) > 0 and trimesh.Trimesh(v, f, process=True).is_watertight


@pytest.fixture(params=SECTIONS)
def section(request):
    return SECTIONS[request.param]


def test_curve_passes_through_its_control_points(section):
    out = section_outline(section, 400)
    for p in section:
        assert np.linalg.norm(out - p, axis=1).min() < 0.02
    assert polygon_area(out) > 0


@pytest.mark.parametrize("bad", [
    [], [[0, 0], [1, 1]], [[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 1], [1, 0], [0, 1]],
    [[0, 0], [0, 0], [1, 0], [0, 1]], [[0, 0], [1, float("nan")], [0, 1]], [[0, 0, 0]] * 4, "abcd", 5,
])
def test_unusable_sections_are_refused(bad):
    with pytest.raises(ValueError):
        section_outline(bad)


def test_round_section_matches_a_cylinder():
    strokes = synthetic.cylinder()[1]
    cyl = build_primitive("circle", strokes["s1"], strokes["s2"], strokes["s3"], strokes["axis"])
    free = build(ROUND)
    assert signed_volume(*primitive_mesh(free)) == pytest.approx(signed_volume(*primitive_mesh(cyl)), rel=0.02)
    assert np.allclose(free.axes, cyl.axes, atol=0.02)


@pytest.mark.parametrize("opts", [{}, {"hollow": (0.2, "start")}, {"hollow": (0.6, "end")}])
@pytest.mark.parametrize("pipe", [False, True])
def test_closed_at_every_detail_level(section, opts, pipe):
    res = build(section, synthetic.bent_pipe()[1] if pipe else None)
    counts, volumes = [], []
    for level in LOD_LEVELS:
        v, f = primitive_mesh(res, **lod_args(res, level), **opts)
        assert closed(v, f)
        counts.append(len(f))
        volumes.append(signed_volume(v, f))
    assert counts[0] > counts[1] > counts[2]
    assert volumes[2] == pytest.approx(volumes[0], rel=0.2)


def test_volume_is_area_times_length(section):
    res = build(section, radius_mode="constant")
    expected = polygon_area(res.profile.shape) * res.length()
    assert signed_volume(*primitive_mesh(res)) == pytest.approx(expected, rel=1e-3)


def test_caps_fill_the_section_exactly(section):
    out = section_outline(section)
    tris = out[triangulate(out)]
    areas = 0.5 * np.cross(np.pad(tris[:, 1] - tris[:, 0], ((0, 0), (0, 1))), np.pad(tris[:, 2] - tris[:, 0], ((0, 0), (0, 1))))[:, 2]
    assert len(tris) == len(out) - 2 and areas.min() > -1e-12
    assert areas.sum() == pytest.approx(polygon_area(out))


def test_wall_has_the_asked_thickness(section):
    from threesweep.freeform import distance_to_outline

    out = section_outline(section)
    inner, t = inset_outline(out, 0.2 * inner_radius(out))
    assert t == pytest.approx(0.2 * inner_radius(out))
    assert distance_to_outline(inner, out).min() >= 0.9 * t
    assert is_simple(inner)


def random_section(rng):
    n = int(rng.integers(3, 14))
    a = np.sort(rng.uniform(0, 2 * np.pi, n))
    return np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform(0.25, 1.0, (n, 1)) * [1.0, rng.uniform(0.2, 3.0)]


def test_random_sections_never_break_the_mesh():
    rng = np.random.default_rng(1)
    done = 0
    while done < 60:
        pts = random_section(rng)
        try:
            res = build(pts.tolist())
        except ValueError:
            continue  # refused with a message, which is fine
        done += 1
        for level in LOD_LEVELS:
            for hollow in (None, (float(rng.uniform(0.03, 0.8)), "start")):
                v, f = primitive_mesh(res, hollow=hollow, **lod_args(res, level))
                assert closed(v, f), (pts.tolist(), level.name, hollow)


def test_detail_levels_keep_width_and_shape(section):
    out = section_outline(section)
    low = simplify_outline(out, 0.03)
    assert len(low) < len(out) / 3
    assert np.allclose(np.ptp(low, axis=0), np.ptp(out, axis=0))
    assert polygon_area(low) == pytest.approx(polygon_area(out), rel=0.1)


def test_colliders_are_convex_and_cover_the_part(section):
    res = build(section, radius_mode="constant")
    cols = part_colliders(res, "p")
    hulls = [trimesh.Trimesh(c.vertices, c.faces) for c in cols]
    assert all(h.is_convex for h in hulls)
    solid = signed_volume(*primitive_mesh(res))
    assert sum(h.volume for h in hulls) == pytest.approx(solid, rel=0.12)
    assert len(convex_pieces(section_outline(ROUND))) == 1
    d = cols[0].to_dict()
    assert d["type"] == "convex" and len(d["vertices"]) >= 6
    json.dumps(d)


def test_hollow_colliders_leave_the_inside_free():
    res = build(KIDNEY, radius_mode="constant")
    cols = part_colliders(res, "p", hollow=(0.2, "start"))
    total = sum(trimesh.Trimesh(c.vertices, c.faces).volume for c in cols)
    assert total < 0.75 * signed_volume(*primitive_mesh(res))
    assert total == pytest.approx(signed_volume(*primitive_mesh(res, hollow=(0.2, "start"))), rel=0.25)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("s3", [(200, 130), (200, 70)])
@pytest.mark.parametrize("end", [(200, 320), (200, -120)])
def test_part_looks_like_the_drawn_section(swap, s3, end):
    """The 3D end outline lands on the outline shown while drawing."""
    s1, s2 = (150, 100), (250, 100)
    if swap:
        s1, s2 = s2, s1
    res = build_primitive("free", s1, s2, s3, [(200, 100), end], None, SweepOptions(section=DROP))
    seen, drawn = project(res.rings()[0]), placed_outline(s1, s2, s3, DROP)
    assert max(np.linalg.norm(drawn - p, axis=1).min() for p in seen) < 0.5
    assert np.ptp(drawn[:, 0]) == pytest.approx(100, abs=0.5)
    # the drop's pointed end is up in the editor, so it is up in the photo
    top = drawn[np.argmin(drawn[:, 1])]
    assert top[0] == pytest.approx(200, abs=3)


def make_model(tmp_path, section=KIDNEY):
    img, strokes, _ = synthetic.cylinder()
    cv2.imwrite(str(tmp_path / "photo.png"), img)
    model = Model()
    model.load_image(tmp_path / "photo.png")
    model.add_part(PartSpec(kind="free", s1=list(strokes["s1"]), s2=list(strokes["s2"]), s3=list(strokes["s3"]),
                            axis=[list(p) for p in strokes["axis"]], section=section))
    return model


def test_edit_save_reopen_and_export(tmp_path):
    model = make_model(tmp_path)
    spec = model.specs[0]
    spec.translate, spec.rotate, spec.scale = [10.0, 0, 0], [0, 30.0, 0], [1.5, 1, 1]
    spec.hollow, spec.wall = True, 0.3
    model.save(tmp_path / "p.json")

    again = Model()
    again.load(tmp_path / "p.json")
    assert again.part_name(0) == "part_0_freeform"
    assert np.allclose(again.part_mesh(0).vertices, model.part_mesh(0).vertices)

    for lod in range(3):
        mesh = again.part_mesh(0, lod)
        assert closed(mesh.vertices, mesh.faces)
        written = export_model(tmp_path / f"m{lod}.glb", [mesh], again.texture_image(), again.colliders(),
                               export_frame(again.part_meshes()))
        assert all(p.stat().st_size for p in written)
    scene = trimesh.load(tmp_path / "m0.glb")
    assert "part_0_freeform" in scene.geometry


def test_section_can_be_changed_later(tmp_path):
    model = make_model(tmp_path)
    before = model.part_mesh(0).vertices
    model.specs[0].scale = [2.0, 1.0, 1.0]
    model.set_section(0, PEANUT)
    assert model.specs[0].scale == [2.0, 1.0, 1.0]  # 3D edits stay
    assert not np.allclose(model.part_mesh(0).vertices, before)
    good = model.specs[0].section
    with pytest.raises(ValueError):
        model.set_section(0, [[0, 0], [1, 1], [1, 0], [0, 1]])
    assert model.specs[0].section == good and len(model.results) == 1
    assert np.allclose(upright_rotation(model.results) @ upright_rotation(model.results).T, np.eye(3))
