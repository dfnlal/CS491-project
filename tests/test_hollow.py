import numpy as np
import pytest
import trimesh

from threesweep import synthetic
from threesweep.edges import EdgeMap
from threesweep.gameready import LOD_LEVELS, lod_args, part_colliders
from threesweep.mesh import primitive_mesh, signed_volume
from threesweep.sweep import SweepOptions, build_primitive


def build(maker, **opts):
    img, strokes, truth = maker()
    res = build_primitive(strokes["kind"], strokes["s1"], strokes["s2"], strokes["s3"], strokes["axis"],
                          EdgeMap(img), SweepOptions(**opts))
    return res, truth


@pytest.mark.parametrize("maker", [synthetic.cylinder, synthetic.box])
@pytest.mark.parametrize("open_end", ["start", "end"])
def test_hollow_mesh_is_closed_and_outward(maker, open_end):
    res, _ = build(maker, radius_mode="constant")
    v, f = primitive_mesh(res, hollow=(0.2, open_end))
    assert signed_volume(v, f) > 0
    assert trimesh.Trimesh(v, f, process=True).is_watertight


def test_cup_volume_matches_wall_thickness():
    res, truth = build(synthetic.cylinder, radius_mode="constant")
    r, length = res.radii()[0], res.length()
    for wall in (0.1, 0.3, 0.6):
        v, f = primitive_mesh(res, hollow=(wall, "start"))
        t = wall * r
        inner_r = r - t
        # outer cylinder minus the inside, which stops one wall thickness above the bottom
        expected = np.pi * r**2 * length - np.pi * inner_r**2 * (length - t)
        assert signed_volume(v, f) == pytest.approx(expected, rel=0.06)


def test_thicker_wall_means_more_material():
    res, _ = build(synthetic.cylinder, radius_mode="constant")
    vols = [signed_volume(*primitive_mesh(res, hollow=(w, "start"))) for w in (0.05, 0.2, 0.5)]
    solid = signed_volume(*primitive_mesh(res))
    assert vols[0] < vols[1] < vols[2] < solid


def inside_convex(c, point):
    """True if point is inside the collider's convex hull."""
    tri = c.vertices[c.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return bool(np.all(np.einsum("ij,ij->i", normals, point - tri[:, 0]) <= 1e-6))


def test_open_end_choice():
    res, _ = build(synthetic.cylinder, radius_mode="constant")
    r = res.radii()[0]
    for open_end, open_i, closed_i in (("start", 0, -1), ("end", -1, 0)):
        v, f = primitive_mesh(res, hollow=(0.2, open_end))
        # no cap across the open end: nothing near the axis there
        assert np.linalg.norm(v - res.centers[open_i], axis=1).min() > 0.5 * r
        # the floor's center sits on the axis, one wall thickness from the closed end
        d = np.linalg.norm(v - res.centers[closed_i], axis=1)
        floor_center = v[np.argmin(np.where(d > 1.0, d, np.inf))]
        assert np.linalg.norm(floor_center - res.centers[closed_i]) == pytest.approx(0.2 * r, abs=6.0)


def test_too_thick_wall_on_a_flat_part_falls_back_to_solid():
    res, _ = build(synthetic.cylinder, radius_mode="constant")
    res.centers = res.centers[:2].copy()  # make the part almost flat
    res.axes, res.us, res.scales = res.axes[:2], res.us[:2], res.scales[:2]
    v, f = primitive_mesh(res, hollow=(0.8, "start"))
    assert np.allclose(signed_volume(v, f), signed_volume(*primitive_mesh(res)))


def test_hollow_lods_stay_closed():
    res, _ = build(synthetic.cylinder)
    for level in LOD_LEVELS:
        v, f = primitive_mesh(res, hollow=(0.2, "start"), **lod_args(res, level))
        assert trimesh.Trimesh(v, f, process=True).is_watertight


def test_hollow_colliders_leave_room_inside():
    res, truth = build(synthetic.cylinder, radius_mode="constant")
    cols = part_colliders(res, "cup", hollow=(0.2, "start"))
    assert len(cols) == 1 + 12  # floor + one wall piece per side of the 12-sided collider profile
    axis_point = res.centers[len(res.centers) // 2]
    for c in cols[1:]:
        assert trimesh.Trimesh(c.vertices, c.faces).is_convex
        assert not inside_convex(c, axis_point)  # the inside of the cup is free
    near_bottom = res.centers[-1] + 0.5 * (res.centers[-2] - res.centers[-1])
    assert inside_convex(cols[0], near_bottom)  # the floor is solid
