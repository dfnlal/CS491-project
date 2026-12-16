"""The 3D view samples the photo per pixel through each corner's UV."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from threesweep.texmesh import PhotoTexture, TexturedMesh, vertex_shades  # noqa: E402

LIGHT = np.array([0.0, 1.0, 0.0])  # the quad faces +Y


def quad():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 3, 2]])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return v, f, uv


def test_each_corner_keeps_its_uv_with_the_photo_top_row_first():
    app = QApplication.instance() or QApplication([])  # noqa: F841 (must stay alive)
    v, f, uv = quad()
    item = TexturedMesh(PhotoTexture(), LIGHT, vertexes=v, faces=f, uv=uv, smooth=False)
    data = item.data.reshape(-1, 6)
    assert data.shape == (6, 6)
    assert np.allclose(data[:, :3], v[f].reshape(-1, 3))
    assert np.allclose(data[:, 3], uv[f][..., 0].ravel())
    assert np.allclose(data[:, 4], 1.0 - uv[f][..., 1].ravel())


def test_faces_toward_the_light_are_brighter():
    v, f, _ = quad()
    lit = vertex_shades(v, f, LIGHT, smooth=False)
    dark = vertex_shades(v, f, -LIGHT, smooth=False)
    assert np.allclose(lit, 1.0) and np.allclose(dark, 0.55)


def test_back_takes_its_color_from_the_front_of_its_own_slice(tmp_path):
    import cv2
    from scipy.spatial import cKDTree

    from threesweep import synthetic
    from threesweep.mesh import back_to_front, primitive_mesh
    from threesweep.model import Model, PartSpec

    img, st, _ = synthetic.cylinder()
    cv2.imwrite(str(tmp_path / "c.png"), img)
    m = Model()
    m.load_image(tmp_path / "c.png")
    m.add_part(PartSpec(kind="circle", s1=list(st["s1"]), s2=list(st["s2"]), s3=list(st["s3"]),
                        axis=[list(p) for p in st["axis"]]))
    r = m.results[0]
    v, _ = primitive_mesh(r)
    a = r.axes[0]
    for mode in ("repeat", "mirror"):
        moved = back_to_front(v, r, mode)
        assert np.allclose((moved - v) @ a, 0.0, atol=1e-6)  # same height along the axis
        c = r.centers[cKDTree(r.centers).query(v)[1]]
        side = moved - c - np.outer(np.einsum("ij,j->i", moved - c, a), a)
        view = np.array([0.0, 0.0, 1.0]) - a[2] * a
        assert (side @ view > -1e-6).all()  # all on the side the photo shows


def test_a_cap_facing_the_camera_keeps_its_own_texture():
    from threesweep.mesh import back_to_front

    class Flat:
        centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -10.0]])
        axes = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])

    phi = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    disc = np.vstack([[0.0, 0.0, 0.0], np.stack([np.cos(phi), np.sin(phi), np.zeros(12)], 1)])
    fan = np.array([[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)])
    assert np.allclose(back_to_front(disc, Flat, "repeat", fan), disc)
