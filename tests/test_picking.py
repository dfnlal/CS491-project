"""Which part is under the mouse (picking.py)."""

import numpy as np

from threesweep import synthetic
from threesweep.model import Model, PartSpec
from threesweep.picking import mesh_at, part_at


def test_the_smallest_part_under_the_mouse(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "photo.png"), synthetic.cylinder()[0])
    model = Model()
    model.load_image(str(tmp_path / "photo.png"))
    for half, top, end in ((60, 100, 400), (15, 200, 300)):  # a small part in front of a large one
        model.add_part(PartSpec("circle", [300 - half, top], [300 + half, top], [300, top + 6],
                                axis=[[300, top], [300, end]], straight_axis=True, radius_mode="constant"))
    assert part_at(model.results, np.array([300, 250])) == 1
    assert part_at(model.results, np.array([340, 250])) == 0
    assert part_at(model.results, np.array([500, 250])) is None
    edge = 300 + np.ptp(model.results[0].rings()[..., 0]) / 2
    assert part_at(model.results, np.array([edge + 12, 250])) is None
    assert part_at(model.results, np.array([edge + 12, 250]), reach=30) == 0


def test_a_handle_is_hit_on_the_handle_only():
    """Between the two ends of a bent part there is nothing to choose."""

    class Bent:
        def rings(self):
            return None

    t = np.linspace(0, np.pi, 30)
    centers = np.stack([100 * np.sin(t), 100 * np.cos(t)], axis=1)
    out = centers / 100
    rings = np.stack([centers - 10 * out, centers + 10 * out, centers], axis=1)
    at = lambda *p: part_at([Bent()], np.array(p, float), pixels=lambda i, r: rings)  # noqa: E731
    assert at(100, 0) == 0 and at(0, 95) == 0
    assert at(40, 0) is None


def test_the_mesh_in_front_is_hit():
    corners = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], float)
    faces = np.array([(0, 1, 2), (0, 2, 3)])
    near, far, beside = corners + [0, 0, -0.5], corners + [0, 0, 0.5], corners * 0.1 + [1.5, 0, 0]
    size = (400, 400)
    matrix = np.diag([0.5, 0.5, 1.0, 1.0])
    assert mesh_at(matrix, size, (200, 200), [(far, faces), (near, faces)]) == 1
    assert mesh_at(matrix, size, (200, 200), [(near, faces), (far, faces)]) == 0
    assert mesh_at(matrix, size, (350, 200), [(near, faces), (beside, faces)]) == 1  # 1.5 / 2 of the half width
    assert mesh_at(matrix, size, (5, 5), [(near, faces)]) is None
    assert mesh_at(matrix, size, (5, 5), []) is None
