"""Which part is under the mouse, on the photo and in the 3D view. No Qt in here."""

import cv2
import numpy as np

from .geometry import project


def part_at(results, p, reach=0.0, pixels=None):
    """Index of the part drawn at photo position p, or None. The smallest one wins.

    reach: how far outside a part still counts. pixels: the rings of a result
    in the photo, for photos other than the front one.
    """
    under = []
    for i, result in enumerate(results):
        rings = np.asarray(project(result.rings()) if pixels is None else pixels(i, result), dtype=np.float32)
        lo, hi = rings.min(axis=(0, 1)), rings.max(axis=(0, 1))
        if np.any(p < lo - reach) or np.any(p > hi + reach):
            continue
        between = (cv2.convexHull(np.concatenate(pair)) for pair in zip(rings[:-1], rings[1:]))
        if any(cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) >= -reach for hull in between):
            under.append((float(np.prod(hi - lo)), i))
    return min(under)[1] if under else None


def mesh_at(matrix, size, p, meshes):
    """Index of the mesh in front at screen position p, or None.

    matrix: 4 x 4, from the meshes' space to clip space. meshes: (vertices, faces).
    """
    target = np.array([2 * p[0] / size[0] - 1, 1 - 2 * p[1] / size[1]])
    best = None
    for i, (vertices, faces) in enumerate(meshes):
        clip = np.column_stack([vertices, np.ones(len(vertices))]) @ np.asarray(matrix).T
        w = np.maximum(clip[:, 3:], 1e-9)
        corners, depth = (clip[:, :2] / w)[faces] - target, (clip[:, 2] / w[:, 0])[faces]
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        weights = np.stack([b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0], c[:, 0] * a[:, 1] - c[:, 1] * a[:, 0],
                            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)
        total = weights.sum(axis=1)
        hit = ((weights >= 0).all(axis=1) | (weights <= 0).all(axis=1)) & (np.abs(total) > 1e-12)
        if hit.any():
            nearest = float(((weights[hit] * depth[hit]).sum(axis=1) / total[hit]).min())
            if best is None or nearest < best[0]:
                best = (nearest, i)
    return best and best[1]
