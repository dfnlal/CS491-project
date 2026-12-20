"""Write photos of one rocket from four sides to samples/multiview/.

The photos differ in scale and position on purpose, like photos taken by
hand; the common points marked by the user have to make up for it.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from threesweep.multiview import ACROSS, VIEWS  # noqa: E402

BODY = [(0, 700), (28, 660), (58, 600), (82, 530), (95, 440), (98, 340), (88, 230), (70, 150), (60, 120)]  # radius, height
FIN = [(75, 290), (185, 170), (190, 40), (150, 70), (72, 160)]  # distance from the axis, height
FIN_HALF = 8
# view: photo size, pixels per unit, position of the axis and of height 0
PHOTOS = {"front": (700, 900, 1.1, 350, 840), "right": (640, 820, 0.95, 330, 750),
          "back": (760, 900, 1.15, 370, 860), "left": (600, 760, 0.9, 290, 700)}


def lathe(points):
    return trimesh.creation.revolve(np.array(points, float), sections=96).apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # height along Y


def rocket():
    """[(mesh, BGR color)], Y up, front toward +Z."""
    split = 540
    r = np.interp(split, [h for _, h in BODY][::-1], [r for r, _ in BODY][::-1])
    nose = [p for p in BODY if p[1] > split] + [(r, split), (0, split)]
    hull = [(0, split), (r, split)] + [p for p in BODY if p[1] < split] + [(0, 120)]
    parts = [(lathe(nose[::-1]), (60, 60, 215)), (lathe(hull[::-1]), (235, 235, 235)),
             (lathe([(0, 70), (42, 70), (52, 121), (0, 121)]), (95, 85, 80))]
    for angle in (0, 90, 180, 270):
        a, b = np.array(FIN, float), np.array(FIN, float)
        v = np.concatenate([np.column_stack([a, np.full(len(a), -FIN_HALF)]), np.column_stack([b, np.full(len(b), FIN_HALF)])])
        side = []
        for i in range(len(a)):
            j = (i + 1) % len(a)
            side += [[i, j, len(a) + j], [i, len(a) + j, len(a) + i]]
        faces = [[0, 1, 4], [1, 2, 3], [1, 3, 4]]
        faces += [[p + 5 for p in f[::-1]] for f in faces]
        fin = trimesh.Trimesh(v, faces + side, process=False)
        fin.apply_transform(trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0]))
        parts.append((fin, (60, 60, 215)))
    for radius, color, depth in ((40, (95, 85, 80), 99), (29, (225, 170, 90), 101)):  # window, at the front only
        disc = trimesh.creation.cylinder(radius, 2 * 6, sections=64)
        disc.apply_translation([0, 420, depth])
        parts.append((disc, color))
    return parts


def render(parts, view):
    w, h, scale, cx, cy = PHOTOS[view]
    axis, sign = ACROSS[view]
    toward = {"front": [0, 0, 1], "back": [0, 0, -1], "right": [1, 0, 0], "left": [-1, 0, 0]}[view]
    color = np.full((h, w, 3), 246.0)
    depth = np.full((h, w), -np.inf)
    light = np.array([0.25, 0.55, 0.0]) + np.array(toward)
    light = light / np.linalg.norm(light)
    for mesh, base in parts:
        normals = mesh.vertex_normals if len(mesh.faces) > 200 else None
        for f, face in enumerate(mesh.faces):
            p = mesh.vertices[face]
            x, y, z = sign * p[:, axis] * scale + cx, cy - p[:, 1] * scale, p @ toward
            x0, x1, y0, y1 = int(x.min()), int(x.max()) + 2, int(y.min()), int(y.max()) + 2
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
            if abs(area) < 1e-9:
                continue
            b1 = ((gx - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (gy - y[0])) / area
            b2 = ((x[1] - x[0]) * (gy - y[0]) - (gx - x[0]) * (y[1] - y[0])) / area
            weights = np.stack([1 - b1 - b2, b1, b2], axis=-1)
            z_at = weights @ z
            hit = (weights >= -1e-6).all(axis=-1) & (z_at > depth[y0:y1, x0:x1])
            n = mesh.face_normals[f][None] if normals is None else weights[hit] @ normals[face]
            n = np.where(n @ np.array(toward, float)[:, None] < 0, -n, n)  # the side that is seen
            shade = 0.45 + 0.55 * np.clip(n @ light / np.linalg.norm(n, axis=-1), 0, 1)
            color[y0:y1, x0:x1][hit] = np.array(base) * shade[:, None]
            depth[y0:y1, x0:x1][hit] = z_at[hit]
    return cv2.GaussianBlur(color.clip(0, 255).astype(np.uint8), (3, 3), 0.6)


def main():
    out = ROOT / "samples" / "multiview"
    out.mkdir(parents=True, exist_ok=True)
    parts = rocket()
    for view in VIEWS:
        path = out / f"rocket_{view}.png"
        cv2.imencode(".png", render(parts, view))[1].tofile(str(path))
        print("wrote", path)


if __name__ == "__main__":
    main()
