"""Game-ready output: lower-detail versions (LOD) and physics colliders.

Because every part is a known primitive (a swept circle or rectangle),
both come almost for free, which a single mesh from an AI generator
cannot offer:

- LOD: fewer points around the profile, and only the slices needed to
  follow the shape (straight, even parts need just their two ends).
- Colliders: each part becomes a few simple convex pieces, plus an exact
  description (box or cylinder with size and rotation) for engines.
"""

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .freeform import convex_pieces, simplify_outline
from .geometry import normalize
from .mesh import hollow_layout, inset_shape


@dataclass(frozen=True)
class LodLevel:
    name: str
    label: str
    segments: int  # points around a circular profile
    tolerance: float  # allowed shape error, relative to the part's size


LOD_LEVELS = (
    LodLevel("LOD0", "High", 48, 0.0),
    LodLevel("LOD1", "Medium", 16, 0.01),
    LodLevel("LOD2", "Low", 8, 0.03),
)

# A curve may lose a bit more than the axis does; a round section then gets
# about as many points as a cylinder does at the same level.
CURVE_TOLERANCE = 1.5

COLLIDER_LEVEL = LodLevel("collider", "Collider", 12, 0.04)


def lod_shape(profile, segments, tolerance=0.0):
    """Profile outline with `segments` points. Rectangles keep their 4 corners;
    free-form curves keep the points they need to stay within `tolerance`."""
    if profile.kind == "free":
        return simplify_outline(profile.shape, CURVE_TOLERANCE * tolerance)
    if profile.kind != "circle":
        return profile.shape
    radius = float(np.linalg.norm(profile.shape, axis=1).max())
    phi = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    return radius * np.stack([np.cos(phi), np.sin(phi)], axis=1)


def simplify_slices(result, tolerance):
    """Indices of the slices to keep so the shape changes by at most
    tolerance x part size (Douglas-Peucker on center + size along the axis)."""
    n = len(result.centers)
    if tolerance <= 0 or n <= 2:
        return np.arange(n)
    feats = np.concatenate([result.centers, result.radii()[:, None]], axis=1)
    size = max(float(np.ptp(result.centers, axis=0).max()), 2.0 * float(result.radii().max()), 1e-9)
    tol = tolerance * size
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        t = (np.arange(i + 1, j) - i) / (j - i)
        line = feats[i] + t[:, None] * (feats[j] - feats[i])
        err = np.linalg.norm(feats[i + 1 : j] - line, axis=1)
        k = int(np.argmax(err))
        if err[k] > tol:
            m = i + 1 + k
            keep.add(m)
            stack += [(i, m), (m, j)]
    return np.array(sorted(keep))


def lod_args(result, level):
    """shape / slices arguments for mesh.part_mesh at this detail level."""
    return {"shape": lod_shape(result.profile, level.segments, level.tolerance), "slices": simplify_slices(result, level.tolerance)}


@dataclass
class Collider:
    name: str
    part: str
    kind: str  # "box", "cylinder" or "convex" (a piece of a free-form part)
    center: np.ndarray  # (3,)
    rotation: np.ndarray  # (3, 3); box: columns are its axes; cylinder: column 1 (Y) is its axis
    half_extents: np.ndarray  # box only, along the rotation's columns
    radius: float  # cylinder only
    height: float  # cylinder only (full length)
    vertices: np.ndarray  # convex hull, for engines that take collision meshes
    faces: np.ndarray

    def to_dict(self):
        q = Rotation.from_matrix(self.rotation).as_quat()  # x, y, z, w
        d = {
            "name": self.name,
            "part": self.part,
            "type": self.kind,
            "center": [round(float(x), 6) for x in self.center],
            "rotation_quaternion_xyzw": [round(float(x), 6) for x in q],
        }
        if self.kind == "box":
            d["half_extents"] = [round(float(x), 6) for x in self.half_extents]
        elif self.kind == "convex":
            d["vertices"] = [[round(float(x), 6) for x in v] for v in self.vertices]
        else:
            d["radius"] = round(float(self.radius), 6)
            d["height"] = round(float(self.height), 6)
            d["axis"] = "local Y"
        return d

    def transformed(self, offset, scale):
        """Same collider after the export move/scale (uniform scale only)."""
        return Collider(
            self.name, self.part, self.kind, (self.center - offset) * scale, self.rotation,
            self.half_extents * scale, self.radius * scale, self.height * scale,
            (self.vertices - offset) * scale, self.faces,
        )


def _frame_from(axis, hint):
    """Right-handed rotation with columns (x, y, z), y = axis, x close to hint."""
    y = normalize(axis)
    x = hint - (hint @ y) * y
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(y, [1.0, 0.0, 0.0])
        if np.linalg.norm(x) < 1e-9:
            x = np.cross(y, [0.0, 0.0, 1.0])
    x = normalize(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _box(name, part, pts, x_dir, y_dir):
    """Box collider around pts, with axes along x_dir and y_dir (made perpendicular)."""
    hull = trimesh.convex.convex_hull(pts)
    center = pts.mean(axis=0)
    x = normalize(x_dir)
    y = normalize(y_dir - (y_dir @ x) * x)
    rot = np.stack([x, y, np.cross(x, y)], axis=1)
    half = np.abs((pts - center) @ rot).max(axis=0)
    return Collider(name, part, "box", center, rot, half, 0.0, 0.0, hull.vertices, hull.faces)


def _convex(name, part, pts):
    """Convex collider around pts, for shapes that no box or cylinder fits."""
    hull = trimesh.convex.convex_hull(pts)
    return Collider(name, part, "convex", hull.vertices.mean(axis=0), np.eye(3), np.zeros(3), 0.0, 0.0,
                    hull.vertices, hull.faces)


def _slab(name, part, kind, rings):
    """One collider around consecutive rings: a box (cuboid) or a cylinder."""
    pts = rings.reshape(-1, 3)
    centers = rings.mean(axis=1)
    axis_vec = centers[-1] - centers[0]
    if kind == "rect":
        a = rings[0]
        return _box(name, part, pts, a[1] - a[0], a[3] - a[0])
    hull = trimesh.convex.convex_hull(pts)
    center = pts.mean(axis=0)
    rot = _frame_from(axis_vec, rings[0][0] - centers[0])
    d = pts - center
    along = d @ rot[:, 1]
    radial = np.linalg.norm(d - along[:, None] * rot[:, 1], axis=1)
    height = max(float(np.linalg.norm(axis_vec)), float(np.ptp(along)))
    return Collider(name, part, "cylinder", center, rot, np.zeros(3), float(radial.max()), height,
                    hull.vertices, hull.faces)


def part_colliders(result, part_name, place=None, level=COLLIDER_LEVEL, hollow=None):
    """Convex pieces covering one part, one per straight-enough stretch of its axis.

    Hollow parts (hollow = (wall, open_end)) get a floor piece and, along
    the inside, one thin wall piece per side of the profile, so things can
    go inside them in a game.

    `place` is the same vertex function the part's mesh uses (3D edits),
    so moved or scaled parts keep matching colliders.
    """
    shape = lod_shape(result.profile, level.segments, level.tolerance)
    idx = simplify_slices(result, level.tolerance)
    layout = hollow_layout(result, idx, *hollow) if hollow else None
    if layout is not None:
        idx, floor = layout
    rings = result.rings(shape, idx)

    def placed(r):
        return r if place is None else place(r.reshape(-1, 3)).reshape(r.shape)

    rings = placed(rings)
    if result.kind == "free":
        inner = None
        if layout is not None:
            inner = placed(result.rings(inset_shape(shape, "free", hollow[0], result.profile.shape), idx[: floor + 1]))
        return _free_colliders(part_name, shape, rings, inner)
    if layout is None:
        return [
            _slab(f"{part_name}_col{s}", part_name, result.kind, rings[s : s + 2])
            for s in range(len(idx) - 1)
        ]

    inner = placed(result.rings(inset_shape(shape, result.kind, hollow[0]), idx[: floor + 1]))
    out = [_slab(f"{part_name}_col0", part_name, result.kind, rings[floor:])]  # the floor
    k = len(shape)
    for s in range(floor):
        axis_vec = rings[s + 1].mean(axis=0) - rings[s].mean(axis=0)
        for j in range(k):
            jn = (j + 1) % k
            pts = np.array([rings[s][j], rings[s][jn], rings[s + 1][j], rings[s + 1][jn],
                            inner[s][j], inner[s][jn], inner[s + 1][j], inner[s + 1][jn]])
            out.append(_box(f"{part_name}_col{len(out)}", part_name, pts, rings[s][jn] - rings[s][j], axis_vec))
    return out


def _free_colliders(part_name, shape, rings, inner=None):
    """Convex pieces of a free-form part. With `inner` (the rings of the
    inside, open end first) it gets thin wall pieces and a solid floor."""
    walls = 0 if inner is None else len(inner) - 1
    sets = [rings[s : s + 2][:, piece] for s in range(walls, len(rings) - 1) for piece in convex_pieces(shape)]
    k = len(shape)
    for s in range(walls):
        sets += [np.stack([r[s : s + 2][:, [j, (j + 1) % k]] for r in (rings, inner)]) for j in range(k)]
    return [_convex(f"{part_name}_col{i}", part_name, pts.reshape(-1, 3)) for i, pts in enumerate(sets)]
