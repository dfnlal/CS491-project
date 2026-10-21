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

from .geometry import normalize
from .mesh import transform_vertices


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

COLLIDER_LEVEL = LodLevel("collider", "Collider", 12, 0.04)


def lod_shape(profile, segments):
    """Profile outline with `segments` points (rectangles keep their 4 corners)."""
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
    return {"shape": lod_shape(result.profile, level.segments), "slices": simplify_slices(result, level.tolerance)}


@dataclass
class Collider:
    name: str
    part: str
    kind: str  # "box" or "cylinder"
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


def part_colliders(result, part_name, translate=(0, 0, 0), rotate=(0, 0, 0), scale=(1, 1, 1), level=COLLIDER_LEVEL):
    """Convex pieces covering one part, one per straight-enough stretch of its axis.

    Built from the part as edited in 3D, so moved/scaled parts keep matching colliders.
    """
    shape = lod_shape(result.profile, level.segments)
    idx = simplify_slices(result, level.tolerance)
    rings = result.rings(shape, idx)
    pivot = result.pivot()
    rings = transform_vertices(rings.reshape(-1, 3), translate, rotate, scale, pivot=pivot).reshape(rings.shape)
    centers = rings.mean(axis=1)

    out = []
    for s in range(len(idx) - 1):
        a, b = rings[s], rings[s + 1]
        pts = np.concatenate([a, b])
        hull = trimesh.convex.convex_hull(pts)
        axis_vec = centers[s + 1] - centers[s]
        length = float(np.linalg.norm(axis_vec))
        center = pts.mean(axis=0)
        name = f"{part_name}_col{s}"
        if result.kind == "rect":
            # box axes: the two base edges (made exactly perpendicular) and the axis
            e_a, e_b = a[1] - a[0], a[3] - a[0]
            x = normalize(e_a)
            yv = normalize(e_b - (e_b @ x) * x)
            z = np.cross(x, yv)
            rot = np.stack([x, yv, z], axis=1)
            local = (pts - center) @ rot
            half = np.abs(local).max(axis=0)
            out.append(Collider(name, part_name, "box", center, rot, half, 0.0, 0.0, hull.vertices, hull.faces))
        else:
            rot = _frame_from(axis_vec, a[0] - centers[s])
            d = pts - center
            along = d @ rot[:, 1]
            radial = np.linalg.norm(d - along[:, None] * rot[:, 1], axis=1)
            out.append(Collider(
                name, part_name, "cylinder", center, rot, np.zeros(3),
                float(radial.max()), max(length, float(np.ptp(along))), hull.vertices, hull.faces,
            ))
    return out
