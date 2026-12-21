"""Triangle meshes from swept parts."""

from dataclasses import dataclass

import numpy as np

from .freeform import inset_outline, triangulate, wall_thickness
from .geometry import euler_matrix, project


@dataclass
class PartMesh:
    name: str
    kind: str
    vertices: np.ndarray  # (V, 3) world space, units = pixels
    faces: np.ndarray  # (F, 3) counterclockwise seen from outside
    uv: np.ndarray  # (V, 2) texture coordinates into the photo
    weld: np.ndarray = None  # (V,) equal for copies of one vertex with different uv, see atlas.py


MAX_WALL = 0.9  # wall thickness as a fraction of the profile's half-size


def _side(rings, sharp, flip=False):
    """Surface through consecutive rings (N, K, 3).

    Cuboid sides get their own vertices so they shade flat; cylinder sides
    share vertices so they shade smooth."""
    n, k = rings.shape[:2]
    if sharp:
        verts, faces = [], []
        i = np.arange(n - 1)
        for j in range(k):
            a, b, c, d = i, n + i, n + i + 1, i + 1
            faces.append(np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]) + 2 * n * j)
            verts.append(np.concatenate([rings[:, j], rings[:, (j + 1) % k]]))
        v, f = np.concatenate(verts), np.concatenate(faces)
    else:
        i = np.arange(n - 1)[:, None]
        j = np.arange(k)[None, :]
        a, b = i * k + j, i * k + (j + 1) % k
        c, d = (i + 1) * k + (j + 1) % k, (i + 1) * k + j
        f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        v = rings.reshape(-1, 3)
    return v, (f[:, ::-1] if flip else f)


def _cap(ring, flip=False, outline=None):
    """Flat cap over one ring. Unflipped, it faces the way the rings advance.

    outline: the ring's 2D shape when it may be concave; a fan around the
    middle would then leave the shape, so it is triangulated instead."""
    k = len(ring)
    if outline is not None:
        f = triangulate(outline)
        return ring.copy(), (f[:, ::-1] if flip else f)
    j = np.arange(k)
    f = np.stack([j, (j + 1) % k, np.full(k, k)], 1)
    return np.concatenate([ring, ring.mean(axis=0, keepdims=True)]), (f[:, ::-1] if flip else f)


def _rim(outer, inner):
    """Flat ring between an outer and an inner outline, facing back
    against the way the rings advance (like a flipped cap)."""
    k = len(outer)
    j = np.arange(k)
    jn = (j + 1) % k
    f = np.concatenate([np.stack([jn, j, k + j], 1), np.stack([jn, k + j, k + jn], 1)])
    return np.concatenate([outer, inner]), f


def inset_shape(shape, kind, wall, full=None):
    """Profile outline moved inward by `wall` x its half-size (its radius for a circle,
    the radius of the largest circle that fits inside for a free-form curve).

    full: the free-form curve at full detail, when `shape` is a simpler
    version, so that the wall is as thick at every detail level."""
    wall = float(np.clip(wall, 0.01, MAX_WALL))
    if kind == "free":
        return inset_outline(shape, wall_thickness(shape if full is None else full, wall))[0]
    if kind == "rect":
        half = np.abs(shape).max(axis=0)
        t = wall * half.min()
        return shape - np.sign(shape) * t
    return shape * (1.0 - wall)


def hollow_layout(result, slices, wall, open_end):
    """Slice order and floor position for a hollow part.

    Returns (idx, floor) where idx runs from the open end to the closed end
    and idx[floor] is the slice where the inside stops. The floor is as
    thick as the wall. Returns None when the part is too short for that.
    """
    n = len(result.centers)
    idx = np.arange(n) if slices is None else np.asarray(slices)
    order = 1 if open_end == "start" else -1
    full = np.arange(n)[::order]  # open end -> closed end, all slices
    shape = result.profile.shape
    wall = float(np.clip(wall, 0.01, MAX_WALL))
    if result.kind == "free":
        thickness = wall_thickness(shape, wall)
    else:
        thickness = wall * (np.abs(shape).max(axis=0).min() if result.kind == "rect" else np.linalg.norm(shape, axis=1).max())
    closed = full[-1]
    thickness *= result.scales[closed]
    acc = 0.0
    floor_slice = None
    for a, b in zip(full[::-1][:-1], full[::-1][1:]):  # walk from the closed end
        acc += np.linalg.norm(result.centers[a] - result.centers[b])
        if acc >= thickness:
            floor_slice = b
            break
    if floor_slice is None or floor_slice == full[0]:
        return None
    keep = sorted(set(idx.tolist()) | {int(floor_slice)})
    ordered = np.array(keep[::order])
    return ordered, int(np.where(ordered == floor_slice)[0][0])


def primitive_mesh(result, shape=None, slices=None, hollow=None):
    """Closed mesh of one part.

    Solid: the side surface plus a cap at each end. Hollow (hollow =
    (wall, open_end)): outer side, a rim at the open end, an inner side
    going down to a floor, and the cap at the closed end, so the walls and
    the floor have thickness `wall` (a fraction of the profile's radius).
    `shape` and `slices` give lower-detail versions (see gameready.py).
    """
    shape = result.profile.shape if shape is None else shape
    sharp = result.kind == "rect" or result.profile.corners
    outline = shape if result.kind == "free" else None
    layout = hollow_layout(result, slices, *hollow) if hollow else None
    if layout is None:
        rings = result.rings(shape, slices)
        pieces = [_side(rings, sharp), _cap(rings[0], flip=True, outline=outline), _cap(rings[-1], outline=outline)]
    else:
        idx, floor = layout
        outer = result.rings(shape, idx)
        inner_shape = inset_shape(shape, result.kind, hollow[0], result.profile.shape)
        inner = result.rings(inner_shape, idx[: floor + 1])
        inner_outline = None if outline is None else inner_shape
        pieces = [
            _side(outer, sharp),
            _cap(outer[-1], outline=outline),  # bottom, at the closed end
            _rim(outer[0], inner[0]),  # top edge, at the open end
            _side(inner, sharp, flip=True),  # inside wall, facing the axis
            _cap(inner[-1], flip=True, outline=inner_outline),  # floor, facing the opening
        ]

    verts, faces, base = [], [], 0
    for v, f in pieces:
        verts.append(np.asarray(v, dtype=float))
        faces.append(np.asarray(f, dtype=np.int64) + base)
        base += len(v)
    vertices = np.concatenate(verts)
    faces = np.concatenate(faces)
    if signed_volume(vertices, faces) < 0:
        faces = faces[:, ::-1].copy()
    return vertices, faces


def signed_volume(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def photo_uv(vertices, image_size):
    """Texture coordinates by projecting each vertex onto the photo.

    With the orthographic camera, a back vertex lands on the same pixel as
    the front vertex in front of it, so the back simply mirrors the front
    texture, as in the paper (section 6).
    """
    w, h = image_size
    p = project(vertices)
    return np.stack([p[:, 0] / w, 1.0 - p[:, 1] / h], axis=1)


BACK_MODES = ("repeat", "mirror")


def vertex_normals(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    out = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(out, faces[:, i], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def back_to_front(vertices, result, mode="repeat", faces=None):
    """Where each vertex on the hidden back of a part takes its color from.

    The photo only shows the front. Each back vertex is moved onto the
    front of its own slice, so the texture stays at the same height along
    the axis even when the part leans toward or away from the camera:
      - "repeat": turned half a turn around the axis, so printed text
        reads the right way round on the back too
      - "mirror": reflected through the plane of the axis and the line of
        sight, as in the paper (continuous at the outline, text reversed)
    With `faces`, only vertices whose surface turns away from the camera
    move, so an end cap that faces the camera keeps its own texture.
    """
    from scipy.spatial import cKDTree

    v = np.asarray(vertices, dtype=float)
    centers, axes = result.centers, result.axes
    i = cKDTree(centers).query(v)[1]
    c, a = centers[i], axes[i]
    rel = v - c
    along = np.einsum("ij,ij->i", rel, a)[:, None] * a
    side = rel - along
    view = np.array([0.0, 0.0, 1.0]) - a[:, 2:3] * a
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
    depth = np.einsum("ij,ij->i", side, view)
    back = depth < 0
    if faces is not None:
        back &= vertex_normals(v, faces)[:, 2] < 0
    if mode == "mirror":
        moved = v - 2.0 * depth[:, None] * view
    else:
        moved = c + along - side
    out = v.copy()
    out[back] = moved[back]
    return out


def transform_vertices(vertices, translate=(0, 0, 0), rotate=(0, 0, 0), scale=(1, 1, 1), pivot=None):
    """Scale, rotate (degrees, about X then Y then Z) and move points around
    a pivot, by default their own center."""
    pivot = vertices.mean(axis=0) if pivot is None else pivot
    local = (vertices - pivot) * np.asarray(scale, dtype=float)
    return local @ euler_matrix(*rotate).T + pivot + np.asarray(translate, dtype=float)


def part_mesh(result, name, image_size, place=None, shape=None, slices=None, hollow=None, back="repeat"):
    """Mesh of one part. The texture comes from where the part sits in the
    photo, so it stays attached when `place` (a function on vertex arrays,
    e.g. the user's 3D edits) moves the part afterwards."""
    v, f = primitive_mesh(result, shape, slices, hollow)
    uv = photo_uv(back_to_front(v, result, back, f) if back else v, image_size)
    if place is not None:
        v = place(v)
    return PartMesh(name=name, kind=result.kind, vertices=v, faces=f, uv=uv)
