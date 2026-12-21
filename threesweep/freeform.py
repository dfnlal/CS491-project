"""Free-form cross-sections: closed B-splines through control points (FR17).

A section is a list of control points as drawn in the editor, x to the
right and y down, in any unit. Only its shape matters: the first profile
stroke on the photo sets its width and the second one its tilt, exactly
as for a cylinder, so the drawn end looks in the photo the way it was
drawn in the editor.

Circles and rectangles are convex and have obvious smaller or coarser
versions; a free curve does not, so caps, walls, detail levels and
colliders get their own rules here. All outlines are (K, 2) and
counterclockwise.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import make_interp_spline

from .geometry import normalize, perp, resample_polyline
from .primitives import Profile, _tilted_axis

OUTLINE_POINTS = 64
MIN_CONTROL_POINTS = 3
MIN_ASPECT = 0.02  # a section flatter than this has no usable inside


# --- plane geometry --------------------------------------------------------


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon_area(poly):
    return 0.5 * float(_cross(poly, np.roll(poly, -1, axis=0)).sum())


def is_simple(poly):
    """True if no two sides of the closed polygon cross or touch."""
    n = len(poly)
    a, b = poly, np.roll(poly, -1, axis=0)
    i, j = np.triu_indices(n, 2)
    keep = ~((i == 0) & (j == n - 1))  # first and last side are neighbors
    i, j = i[keep], j[keep]
    d1 = _cross(b[i] - a[i], a[j] - a[i])
    d2 = _cross(b[i] - a[i], b[j] - a[i])
    d3 = _cross(b[j] - a[j], a[i] - a[j])
    d4 = _cross(b[j] - a[j], b[i] - a[j])
    # Two sides on one line pass both tests; they only touch if their extents overlap.
    overlap = np.all((np.maximum(a[i], b[i]) >= np.minimum(a[j], b[j]))
                     & (np.maximum(a[j], b[j]) >= np.minimum(a[i], b[i])), axis=1)
    return not bool(np.any((d1 * d2 <= 0) & (d3 * d4 <= 0) & overlap))


def distance_to_outline(points, poly):
    """Distance of each point to the closed polygon's nearest side."""
    a = poly[None]
    ab = (np.roll(poly, -1, axis=0) - poly)[None]
    ap = np.asarray(points, dtype=float)[:, None] - a
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0.0, 1.0)
    return np.linalg.norm(ap - t[..., None] * ab, axis=-1).min(axis=1)


def _inside(points, poly):
    a, b = poly[None], np.roll(poly, -1, axis=0)[None]
    p = points[:, None]
    spans = (a[..., 1] > p[..., 1]) != (b[..., 1] > p[..., 1])
    dy = np.where(b[..., 1] == a[..., 1], 1.0, b[..., 1] - a[..., 1])
    x = a[..., 0] + (p[..., 1] - a[..., 1]) / dy * (b[..., 0] - a[..., 0])
    return (spans & (p[..., 0] < x)).sum(axis=1) % 2 == 1


def _cached(fn):
    """Cache a function of an outline; the same part is meshed many times."""
    inner = lru_cache(maxsize=256)(lambda data, *args: fn(np.frombuffer(data).reshape(-1, 2), *args))

    def wrapper(poly, *args):
        return inner(np.ascontiguousarray(poly, dtype=float).tobytes(), *args)

    wrapper.__doc__ = fn.__doc__
    return wrapper


# --- the curve -------------------------------------------------------------


def section_outline(section, samples=OUTLINE_POINTS):
    """Points on the closed B-spline through the control points, evenly spread.

    Raises ValueError when the points do not give a usable outline.
    """
    try:
        key = tuple((float(x), float(y)) for x, y in section)
    except (TypeError, ValueError):
        raise ValueError("The cross-section is damaged.") from None
    return _section_outline(key, samples).copy()


@lru_cache(maxsize=64)
def _section_outline(section, samples):
    pts = np.array(section, dtype=float).reshape(-1, 2)
    if not np.isfinite(pts).all():
        raise ValueError("The cross-section is damaged.")
    size = float(np.ptp(pts, axis=0).max()) if len(pts) else 0.0
    if len(pts) < MIN_CONTROL_POINTS or size <= 0:
        raise ValueError(f"A cross-section needs at least {MIN_CONTROL_POINTS} points.")
    closed = np.vstack([pts, pts[:1]])
    gaps = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if gaps.min() < 1e-4 * size:
        raise ValueError("Two points of the cross-section are in the same place.")
    # Centripetal spacing keeps the curve from looping at uneven points.
    t = np.concatenate([[0.0], np.cumsum(np.sqrt(gaps))])
    spline = make_interp_spline(t, closed, k=3, bc_type="periodic")
    dense = spline(np.linspace(0.0, t[-1], 40 * len(pts) + 1))
    out = resample_polyline(dense, np.linalg.norm(np.diff(dense, axis=0), axis=1).sum() / samples)[:-1]
    extent = np.ptp(out, axis=0)
    if extent.min() < MIN_ASPECT * extent.max():
        raise ValueError("The cross-section is too flat.")
    if not is_simple(out):
        raise ValueError("The cross-section crosses itself.")
    return out if polygon_area(out) > 0 else out[::-1].copy()


def _placement(s1, s2, s3, outline, up):
    """(center, unit width direction, outline scale, openness) of the strokes.

    `up` is the sign of "up" in the strokes' y direction. The width runs
    left to right (or top to bottom) whichever way it was drawn, so the
    section is never placed upside down.
    """
    c = 0.5 * (s1 + s2)
    width = float(np.linalg.norm(s2 - s1))
    um = (s2 - s1) / max(width, 1e-9)
    if um[0] < -1e-6 or (abs(um[0]) <= 1e-6 and um[1] * up > 0):
        um = -um
    extent = np.ptp(outline, axis=0)
    scale = width / extent[0]
    b = abs(float(np.dot(s3 - c, perp(um))))
    return c, um, scale, min(b / (0.5 * scale * extent[1]), 1.0)


def _centered(outline):
    return outline - 0.5 * (outline.min(axis=0) + outline.max(axis=0))


def free_profile(s1, s2, s3, sweep_dir, section, flip=False, flat=False):
    """Profile in 3D: S1-S2 spans the section's width and S3 shows how open
    the end looks, i.e. its tilt, like the ellipse of a cylinder."""
    s1, s2, s3, d = (np.asarray(p, dtype=float) for p in (s1, s2, s3, sweep_dir))
    if np.linalg.norm(s2 - s1) < 2.0:
        raise ValueError("Profile is too small.")
    outline = section_outline(section)
    c, um, scale, ratio = _placement(s1, s2, s3, outline, up=1.0)
    ratio = 0.0 if flat else ratio
    vm = perp(um)
    side = 1.0 if np.dot(d, vm) >= 0 else -1.0
    axis = _tilted_axis(side * vm, np.sqrt(1.0 - ratio * ratio), flip)
    return Profile("free", np.array([c[0], c[1], 0.0]), normalize(axis),
                   np.array([um[0], um[1], 0.0]), scale * _centered(outline))


def placed_outline(s1, s2, s3, section):
    """2D outline of the section as the strokes place it (image pixels, for drawing)."""
    s1, s2, s3 = (np.asarray(p, dtype=float) for p in (s1, s2, s3))
    outline = section_outline(section)
    c, um, scale, ratio = _placement(s1, s2, s3, outline, up=-1.0)
    shape = scale * _centered(outline)
    pts = c + shape[:, :1] * um + ratio * shape[:, 1:] * perp(um)
    return np.vstack([pts, pts[:1]])


# --- caps ------------------------------------------------------------------


@_cached
def triangulate(poly):
    """Triangles (indices) filling a simple polygon, by ear clipping."""
    left = list(range(len(poly)))
    tris = []
    while len(left) > 3:
        best = None
        for k in range(len(left)):
            i, j, l = left[k - 1], left[k], left[(k + 1) % len(left)]
            a, b, c = poly[i], poly[j], poly[l]
            area = _cross(b - a, c - a)
            if area <= 0:
                continue
            rest = poly[[m for m in left if m not in (i, j, l)]]
            hit = (_cross(b - a, rest - a) >= 0) & (_cross(c - b, rest - b) >= 0) & (_cross(a - c, rest - c) >= 0)
            if hit.any():
                continue
            # Prefer well-shaped ears over long slivers.
            quality = area / max(((b - a) ** 2).sum(), ((c - b) ** 2).sum(), ((a - c) ** 2).sum())
            if best is None or quality > best[0]:
                best = (quality, k, (i, j, l))
        if best is None:  # only leftovers without area: any corner will do
            best = (0.0, 0, (left[-1], left[0], left[1]))
        tris.append(best[2])
        left.pop(best[1])
    tris.append(tuple(left))
    return np.array(tris, dtype=np.int64)


# --- hollow parts ----------------------------------------------------------


@_cached
def inner_radius(poly):
    """Radius of (about) the largest circle that fits inside the outline."""
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 41), np.linspace(lo[1], hi[1], 41))
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    pts = pts[_inside(pts, poly)]
    return float(distance_to_outline(pts, poly).max()) if len(pts) else 0.5 * float((hi - lo).min())


def _offset(poly, t):
    """Outline moved inward by t, one point per point, or None if it does not fit."""
    edge = normalize(np.roll(poly, -1, axis=0) - poly)
    n_out = np.stack([-edge[:, 1], edge[:, 0]], axis=1)  # points inward
    n_in = np.roll(n_out, 1, axis=0)
    bisector = normalize(n_in + n_out)
    miter = t / np.maximum((bisector * n_out).sum(axis=1), 1e-3)
    out = poly + miter[:, None] * bisector
    good = _inside(out, poly) & (distance_to_outline(out, poly) >= 0.98 * t)
    if good.sum() < 3:
        return None
    # In a tight bend the moved points overshoot each other. They belong to
    # the corner between the good points on either side.
    if not good.all():
        k = len(poly)
        spacing = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1).mean()
        idx = np.nonzero(good)[0]
        for a, b in zip(idx, np.roll(idx, -1)):
            run = (b - a) % k
            if run <= 1:
                continue
            if np.linalg.norm(out[b] - out[a]) > 0.35 * t + 2.0 * spacing:
                return None  # not a corner but a neck narrower than two walls
            for s in range(1, run):
                out[(a + s) % k] = out[a] + (s / run) * (out[b] - out[a])
    return out if is_simple(out) and polygon_area(out) > 0 else None


@_cached
def inset_outline(poly, t):
    """(inner outline, wall thickness) for a wall of thickness t.

    Where the section has a neck too narrow for two such walls, the whole
    wall gets thinner, so that the inside stays in one piece.
    """
    for _ in range(160):
        inner = _offset(poly, t)
        if inner is not None:
            return inner, t
        t *= 0.95
    raise ValueError("This cross-section cannot be made hollow.")


def wall_thickness(poly, wall):
    """Thickness of a wall given as a fraction of the inner radius."""
    return inset_outline(poly, wall * inner_radius(poly))[1]


# --- detail levels ---------------------------------------------------------


@_cached
def simplify_outline(poly, tolerance):
    """Fewer outline points, at most tolerance x section size away from the curve."""
    if tolerance <= 0:
        return poly
    size = float(np.ptp(poly, axis=0).max())
    for _ in range(8):
        out = poly[_simplified_indices(poly, tolerance * size)]
        if len(out) >= 4 and is_simple(out) and polygon_area(out) > 0:
            return out
        tolerance *= 0.5
    return poly


def _simplified_indices(poly, tol):
    """Douglas-Peucker on a closed curve, keeping its extreme points, so the
    part's width does not change between detail levels."""
    n = len(poly)
    keep = {int(np.argmin(poly[:, 0])), int(np.argmax(poly[:, 0])), int(np.argmin(poly[:, 1])), int(np.argmax(poly[:, 1]))}
    order = sorted(keep)
    stack = [(a, b if b > a else b + n) for a, b in zip(order, order[1:] + order[:1])]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        mid = np.arange(i + 1, j)
        a, b = poly[i % n], poly[j % n]
        t = np.clip((poly[mid % n] - a) @ (b - a) / max((b - a) @ (b - a), 1e-18), 0.0, 1.0)
        err = np.linalg.norm(poly[mid % n] - (a + t[:, None] * (b - a)), axis=1)
        k = int(np.argmax(err))
        if err[k] > tol:
            keep.add(int(mid[k] % n))
            stack += [(i, int(mid[k])), (int(mid[k]), j)]
    return np.array(sorted(keep))


# --- colliders -------------------------------------------------------------


@_cached
def convex_pieces(poly):
    """Lists of outline indices, each a convex piece, together covering the section."""
    eps = 1e-9 * float(np.ptp(poly, axis=0).max()) ** 2
    pieces = [list(t) for t in triangulate(poly).tolist()]

    def convex(piece):
        p = poly[piece]
        return bool(np.all(_cross(np.roll(p, -1, axis=0) - p, np.roll(p, -2, axis=0) - np.roll(p, -1, axis=0)) >= -eps))

    def joined(p, q):
        for a in range(len(p)):
            i, j = p[a], p[(a + 1) % len(p)]
            if i in q and q[q.index(i) - 1] == j:  # q runs along the shared side the other way
                b = q.index(i)
                return p[a + 1:] + p[: a + 1] + [q[(b + s) % len(q)] for s in range(1, len(q) - 1)]
        return None

    merged = True
    while merged:
        merged = False
        for x in range(len(pieces)):
            for y in range(x + 1, len(pieces)):
                new = joined(pieces[x], pieces[y])
                if new is not None and convex(new):
                    pieces[x] = new
                    del pieces[y]
                    merged = True
                    break
            if merged:
                break
    return pieces
