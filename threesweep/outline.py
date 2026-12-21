"""Parts made from their outline in the photo, clicked point by point.

The three strokes need a visible end and clean edges along the sides. Two
common cases have neither, and there the outline itself is enough:
  - "plate": a flat part facing the camera, such as a rocket's fin. The
    outline becomes a slab; its thickness is not in the photo, so it starts
    thin and is set with Scale Z in the 3D view.
  - "lathe": a round part seen from the side, such as a rocket's body. The
    outline is turned around its line of symmetry, so drawings on the
    surface (a window, shading) cannot disturb its width.

Outlines are image pixels. Both kinds become an ordinary SweepResult, so
meshes, detail levels, colliders and export work as for other parts.
"""

import numpy as np

from .freeform import distance_to_outline, is_simple, polygon_area
from .geometry import normalize, perp, resample_polyline, smooth_polyline, to_world2
from .primitives import Profile

OUTLINE_KINDS = ("plate", "lathe")
PLATE_THICKNESS = 0.12  # of the outline's larger side
SEGMENTS = 48


def clean_outline(points):
    """Counterclockwise world outline. Raises ValueError if it is not usable."""
    try:
        pts = np.array(points, dtype=float).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("The outline is damaged.") from None
    if not np.isfinite(pts).all():
        raise ValueError("The outline is damaged.")
    if len(pts):
        pts = pts[np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1) > 0.5]
    if len(pts) < 3:
        raise ValueError("An outline needs at least 3 points.")
    pts = to_world2(pts)
    if abs(polygon_area(pts)) < 20.0:
        raise ValueError("The outline is too small.")
    if not is_simple(pts):
        raise ValueError("The outline crosses itself.")
    return pts if polygon_area(pts) > 0 else pts[::-1].copy()


def _centroid(poly):
    nxt = np.roll(poly, -1, axis=0)
    cross = poly[:, 0] * nxt[:, 1] - nxt[:, 0] * poly[:, 1]
    return ((poly + nxt) * cross[:, None]).sum(axis=0) / (3.0 * cross.sum())


def symmetry_axis(poly):
    """(point, direction) of the line the outline is most symmetric about.
    Between equally good lines, the longer one wins."""
    c = _centroid(poly)
    dense = resample_polyline(np.vstack([poly, poly[:1]]), np.sqrt(polygon_area(poly)) / 20) - c
    size = np.ptp(dense, axis=0).max()

    def cost(angle):
        d = np.array([np.cos(angle), np.sin(angle)])
        mirrored = 2.0 * np.outer(dense @ d, d) - dense
        return distance_to_outline(mirrored, poly - c).mean() / size - 0.01 * np.ptp(dense @ d) / size

    coarse = np.radians(np.arange(0, 180, 3))
    best = coarse[np.argmin([cost(a) for a in coarse])]
    fine = best + np.radians(np.arange(-3, 3.01, 0.25))
    best = fine[np.argmin([cost(a) for a in fine])]
    # Hand-clicked points are a little off; upright and level lines are what was meant.
    quarter = np.round(best / (np.pi / 2)) * np.pi / 2
    if abs(best - quarter) < np.radians(3):
        best = quarter
    return c, np.array([np.cos(best), np.sin(best)])


def _plate(poly):
    from .sweep import SweepResult

    lo, hi = poly.min(axis=0), poly.max(axis=0)
    c = 0.5 * (lo + hi)
    half = 0.5 * PLATE_THICKNESS * float((hi - lo).max())
    # Seen along +Z the sweep direction, the outline is counterclockwise.
    axis, u = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    centers = np.array([[c[0], c[1], -half], [c[0], c[1], half]])
    profile = Profile("free", centers[0].copy(), axis, u, poly - c, corners=True)
    return SweepResult(profile, centers, np.array([axis, axis]), np.array([u, u]), np.ones(2))


def _widths(poly, origin, d, stations):
    """Lowest and highest crossing of the outline at each station along d."""
    n = perp(d)
    rel = poly - origin
    s, w = rel @ d, rel @ n
    s2, w2 = np.roll(s, -1), np.roll(w, -1)
    out = []
    for t in stations:
        hit = (np.minimum(s, s2) <= t) & (np.maximum(s, s2) >= t)
        ds = np.where(np.abs(s2 - s) < 1e-9, 1.0, s2 - s)
        x = np.where(np.abs(s2 - s) < 1e-9, w, w + (t - s) / ds * (w2 - w))
        ends = np.concatenate([x[hit], w2[hit & (np.abs(s2 - s) < 1e-9)]])
        out.append((ends.min(), ends.max()))
    return np.array(out)


def _lathe(poly, spacing):
    from .sweep import SweepResult

    origin, d = symmetry_axis(poly)
    if d[1] > 1e-9 or (abs(d[1]) <= 1e-9 and d[0] < 0):
        d = -d  # from the top of the photo down, or left to right
    s = (poly - origin) @ d
    n = max(int(round(np.ptp(s) / spacing)), 4)
    edge = 1e-6 * np.ptp(s)
    stations = np.linspace(s.min() + edge, s.max() - edge, n + 1)
    sides = _widths(poly, origin, d, stations)
    half = 0.5 * (sides[:, 1] - sides[:, 0])
    if len(half) >= 7:  # round off the corners between the clicked points
        half = smooth_polyline(np.stack([stations, half], axis=1), 1.5)[:, 1]
    r = float(half.max())
    half = np.maximum(half, 0.01 * r)  # a pointed tip, but still a closed ring
    origin = origin + np.median(sides.mean(axis=1)) * perp(d)

    centers = np.zeros((n + 1, 3))
    centers[:, :2] = origin + stations[:, None] * d
    axis = normalize(np.array([d[0], d[1], 0.0]))
    u = np.array([*perp(d), 0.0])
    phi = np.linspace(0.0, 2.0 * np.pi, SEGMENTS, endpoint=False)
    shape = r * np.stack([np.cos(phi), np.sin(phi)], axis=1)
    return SweepResult(Profile("circle", centers[0].copy(), axis, u, shape), centers,
                       np.tile(axis, (n + 1, 1)), np.tile(u, (n + 1, 1)), half / r)


def build_from_outline(kind, points, spacing=5.0):
    poly = clean_outline(points)
    return _plate(poly) if kind == "plate" else _lathe(poly, spacing)
