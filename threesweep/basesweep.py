"""Part "mv_sweep": a base drawn on any of the photos, swept in any of them (no Qt in here).

The drag that sweeps it says which of the two cases it is:
  - in a photo from another side, sideways: the base faces its photo (a knob on
    the front), and the part grows toward or away from that photo. The drag
    gives both ends.
  - in the photo of the base, or downward in any: the base is a top or an end
    seen at a slant, as in the main window, and the part grows along the drag.
    How deep the base is comes from the common points on it; without them it is
    taken to be as deep as it is wide. Where it is comes from them too, or from
    the drag if that is in a photo from another side.
The result is in world space, so all other photos show it at once.
"""

import numpy as np

from .freeform import polygon_area
from .geometry import normalize, perp
from .primitives import Profile
from .refine import ACROSS, NEARER, VIEWS, FittedSweep, slants
from .shapes import base_outline

SPACING = 5.0
SQUARE = np.sin(np.radians(8))  # a drag this close to level or upright was meant to be so


def sweeps_away(base, sweep):
    """True if the part grows along the line of sight of the photo its base is in."""
    if ACROSS[sweep["view"]][0] == ACROSS[base["view"]][0]:
        return False
    (x0, y0), (x1, y1) = sweep["line"]
    return abs(x1 - x0) >= abs(y1 - y0)


def build_base_sweep(alignment, base, sweep):
    for what, part in (("base", base), ("sweep", sweep)):
        if part.get("view") not in ACROSS:
            raise ValueError(f"The {what} of this part is damaged.")
        if part["view"] not in alignment.cameras:
            why = alignment.missing.get(part["view"], "mark 2 points here that are also marked in another photo")
            raise ValueError(f"The {part['view']} photo is not aligned yet: {why}.")
    line = np.asarray(sweep["line"], dtype=float)
    if line.shape != (2, 2) or not np.isfinite(line).all():
        raise ValueError("The sweep of this part is damaged.")
    outline, sharp = base_outline(base)
    poly = alignment.to_world(base["view"], outline)
    ends = alignment.to_world(sweep["view"], line)
    if sweeps_away(base, sweep):
        return _away(base, poly, sharp, ends)
    return _along(alignment, base, sweep, poly, sharp, ends)


def _part(shape, centers, axis, u, sharp, round_, measured, drawn):
    if polygon_area(shape) < 0:
        shape = shape[::-1].copy()
    n = len(centers)
    return FittedSweep(Profile("circle" if round_ else "free", centers[0].copy(), axis, u, shape, corners=sharp), centers,
                       np.tile(axis, (n, 1)), np.tile(u, (n, 1)), np.ones(n), measured=measured,
                       stretch=np.ones((n, 3)), drawn=drawn)


def _is_round(base, shape):
    r = np.linalg.norm(shape, axis=1)
    return base["tool"] == "circle" and np.ptp(r) < 0.05 * r.max()


def _stations(a, b):
    length = float(np.linalg.norm(np.subtract(b, a)))
    if length < 3.0:
        raise ValueError("The sweep is too short. Drag from one end of the part to the other.")
    return np.linspace(0.0, 1.0, max(int(round(length / SPACING)), 4) + 1)


def _away(base, poly, sharp, ends):
    h = ACROSS[base["view"]][0]
    k = 2 - h
    start, end = ends[:, 0]
    t = _stations([start], [end])
    middle = 0.5 * (poly.min(axis=0) + poly.max(axis=0))
    axis, u = np.zeros(3), np.zeros(3)
    axis[k], u[h] = np.sign(end - start), 1.0
    v = np.cross(axis, u)
    shape = (poly - middle) * [1.0, v[1]]
    centers = np.zeros((len(t), 3))
    centers[:, h], centers[:, 1], centers[:, k] = middle[0], middle[1], start + t * (end - start)
    return _part(shape, centers, axis, u, sharp, _is_round(base, shape), True, {})


def _along(alignment, base, sweep, poly, sharp, ends):
    from .multiview import points_on

    view = base["view"]
    h = ACROSS[view][0]
    k = 2 - h
    drag = ends[1] - ends[0]
    if np.linalg.norm(drag) < 3.0:
        raise ValueError("The sweep is too short. Drag from the base to the other end of the part.")
    if ACROSS[sweep["view"]][0] != h:  # only the height is seen in both photos
        drag = np.array([0.0, drag[1]])
    d = normalize(drag)
    if np.abs(d).min() < SQUARE:
        d = np.round(d)
    n = perp(d)
    across, along = poly @ n, poly @ d
    middle = 0.5 * (across.min() + across.max()), 0.5 * (along.min() + along.max())
    far = ends[1] @ d if ACROSS[sweep["view"]][0] == h or abs(d[1]) == 1.0 else middle[1]
    if far - middle[1] < 3.0:
        raise ValueError("Drag away from the base, to the other end of the part.")
    width, open_ = np.ptp(across), max(float(np.ptp(along)), 1e-3)
    pids = points_on(alignment, h, poly)
    depths = np.array([alignment.points[i][k] for i in pids])
    if not len(depths) and ACROSS[sweep["view"]][0] == k:
        depths = np.array([ends[:, 0].mean()])  # the drag was made on the part, in a photo that shows this
    if not len(depths) and k == 0:
        raise ValueError("Mark a common point on this part first, so that its place from left to right is known.")
    deep = float(np.ptp(depths)) if len(depths) > 1 and np.ptp(depths) > 0.25 * width else width
    # What is nearer to the camera appears lower, or, on an end that is seen, further along.
    toward = NEARER[view] * (1.0 if d[1] <= 0.5 else -1.0)
    axis, u, depth = np.zeros(3), np.zeros(3), np.zeros(3)
    axis[[h, 1]], u[[h, 1]], depth[k] = d, n, 1.0
    v = np.cross(axis, u)
    z = toward * (along - middle[1]) / open_ * deep
    shape = np.stack([across - middle[0], z * (v @ depth)], axis=1)
    t = _stations([middle[1]], [far])
    centers = np.zeros((len(t), 3))
    centers[:, [h, 1]] = middle[0] * n + (middle[1] + t * (far - middle[1]))[:, None] * d
    centers[:, k] = 0.5 * (depths.min() + depths.max()) if len(depths) else 0.0
    lean = toward * NEARER[view] * open_ / deep * axis
    return _part(shape, centers, axis, u, sharp, _is_round(base, shape),
                 bool(len(depths)), slants(lean, VIEWS if abs(d[1]) == 1.0 else [view]))



def sweep_from_points(alignment, base):
    """Both ends of the sweep from the common points on the base, instead of a drag."""
    from .multiview import points_on

    if base["view"] not in alignment.cameras:
        return None
    h = ACROSS[base["view"]][0]
    poly = alignment.to_world(base["view"], base_outline(base)[0])
    points = [alignment.points[i] for i in points_on(alignment, h, poly)]
    view = next((v for v in alignment.cameras if ACROSS[v][0] == 2 - h), None)
    if view is None or len(points) < 2 or np.ptp([p[2 - h] for p in points]) < 3.0:
        return None
    ends = np.tile(0.5 * (poly.min(axis=0) + poly.max(axis=0))[1], (2, 3))
    ends[:, 2 - h] = min(p[2 - h] for p in points), max(p[2 - h] for p in points)
    return {"view": view, "line": alignment.project(view, ends).tolist()}
