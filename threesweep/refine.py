"""Bring swept parts into agreement with photos from other sides (no Qt in here).

A part swept in one photo has a guessed depth. Once a second photo is placed
(two common points are enough), that photo shows the part's outline from the
side, and the outline gives every slice its depth:
  - `find_outline` looks for it in the edges of the photo
  - the user can draw or correct it; it is kept with the part (PartSpec.outlines)
  - `fit_outlines` moves and stretches each slice until it fills the outlines

No two photos agree exactly, so one photo decides the shape in each direction,
and every other one only says where the part's surface lies in that photo, for
the texture (`Placed.as_drawn`).
"""

import copy
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .freeform import polygon_area
from .geometry import normalize, rotation_between
from .outline import _widths, clean_outline
from .sweep import SweepOptions, SweepResult, fit_slice

VIEWS = ("front", "right", "back", "left")
# Which world axis runs left-right in a photo, and in which direction.
# "right" is taken from the right-hand side of the front photo.
ACROSS = {"front": (0, 1.0), "right": (2, -1.0), "back": (0, -1.0), "left": (2, 1.0)}
NEARER = {"front": 1.0, "right": 1.0, "back": -1.0, "left": -1.0}  # direction to the camera along the axis it looks along
LEAN = np.cos(np.radians(15))  # slices up to this far from square to a world axis count as square
UPRIGHT = np.sin(np.radians(30))  # parts leaning less than this in the photo are stood upright


# --- where a photo shows a part --------------------------------------------


@dataclass
class Remap:
    """Moves points of a part from its shape to the outline it has in one photo:
    `lo`-`hi` is its extent along `across` at the stations `at` along `along`."""

    along: int
    across: int
    at: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    to_at: np.ndarray
    to_lo: np.ndarray
    to_hi: np.ndarray

    def __call__(self, points, _result):
        out = np.array(points, dtype=float)
        t = out[..., self.along]
        lo, hi, to_lo, to_hi = (np.interp(t, self.at, v) for v in (self.lo, self.hi, self.to_lo, self.to_hi))
        share = (out[..., self.across] - lo) / np.maximum(hi - lo, 1e-9)
        out[..., self.across] = to_lo + share * (to_hi - to_lo)
        out[..., self.along] = t + np.interp(t, self.at, self.to_at - self.at)
        return out


@dataclass
class Slant:
    """A photo taken from slightly above shows the round top of a cup as an ellipse,
    although the part is modeled upright: what is nearer appears further along."""

    axis: int  # the one the photo looks along
    shift: np.ndarray  # (3,) per unit of depth

    def __call__(self, points, result):
        out = np.array(points, dtype=float)
        return out + (out[..., self.axis] - result.centers[:, self.axis].mean())[..., None] * self.shift


class Placed:
    """For parts with their own place in each photo: view -> steps to get there."""

    drawn: dict

    def as_drawn(self, view, points):
        for step in self.drawn.get(view, []):
            points = step(points, self)
        return points


def part_pixels(alignment, view, points, result, bent):
    """Pixels of a photo that show these points of a part.

    bent: whether the part was made in the bent photos of multiview.py. One from
    the main window lies in the front photo just as it was drawn there."""
    if hasattr(result, "as_drawn"):
        points = result.as_drawn(view, points)
    if view == "front" and not bent:
        return np.stack([points[..., 0], -points[..., 1]], axis=-1)
    return alignment.project(view, points)


def outline_world(alignment, view, pixels, bent):
    """Outline in (left-right, height), counterclockwise."""
    clean_outline(pixels)  # raises ValueError if it is not usable
    pixels = np.asarray(pixels, dtype=float)
    poly = pixels * [1.0, -1.0] if view == "front" and not bent else alignment.to_world(view, pixels)
    return poly if polygon_area(poly) > 0 else poly[::-1].copy()


def level_ends(poly, column=1):
    """A flat end clicked slightly askew is made level along one coordinate. Otherwise
    the last slice would touch only its lower corner and end beside the axis."""
    poly = poly.copy()
    for extreme in (np.argmax, np.argmin):
        i = int(extreme(poly[:, column]))
        for j in (i - 1, (i + 1) % len(poly)):
            along, across = np.abs(poly[j] - poly[i])[[column, 1 - column]]
            if along < 0.2 * across:
                poly[[i, j], column] = poly[[i, j], column].mean()
                break
    return poly


# --- fitting slices into outlines ------------------------------------------


@dataclass
class FittedSweep(Placed, SweepResult):
    """A swept part whose slices are stretched along the world axes."""

    stretch: np.ndarray = None  # (N, 3)
    drawn: dict = field(default_factory=dict)
    sized: bool = False  # the common points show how deep it is

    @classmethod
    def of(cls, result):
        if isinstance(result, cls):
            return copy.deepcopy(result)
        n = len(result.centers)
        return cls(copy.deepcopy(result.profile), result.centers.copy(), result.axes.copy(), result.us.copy(),
                   result.scales.copy(), result.hits, result.measured, np.ones((n, 3)))

    def rings(self, shape=None, idx=None):
        at = slice(None) if idx is None else np.asarray(idx)
        rings, centers = super().rings(shape, idx), self.centers[at][:, None]
        return centers + self.stretch[at][:, None] * (rings - centers)

    def radii(self):
        return super().radii() * self.stretch.max(axis=1)

    def sizes(self):
        return super().radii()[:, None] * self.stretch


def slice_axis(result):
    """World axis (0, 1, 2) that the slices are square to, or None."""
    for k in range(3):
        if (np.abs(result.axes[:, k]) > LEAN).all():
            return k
    return None


def _extent(result, across):
    values = result.rings()[..., across]
    return values.min(axis=1), values.max(axis=1)


def _read(poly, column, result, axis):
    """What an outline says about each slice: (position along the axis, lowest, highest).
    column: which of the outline's two columns runs along the axis."""
    s = poly[:, column]
    at = result.centers[:, axis]
    size, span = np.ptp(at), np.ptp(s)
    to_at = s.min() + (at - at.min()) / max(size, 1e-9) * span
    edge = 1e-6 * span
    turned = np.stack([poly[:, 1 - column], s], axis=1)
    sides = _widths(turned, np.zeros(2), np.array([0.0, -1.0]), -to_at.clip(s.min() + edge, s.max() - edge))
    return to_at, sides[:, 0], sides[:, 1]


def _remap(result, axis, view, poly):
    """Step from the finished part to its outline in one photo."""
    h = ACROSS[view][0]
    if axis in (h, 1):
        across = 1 if axis == h else h
        lo, hi = _extent(result, across)
        to_at, to_lo, to_hi = _read(poly, 0 if axis == h else 1, result, axis)
        order = np.argsort(result.centers[:, axis])
        return Remap(axis, across, *(v[order] for v in (result.centers[:, axis], lo, hi, to_at, to_lo, to_hi)))
    points = result.rings().reshape(-1, 3)
    (x0, y0), (x1, y1) = points[:, [h, 1]].min(axis=0), points[:, [h, 1]].max(axis=0)
    (a0, b0), (a1, b1) = poly.min(axis=0), poly.max(axis=0)
    two = np.ones(2)
    return Remap(1, h, np.array([y0, y1]), x0 * two, x1 * two, np.array([b0, b1]), a0 * two, a1 * two)


def _stretch_all(result, k, lo, hi):
    """Stretch the whole part along one world axis to the extent lo..hi."""
    values = result.rings()[..., k]
    a, b = values.min(), values.max()
    f = (hi - lo) / max(b - a, 1e-9)
    result.centers[:, k] = lo + (result.centers[:, k] - a) * f
    result.stretch[:, k] *= f


def fit_outlines(alignment, result, outlines, own="front", bent=False, swept_in=None):
    """The part with each slice filling the outlines drawn around it.

    own: the photo the part was swept in. Of two opposite photos that one, or
    else the first, decides the shape; the other only places the texture. If the
    own photo shows a part from its end, its height there counts too, and the
    others only say how it changes along the part.

    swept_in: the photo a base was swept in. Its outline says how the size changes
    along the part, also in the directions that no outline shows."""
    polys = {v: outline_world(alignment, v, outlines[v], bent) for v in VIEWS if outlines.get(v) and v in alignment.cameras}
    out = FittedSweep.of(result)
    polys = {v: p for v, p in polys.items() if _near(out, v, p)}
    if not polys:
        return result
    axis = slice_axis(out)
    if axis is not None:
        polys = {v: level_ends(p, 0 if axis == ACROSS[v][0] else 1) for v, p in polys.items()}
    deciding = {ACROSS[own][0]: own}  # left-right axis of a photo -> the photo that decides it
    for view in polys:
        deciding.setdefault(ACROSS[view][0], view)
    deciding = {h: v for h, v in deciding.items() if v in polys}
    if axis is None:
        for h, view in deciding.items():
            poly = polys[view]
            _stretch_all(out, h, poly[:, 0].min(), poly[:, 0].max())
            if view == own:
                _stretch_all(out, 1, poly[:, 1].min(), poly[:, 1].max())
    else:
        _fit_slices(out, axis, polys, deciding, own, swept_in)
    for view, poly in polys.items():
        out.drawn[view] = [_remap(out, axis, view, poly), *(s for s in out.drawn.get(view, []) if isinstance(s, Slant))]
    out.profile.center = out.centers[0].copy()
    out.measured = result.measured or any(ACROSS[v][0] != ACROSS[own][0] for v in polys)
    if out.kind == "circle" and np.ptp(out.stretch[:, [k for k in range(3) if k != axis]], axis=1).max() > 0.05:
        out.profile.kind = "free"  # oval by now
    return out


def _fit_slices(out, axis, polys, deciding, own, swept_in):
    ratio, done = None, set()
    for h, view in deciding.items():
        poly = polys[view]
        if axis not in (h, 1):  # this photo looks along the axis: it shows one outline for all slices
            _stretch_all(out, h, poly[:, 0].min(), poly[:, 0].max())
            done.add(h)
            if 2 - h not in deciding:
                _stretch_all(out, 1, poly[:, 1].min(), poly[:, 1].max())
            continue
        across = 1 if axis == h else h
        to_at, lo, hi = _read(poly, 0 if axis == h else 1, out, axis)
        now_lo, now_hi = _extent(out, across)
        least = 0.01 * max(float((hi - lo).max()), 1e-6)  # a pointed tip, but still a closed ring
        if axis == h and ACROSS[own][0] == 2 - h:
            a, b = now_lo.min(), now_hi.max()  # what is seen from the end is the silhouette of all slices
            f = (b - a) / max(hi.max() - lo.min(), least)
            lo, hi = a + (lo - lo.min()) * f, a + (hi - lo.min()) * f
        factor = np.maximum(hi - lo, least) / np.maximum(now_hi - now_lo, 1e-9)
        # The ring's middle need not be its center (a free-form section).
        out.centers[:, across] = 0.5 * (lo + hi) + factor * (out.centers[:, across] - 0.5 * (now_lo + now_hi))
        out.stretch[:, across] *= factor
        done.add(across)
        if axis != 1 or view == own or ACROSS[own][0] == h:
            out.centers[:, axis] = to_at
            ratio = factor
        elif view == swept_in:
            ratio = factor
    # A round part that gets thinner does so in all directions.
    other = next(k for k in range(3) if k != axis and k not in done) if len(done) < 2 else None
    if other is not None and ratio is not None and out.kind != "rect" and not out.profile.corners:
        out.stretch[:, other] *= ratio


def _near(result, view, poly):
    """False for an outline that is not around this part (stray clicks in an old project)."""
    p = result.rings().reshape(-1, 3)[:, [ACROSS[view][0], 1]]
    lo, hi = np.maximum(p.min(axis=0), poly.min(axis=0)), np.minimum(p.max(axis=0), poly.max(axis=0))
    common = np.prod(np.maximum(hi - lo, 0.0))
    return common > 0.15 * min(np.prod(np.ptp(p, axis=0)), np.prod(np.ptp(poly, axis=0))) and np.prod(
        np.ptp(poly, axis=0)) > 0.02 * np.prod(np.ptp(p, axis=0))


def stand_upright(result):
    """A part that runs up and down in the photo, without its lean in depth.

    Seen from slightly above, an upright cup appears to lean back. The photos
    are taken to be level, so here it stands straight; where the front photo
    shows its round top is kept for the texture."""
    axis = result.centers[-1] - result.centers[0]
    flat = np.linalg.norm(axis[:2])
    if result.profile.corners or flat < 1e-6 or abs(axis[0]) > UPRIGHT * flat or np.abs(result.axes[:, 2]).max() < 1e-6:
        return result
    out = FittedSweep.of(result)
    level = normalize(out.axes * [1.0, 1.0, 0.0])
    turns = [rotation_between(a, b) for a, b in zip(out.axes, level)]
    out.us = np.array([r @ u for r, u in zip(turns, out.us)])
    out.axes = level
    out.centers[:, 2] = result.centers[:, 2].mean()
    out.profile.center, out.profile.axis, out.profile.u = out.centers[0].copy(), out.axes[0], out.us[0]
    slope = float((turns[0].T @ [0.0, 0.0, 1.0]) @ level[0])
    out.drawn = slants(slope * level[0])
    return out


def slants(shift, views=VIEWS):
    """The same lean in several photos; they are taken to be from the same height."""
    return {v: [Slant(2 - ACROSS[v][0], NEARER[v] * np.asarray(shift, dtype=float))] for v in views}


def placed(results):
    """Which parts have a known depth: measured ones, and those that begin or end on
    one of them, like the handle of a mug (model.attach_depth moved them there)."""
    known = [r.measured for r in results]
    for i, r in enumerate(results):
        for k, other in enumerate(results):
            if not known[i] and results[k].measured:
                gap = np.linalg.norm(r.centers[[0, -1], None] - other.centers[None], axis=-1)
                near = gap.argmin(axis=1)
                known[i] = bool((gap.min(axis=1) < 1.2 * other.radii()[near] + r.radii()[[0, -1]]).any())
    return known


# --- outlines to start from ------------------------------------------------


def shown_outline(alignment, result, view, bent, detail=0.008):
    """The part's present outline in a photo, with few corners, for correcting by hand."""
    axis, h = slice_axis(result), ACROSS[view][0]
    if axis in (h, 1):
        across = 1 if axis == h else h
        lo, hi = _extent(result, across)
        depth = result.centers[:, 2 - h]
        ends = []
        for side in (lo, hi):
            p = np.zeros((len(side), 3))
            p[:, axis], p[:, across], p[:, 2 - h] = result.centers[:, axis], side, depth
            ends.append(p)
        points = np.concatenate([ends[0], ends[1][::-1]])
    else:
        p = result.rings().reshape(-1, 3)
        a, b = p.min(axis=0), p.max(axis=0)
        points = np.tile(0.5 * (a + b), (4, 1))
        points[:, h], points[:, 1] = [a[h], b[h], b[h], a[h]], [a[1], a[1], b[1], b[1]]
    pixels = part_pixels(alignment, view, points, _without_slant(result, view), bent)
    return simplify(pixels, detail)


def _without_slant(result, view):
    if not hasattr(result, "as_drawn"):
        return result
    plain = copy.copy(result)
    plain.drawn = {view: [s for s in result.drawn.get(view, []) if not isinstance(s, Slant)]}
    return plain


def simplify(pixels, detail=0.008):
    size = float(np.ptp(pixels, axis=0).max())
    few = cv2.approxPolyDP(pixels.astype(np.float32), detail * size, True).reshape(-1, 2).astype(float)
    return few if len(few) >= 3 else pixels


# --- finding the outline in a photo ----------------------------------------

SIZES = np.geomspace(0.2, 5.0, 141)  # relative to the depth that was guessed
TAPERS = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])  # how much wider the last slice is than the middle one
CLEAR = 0.35  # at least this share of an outline has to lie on edges
WEAK = 20.0  # brightness changes (Sobel) below this are noise or a shadow, not an edge


def find_outline(alignment, result, view, edge_map, own="front", bent=False):
    """Outline of a part in a photo from another side, from the edges there, or
    None when they do not show it clearly. The heights are known; looked for are
    the two sides: first with one size and shift for the whole part, then exactly."""
    h, axis = ACROSS[view][0], slice_axis(result)
    if view not in alignment.cameras or axis not in (1, h):
        return None
    if axis == 1:
        y = result.centers[:, 1]
        lo, hi = _extent(result, h)
        depth = result.centers[:, 2 - h]
    else:  # a flat part, seen from its edge
        points = result.rings()
        y = np.linspace(points[..., 1].max(), points[..., 1].min(), 40)
        lo, hi = np.full(40, points[..., h].min()), np.full(40, points[..., h].max())
        depth = np.full(40, points[..., 2 - h].mean())
    p = np.zeros((2, len(y), 3))
    p[..., 1], p[0, :, h], p[1, :, h] = y, lo, hi
    p[..., 2 - h] = depth
    a, b = part_pixels(alignment, view, p, _without_slant(result, view), bent)
    middle, half = 0.5 * (a + b), 0.5 * np.abs(b[:, 0] - a[:, 0])
    # How far the guess may be off. The opposite photo only differs by how it was taken,
    # and what is round from one side mostly is round from the other.
    if ACROSS[own][0] == h or getattr(result, "sized", False):
        tries = [(0.06, 0.2)]
    else:
        tries = [(0.12, 0.5)] * (result.kind == "circle") + [(1.0, 1.1)]
    best, sides = 0.0, None
    for spread, shifts in tries:
        score, found = _two_sides(edge_map, middle, half, spread, shifts)
        if score > max(1.4 * best, CLEAR):  # something less expected has to be a lot clearer
            best, sides = score, found
    if sides is None:
        return None
    return trace(edge_map, *sides, np.array([1.0, 0.0]), straight=result.kind == "rect" or result.profile.corners)


def find_shift(alignment, view, parts, edge_map):
    """How many pixels further right the parts are in a photo than expected, by
    the edges along their common silhouette. parts: [(result, bent)]. None if unclear."""
    outlines = [shown_outline(alignment, result, view, bent) for result, bent in parts]
    if not outlines:
        return None
    lo, hi = (np.array([getattr(o, f)(axis=0) for o in outlines]) for f in ("min", "max"))
    lo, hi = np.floor(lo.min(axis=0)).astype(int), np.ceil(hi.max(axis=0)).astype(int)
    if (hi - lo).min() < 8 or (hi - lo).max() > 20000:
        return None
    mask = np.zeros((hi - lo + 1)[::-1], np.uint8)
    for outline in outlines:
        cv2.fillPoly(mask, [np.rint(outline - lo).astype(np.int32)], 1)
    rows = np.flatnonzero(mask.any(axis=1))
    left, right = mask[rows].argmax(axis=1), mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    middle = np.stack([0.5 * (left + right), rows], axis=1) + lo
    score, (moved, _) = _two_sides(edge_map, middle, 0.5 * (right - left) + 1.0, 0.06, 0.8)
    return float(moved[0, 0] - middle[0, 0]) if score > CLEAR else None


def _two_sides(edge_map, middle, half, spread, reach, outermost=False, alike=None):
    """How clear the edges are, and the (middle, half width) of the slices moved and
    sized as a whole so that both their ends lie on them.

    alike: how far the size is likely to be off, up or down, if that is known."""
    n = len(half)
    rows = np.unique(np.linspace(0.04 * n, 0.96 * (n - 1), 60).astype(int))
    edges = cv2.GaussianBlur(np.abs(edge_map.gx), (0, 0), 1.5)
    edges = np.minimum(edges / max(float(np.percentile(edges, 97)), WEAK), 1.0)
    sizes = SIZES[np.abs(np.log(SIZES)) < 3 * spread]
    tapers = TAPERS if spread > 0.1 else TAPERS[TAPERS == 0.0]
    typical = float(np.median(half[rows]))
    shifts = np.linspace(-reach, reach, int(np.clip(2 * reach * typical / 3, 51, 151))) * typical
    x0, ys, down = middle[rows, 0], middle[rows, 1], np.linspace(-1.0, 1.0, n)
    widths = half[rows] * (1.0 + tapers[:, None] * down[rows])  # (tapers, rows)

    def along(side):
        x = x0 + shifts[:, None, None, None] + side * sizes[:, None, None] * widths  # (shifts, sizes, tapers, rows)
        flat = x.astype(np.float32).reshape(len(shifts) * len(sizes), -1)  # OpenCV limits each side to 32767
        at = cv2.remap(edges, flat, np.tile(ys, (len(flat), len(tapers))).astype(np.float32), cv2.INTER_LINEAR)
        return at.reshape(x.shape).mean(axis=-1)

    left, right = along(-1.0), along(1.0)
    score = np.where(np.minimum(left, right) < 0.2, 0.0, np.minimum(left, right) + 0.25 * np.maximum(left, right))
    score = score * (1.0 - 0.5 * np.abs(tapers))  # as drawn, unless the edges say otherwise
    if spread < 0.5 and not outermost:
        # Smaller is less likely: stripes on the surface are edges too, and they all lie inside.
        off = alike or np.where(sizes < 1, 0.4 * spread, spread)
        away = (np.log(sizes) / off) ** 2 + (shifts[:, None] / (0.5 * reach * typical)) ** 2
        likely = score * np.exp(-0.25 * away)[..., None]
        i, j, k = np.unravel_index(np.argmax(likely), score.shape)
        if alike:
            score = likely
    else:  # for the same reason, take the outermost
        i, j, k = max(np.argwhere(score >= 0.8 * score.max()), key=lambda at: sizes[at[1]] + 0.5 * score[tuple(at)])
    return score[i, j, k], (middle + [shifts[i], 0.0], sizes[j] * half * (1.0 + tapers[k] * down))


def trace(edge_map, middle, half, direction, straight=False, reach=0.12, least=0.0):
    """Outline around slices: each end of middle +- half * direction is moved to the nearest
    edge. None if fewer of the ends than `least` (a share) are near one, on either side."""
    sides = []
    for sign in (-1.0, 1.0):
        found = np.array([edge_map.cast_ray(m, sign * direction, (1 - reach) * r - 2, (1 + reach) * r + 2, expected=r) or np.nan
                          for m, r in zip(middle, half)])
        if np.isfinite(found).mean() < 0.5:
            found = steepest(edge_map, middle, half, sign * direction, reach)
        offset = found / half
        ok = np.isfinite(offset)
        if ok.mean() < least:
            return None
        if ok.mean() < 0.3:
            offset = np.ones(len(half))
        else:
            k = np.arange(len(half))
            offset = np.interp(k, k[ok], offset[ok])
            if straight:
                fit = np.polyfit(k, offset * half, 1, w=1.0 / (1.0 + np.abs(offset - np.median(offset)) * 50))
                offset = np.polyval(fit, k) / half
            elif len(k) >= 5:
                offset = gaussian_filter1d(median_filter(offset, size=5, mode="nearest"), 1.5, mode="nearest")
        sides.append(middle + (sign * offset * half)[:, None] * direction)
    return simplify(np.concatenate([sides[0], sides[1][::-1]]), 0.02 if straight else 0.008)


def walk(edge_map, middle, half, direction, straight=False, least=0.5):
    """Outline around slices, found like in the main window: from the first slice on,
    each one is looked for around the size and place of the one before it. So the
    part may get much thinner or thicker along the way, which `trace` cannot follow.
    None if fewer of the slices than `least` (a share) touch an edge."""
    size, offset, missed = max(float(half[0]), 1.0), 0.0, 0
    sizes, offsets, seen, edge_map = [], [], [], edge_map.in_color()
    for i, (center, expected) in enumerate(zip(middle, half)):
        size = max(size * expected / half[max(i - 1, 0)], 1.0)
        at = center + offset * direction
        # The longer no edge was seen, the further off the size may be. The base was
        # drawn by hand, so the first slice may be off a little more too.
        change = min(SweepOptions.max_change + 0.02 * missed, 0.4)
        factor, shift, *hits = fit_slice(edge_map, at, direction, size, size, change, 4.0 * (i == 0))
        size, offset = max(size * factor, 1.0), offset + shift
        seen.append(any(h is not None for h in hits))
        missed = 0 if seen[-1] else missed + 1
        sizes.append(size)
        offsets.append(offset)
    if np.mean(seen) < least:
        return None
    k, lines = np.arange(len(half)), []
    for values in (sizes, offsets):
        values = np.interp(k, k[seen], np.array(values)[seen])  # even from one edge to the next where there is none
        if straight:
            lines.append(np.polyval(np.polyfit(k, values, 1), k))
        elif len(k) >= 5:
            lines.append(gaussian_filter1d(median_filter(values, size=5, mode="nearest"), 1.5, mode="nearest"))
        else:
            lines.append(values)
    size, offset = np.maximum(lines[0], 1.0), lines[1]
    sides = [middle + (offset + sign * size)[:, None] * direction for sign in (-1.0, 1.0)]
    return simplify(np.concatenate([sides[0], sides[1][::-1]]), 0.02 if straight else 0.008)


def steepest(edge_map, middle, half, direction, reach):
    """Where the brightness changes the most near the expected ends, for photos with
    too little contrast for the edge map. nan where there is hardly any change."""
    t = np.linspace(-1.0, 1.0, 61) * (reach * half + 2)[:, None]  # (slices, steps)
    at = (middle[:, None] + (half[:, None] + t)[..., None] * direction).astype(np.float32)
    change = np.abs(sum(cv2.remap(cv2.GaussianBlur(g, (0, 0), 1.0), at, None, cv2.INTER_LINEAR) * d
                        for g, d in zip((edge_map.gx, edge_map.gy), direction)))
    best = np.argmax(change * np.linspace(1.0, 0.7, 31)[np.abs(np.arange(-30, 31))], axis=1)
    rows = np.arange(len(half))
    return np.where(change[rows, best] >= WEAK, half + t[rows, best], np.nan)


def follow_edges(alignment, result, view, edge_map, bent=True, ends=False, line=None):
    """Outline of a swept part in a photo that shows its length: every slice keeps
    its place and gets the size that the edges on both sides of it give (see `walk`).

    ends: also look for both ends, in another photo than the one they were drawn in.
    line: the sweep, if it was drawn in this photo; it most likely lies on the part."""
    h, axis = ACROSS[view][0], slice_axis(result)
    if view not in alignment.cameras or axis not in (1, h):
        return None
    across = 1 if axis == h else h
    p = np.zeros((2, len(result.centers), 3)) + result.centers
    p[0, :, across], p[1, :, across] = _extent(result, across)
    a, b = part_pixels(alignment, view, p, _without_slant(result, view), bent)
    half = 0.5 * np.linalg.norm(b - a, axis=1)
    direction = normalize((b - a).mean(axis=0))
    middle = 0.5 * (a + b)
    if axis == h:  # things nearer to the camera than the marked points appear higher or lower
        reach = alignment.tolerance / alignment.cameras[view].scale / max(float(np.median(half)), 1e-6)
        turned = SimpleNamespace(gx=edge_map.gy.T)
        starts = [middle]
        if line is not None and abs(np.mean(line, axis=0)[1] - middle[:, 1].mean()) < 2 * reach * np.median(half):
            starts.append(middle + [0.0, np.mean(line, axis=0)[1] - middle[:, 1].mean()])
        tries = [_two_sides(turned, start[:, ::-1], half, 0.1, min(reach, 0.7), alike=0.2 if reach > 0.5 else None)
                 for start in starts]
        score, (found, size) = max(tries, key=lambda t: t[0])
        if score > CLEAR:
            middle, half = found[:, ::-1], size
    if ends and axis == h and abs(middle[-1, 0] - middle[0, 0]) > 8:
        y = np.linspace((middle[:, 1] - half).min(), (middle[:, 1] + half).max(), 40)
        at, long = 0.5 * (middle[0, 0] + middle[-1, 0]), 0.5 * abs(middle[-1, 0] - middle[0, 0])
        score, (found, size) = _two_sides(edge_map, np.stack([np.full(40, at), y], axis=1), np.full(40, long),
                                            0.09, 0.3, outermost=True)
        if score > CLEAR:
            middle[:, 0] = found[0, 0] + (middle[:, 0] - at) * float(np.median(size)) / long
    corners = result.profile.corners
    if line is None:  # what another photo shows; the size is known from the one the part was swept in
        found = trace(edge_map, middle, half, direction, straight=corners, reach=0.2, least=0.5)
        return walk(edge_map, middle, half, direction, corners) if found is None else found
    found = walk(edge_map, middle, half, direction, corners)
    return trace(edge_map, middle, half, direction, straight=corners, reach=0.2, least=0.5) if found is None else found
