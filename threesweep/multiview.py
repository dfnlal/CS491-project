"""Parts measured from several photos of the same object (no Qt in here).

One photo does not show depth. With photos from the front and from a side,
taken about 90 degrees apart, every point seen in both has a known place:
the front gives left-right, the side gives front-back, both give the height.

  - Common points: the user marks the same spot in two or more photos. They
    bring the photos to one scale and position, and become 3D points.
  - Body ("mv_round", "mv_box"): an outline from the front and one from the
    side give the width and the depth at every height. What the surface does
    in between is not in the outlines, so the user picks the section.
  - Base and sweep ("mv_sweep"): a base drawn on one photo, swept in any (basesweep.py).
  - Flat part ("mv_plate"): a slab through three or more common points.

World space is that of the front photo (see geometry.py), so everything else
in the program works on these parts as it does on parts from one photo.
The cameras are taken to be level, far away and 90 degrees apart. Real photos
are not quite like that, so marks never agree exactly. A mark is still taken
to be what the user says it is: every photo is bent a little until its marks
fall on their common points, and outlines drawn in it are bent along. Parts
drawn in the main window take their depth from the common points on them.
"""

import copy
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .basesweep import build_base_sweep
from .freeform import is_simple, polygon_area
from .geometry import normalize, smooth_polyline
from .outline import SEGMENTS, _widths, clean_outline
from .primitives import Profile
from .refine import (ACROSS, VIEWS, FittedSweep, Placed, Remap, _near, _remap, fit_outlines, level_ends, slice_axis,
                     stand_upright)
from .sweep import SweepResult

FRONTAL, SIDE = ("front", "back"), ("right", "left")
MULTIVIEW_KINDS = ("mv_round", "mv_box", "mv_plate", "mv_sweep")
PLATE_THICKNESS = 0.06  # of the plate's larger side
ON_POINT = 0.03  # a click this close to a common point means that point, relative to the part's size


@dataclass
class Camera:
    """Turns pixels of one photo into world coordinates and back."""

    view: str
    scale: float = 1.0  # world units (front photo pixels) per pixel
    across: float = 0.0
    up: float = 0.0

    def to_world(self, pixels):
        """(left-right coordinate, height) of pixels; the first is X or Z, see ACROSS."""
        p = np.asarray(pixels, dtype=float)
        sign = ACROSS[self.view][1]
        return np.stack([sign * (self.scale * p[..., 0] - self.across), self.up - self.scale * p[..., 1]], axis=-1)

    def project(self, points):
        p = np.asarray(points, dtype=float)
        axis, sign = ACROSS[self.view]
        return np.stack([(sign * p[..., axis] + self.across) / self.scale, (self.up - p[..., 1]) / self.scale], axis=-1)


@dataclass
class Alignment:
    cameras: dict  # view -> Camera, only for photos that could be placed
    points: dict  # id -> (3,) world position; nan where the marks do not tell
    errors: dict  # id -> how far its marks are from agreeing, world units
    tolerance: float  # errors above this mean that a mark is in the wrong place
    missing: dict  # view -> what is still needed to place the photo
    assumed: dict = field(default_factory=dict)  # view -> opposite photo it shares no point with
    anchors: dict = field(default_factory=dict)  # view -> (mark pixels, world correction at each)
    seen: dict = field(default_factory=dict)  # id -> views it is marked in

    def correction(self, view, pixels):
        """How far the photo has to be bent at these pixels; exact at its marks."""
        pixels = np.asarray(pixels, dtype=float)
        if view not in self.anchors:
            return np.zeros(pixels.shape)
        at, shift = self.anchors[view]
        w = 1.0 / (((pixels[..., None, :] - at) ** 2).sum(axis=-1) + 1e-6)
        return (w[..., None] * shift).sum(axis=-2) / w.sum(axis=-1)[..., None]

    def to_world(self, view, pixels):
        return self.cameras[view].to_world(pixels) + self.correction(view, pixels)

    def project(self, view, points):
        camera = self.cameras[view]
        pixels = camera.project(points)
        axis, sign = ACROSS[view]
        for _ in range(3):
            shift = self.correction(view, np.nan_to_num(pixels))
            moved = np.array(points, dtype=float)
            moved[..., axis] -= shift[..., 0]
            moved[..., 1] -= shift[..., 1]
            pixels = camera.project(moved)
        return pixels

    def suspicious(self, pid):
        return self.errors.get(pid, 0.0) > self.tolerance

    def solved(self, pid):
        return pid in self.points and bool(np.isfinite(self.points[pid]).all())


@dataclass
class MultiView:
    photos: dict = field(default_factory=dict)  # view -> path; the front is the model's own photo
    points: dict = field(default_factory=dict)  # id -> {view: [x, y]} in pixels
    # Found by the edges of the parts (adjust.py) for a photo that shares no point with the
    # opposite one: view -> [column, opposite view, column there] of the same place.
    beside: dict = field(default_factory=dict)

    def __bool__(self):
        return bool(self.photos or self.points)

    def new_point(self):
        pid = max(self.points, default=0) + 1
        self.points[pid] = {}
        return pid

    def to_dict(self, relative=str):
        data = {
            "photos": {v: relative(p) for v, p in self.photos.items()},
            "points": {str(i): {v: [float(x) for x in p] for v, p in marks.items()} for i, marks in self.points.items()},
        }
        if self.beside:
            data["beside"] = {v: [float(x), other, float(there)] for v, (x, other, there) in self.beside.items()}
        return data

    @classmethod
    def from_dict(cls, data, folder):
        photos = {v: str(Path(folder) / p) for v, p in data.get("photos", {}).items() if v in VIEWS[1:]}
        points = {}
        for i, marks in data.get("points", {}).items():
            points[int(i)] = {v: [float(p[0]), float(p[1])] for v, p in marks.items() if v in VIEWS}
        if not all(np.isfinite(p).all() for marks in points.values() for p in marks.values()):
            raise ValueError("the marked points are damaged")
        beside = {v: [float(x), other, float(there)] for v, (x, other, there) in data.get("beside", {}).items()}
        if not all(v in VIEWS and other in VIEWS and np.isfinite([x, there]).all() for v, (x, other, there) in beside.items()):
            raise ValueError("the place of a photo is damaged")
        return cls(photos, points, beside)

    # --- placing the photos ----------------------------------------------

    def _placeable(self):
        """Photos with enough shared points, in the order they can be placed."""
        placed, missing, assumed = ["front"], {}, {}
        progress = True
        while progress:
            progress, missing = False, {}
            for view in VIEWS:
                if view in placed or not any(view in m for m in self.points.values()):
                    continue
                shared = [m for m in self.points.values() if view in m and any(v in m for v in placed)]
                family = FRONTAL if view in FRONTAL else SIDE
                known = [v for v in family if v in placed]
                heights = [m[view][1] for m in shared]
                if len(shared) < 2:
                    missing[view] = "mark 2 points here that are also marked in another photo"
                elif np.ptp(heights) < 10:
                    missing[view] = "mark points at two different heights, such as the top and the bottom"
                else:
                    if known and not any(v in m for m in shared for v in known):
                        assumed[view] = known[0]
                    placed.append(view)
                    progress = True
                    break
        return placed, missing, assumed

    def align(self):
        """Scale and position of every photo and the place of every common point.

        All are solved together by least squares, and every mark counts. Only one
        that is far from the rest counts less, so that a slip (the wrong corner)
        does not spoil the others. Two opposite photos without a common point
        are placed so that their marks at the same height lie behind each other.
        """
        placed, missing, assumed = self._placeable()
        col = {}

        def column(*key):
            return col.setdefault(key, len(col))

        rows = []  # ([(column, factor)], constant)
        for pid, marks in self.points.items():
            for view, (x, y) in marks.items():
                if view not in placed:
                    continue
                axis, sign = ACROSS[view]
                for pixel, coordinate, offset, s in ((x, axis, "across", sign), (y, 1, "up", -1.0)):
                    terms = [(column(pid, coordinate), -s)]
                    constant = 0.0
                    if view == "front":
                        constant = pixel
                    else:  # scale * pixel - offset = s * coordinate
                        terms += [(column(view, "scale"), pixel), (column(view, offset), -1.0)]
                    rows.append((terms, constant))
        if not rows:
            return Alignment({"front": Camera("front")}, {}, {}, 5.0, missing)
        a, b = np.zeros((len(rows) + 3, len(col))), np.zeros(len(rows) + 3)
        for i, (terms, constant) in enumerate(rows):
            for c, factor in terms:
                a[i, c] = factor
            b[i] = -constant
        # Depth has no natural zero, nor has a photo that shares no point with the
        # opposite one: their points are centered first, and moved below.
        alone = {v: [p for p, m in self.points.items() if v in m] for v in assumed}
        for (pid, coordinate), c in col.items():
            if coordinate == 2 and not any(pid in alone[v] for v in alone if v in SIDE):
                a[-1, c] = 1.0
        for i, view in enumerate(alone):
            for pid in alone[view]:
                a[-2 - i, col[pid, ACROSS[view][0]]] = 1.0
        ys = [m["front"][1] for m in self.points.values() if "front" in m]
        size = max(float(np.ptp(ys)) if ys else 0.0, 100.0)
        weights = np.ones(len(b))
        for _ in range(15):
            solution = np.linalg.lstsq(a * weights[:, None], b * weights, rcond=None)[0]
            weights = (1.0 + ((a @ solution - b) / (0.03 * size)) ** 2) ** -0.5
            weights[-3:] = 1.0

        cameras = {"front": Camera("front")}
        for view in placed[1:]:
            scale, across, up = (float(solution[col[view, k]]) for k in ("scale", "across", "up"))
            if not 0.02 < scale < 50:
                missing[view] = "its marks contradict the other photos; check that the top is not marked as the bottom"
                continue
            cameras[view] = Camera(view, scale, across, up)
        shifts = {}
        for view, other in assumed.items():
            axis, sign = ACROSS[view]

            def places(pids):
                return [(solution[col[p, axis]], solution[col[p, 1]], set(self.points[p]) - {view, other}) for p in pids]

            x, known, there = self.beside.get(view, (0.0, None, 0.0))
            if known == other and view in cameras and other in cameras:
                shift = float(cameras[other].to_world([there, 0.0])[0] - cameras[view].to_world([x, 0.0])[0])
            else:
                shift = _side_by_side(places(alone[view]), places([p for p, m in self.points.items() if other in m]), size)
            shifts.update({(p, axis): shift for p in alone[view]})
            if view in cameras:
                cameras[view].across -= sign * shift
        points, errors, anchors = {}, {}, {}
        for pid, marks in self.points.items():
            seen = {}
            for view, pixel in marks.items():
                if view in cameras:
                    h, v = cameras[view].to_world(pixel)
                    seen.setdefault(ACROSS[view][0], []).append(h)
                    seen.setdefault(1, []).append(v)
            points[pid] = np.array([solution[col[pid, k]] + shifts.get((pid, k), 0.0) if k in seen else np.nan for k in range(3)])
            errors[pid] = max((float(np.ptp(v)) for v in seen.values()), default=0.0)
        for view, camera in cameras.items():
            pids = [p for p, m in self.points.items() if view in m]
            if pids:
                at = np.array([self.points[p][view] for p in pids])
                target = np.array([points[p][[ACROSS[view][0], 1]] for p in pids])
                anchors[view] = (at, target - camera.to_world(at))
        seen = {pid: set(marks) for pid, marks in self.points.items()}
        return Alignment(cameras, points, errors, max(8.0, 0.1 * size), missing, assumed, anchors, seen)

    def refine(self, result, outlines=None):
        """Improve a part swept in the front photo with what the others show: it
        stands upright, has the depth of the common points on it, and fills the
        outlines found or drawn in the other photos."""
        if not self.points and not outlines:
            return result
        alignment = self.align()
        if len(alignment.cameras) > 1:
            result = stand_upright(result)
        result = depth_from_points(alignment, result)
        return fit_outlines(alignment, result, outlines) if outlines else result

    # --- parts -----------------------------------------------------------

    def build(self, spec):
        alignment = self.align()
        if spec.kind == "mv_plate":
            return build_plate(alignment, spec.corners, spec.thickness)
        if spec.kind == "mv_sweep":
            return fit_base_sweep(alignment, build_base_sweep(alignment, spec.base, spec.sweep), spec)
        return build_body(alignment, spec.outlines, spec.kind)


def fit_base_sweep(alignment, part, spec):
    """A swept base with the outlines that were found or drawn for it."""
    return fit_outlines(alignment, part, spec.outlines, own=spec.base["view"], bent=True, swept_in=spec.sweep["view"])


def _side_by_side(moving, fixed, size):
    """Shift that brings the corners of two opposite sides of an object behind
    each other. Both are [(sideways, height, other photos the point is in)].

    Corners are matched by height, so that a knob marked on one side only does
    not push the photos apart. Two points that a third photo shows on its side
    belong together more likely: they are on the same edge of the object."""
    def table(points):
        return np.array([p[:2] for p in points], dtype=float)

    at, to = table(moving), table(fixed)
    middles = [0.5 * (p[:, 0].min() + p[:, 0].max()) for p in (at, to)]
    level = np.abs(to[None, :, 1] - at[:, None, 1]) < 0.04 * size
    alike = np.array([[bool(m[2] & f[2]) for f in fixed] for m in moving])

    def agreement(shift):
        d = (to[None, :, 0] - at[:, None, 0] - shift) / (0.03 * size)
        match = np.where(level, np.exp(-d * d) * np.where(alike, 1.0, 0.6), 0.0)
        return match.max(axis=1).sum()

    shift = middles[1] - middles[0]
    tries = (to[None, :, 0] - at[:, None, 0])[level & alike]
    if len(tries) and max(map(agreement, tries)) > agreement(shift) + 0.5:
        shift = max(tries, key=agreement)
    for _ in range(10):
        gap = to[None, :, 0] - (at[:, None, 0] + shift)
        cost = np.where(level, np.abs(gap), np.inf)
        nearest = np.argmin(cost, axis=1)
        found = cost.min(axis=1) < 0.15 * size
        if found.sum() < 2:
            break
        shift += gap[np.arange(len(at)), nearest][found].mean()
    return float(shift)


@dataclass
class BodySweep(Placed, SweepResult):
    """A swept part whose depth changes independently of its width."""

    sized = True  # both are measured

    depths: np.ndarray = None  # (N,) like `scales`, for the direction away from the front photo
    drawn: dict = field(default_factory=dict)

    def rings(self, shape=None, idx=None):
        shape = self.profile.shape if shape is None else shape
        idx = slice(None) if idx is None else np.asarray(idx)
        vs = np.cross(self.axes[idx], self.us[idx])
        x = self.scales[idx][:, None, None] * shape[None, :, 0:1] * self.us[idx][:, None, :]
        z = self.depths[idx][:, None, None] * shape[None, :, 1:2] * vs[:, None, :]
        return self.centers[idx][:, None, :] + x + z

    def sizes(self):
        r = np.linalg.norm(self.profile.shape, axis=1).max()
        return r * np.stack([self.scales, self.depths], axis=1)


def _world_outline(alignment, view, pixels):
    """Outline in (left-right, height), counterclockwise, or a ValueError."""
    if view not in alignment.cameras:
        raise ValueError(f"The {view} photo is not aligned yet: {alignment.missing.get(view, 'mark common points first')}.")
    clean_outline(pixels)  # the same checks as for an outline in one photo
    pixels = np.array(pixels, dtype=float)
    if view in alignment.anchors:  # corners clicked next to a common point were meant to be that point
        reach = ON_POINT * np.ptp(pixels, axis=0).max()
        for mark in alignment.anchors[view][0]:
            d = np.linalg.norm(pixels - mark, axis=1)
            if d.min() <= reach:
                pixels[np.argmin(d)] = mark
        clean_outline(pixels)
    poly = alignment.to_world(view, pixels)
    return poly if polygon_area(poly) > 0 else poly[::-1].copy()


def points_on(alignment, axis, poly):
    """Ids of the 3D points that lie on or inside an outline in (X or Z, height)."""
    margin = max(2 * ON_POINT * float(np.ptp(poly, axis=0).max()), 0.25 * alignment.tolerance)  # small parts
    contour = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    return [
        pid for pid, p in alignment.points.items()
        if alignment.solved(pid) and cv2.pointPolygonTest(contour, (float(p[axis]), float(p[1])), True) >= -margin
    ]


def _edge_points(alignment, axis, poly, pids):
    """The points along the outline. One well inside it may be on something that
    sticks out of the part, like a knob, so it says nothing about the part's size
    as long as there are others."""
    contour = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    margin = max(0.08 * float(np.ptp(poly, axis=0).min()), 0.25 * alignment.tolerance)
    near = [i for i in pids if cv2.pointPolygonTest(
        contour, (float(alignment.points[i][axis]), float(alignment.points[i][1])), True) <= margin]
    size = 0.03 * float(np.ptp(poly, axis=0).max())
    return near if near and np.ptp([alignment.points[i][2 - axis] for i in near]) >= size else pids


def _ends(values):
    """Both ends of the points' range; corners of one edge that differ a little are averaged."""
    values = np.asarray(values, dtype=float)
    near = 0.12 * np.ptp(values)
    return values[values <= values.min() + near].mean(), values[values >= values.max() - near].mean()


def _extent_from_points(alignment, axis, poly):
    """Rectangle that stands in for an outline that was not drawn: as deep (or
    wide) as the common points on the drawn one."""
    other = 2 - axis
    pids = _edge_points(alignment, axis, poly, points_on(alignment, axis, poly))
    values = [alignment.points[i][other] for i in pids]
    if len(values) < 2 or np.ptp(values) < 0.03 * np.ptp(poly, axis=0).max():
        raise ValueError(
            "Also outline the part in a photo from the side, or mark common points on its nearest and its farthest edge."
        )
    (lo, hi), (bottom, top) = _ends(values), (poly[:, 1].min(), poly[:, 1].max())
    return np.array([[lo, bottom], [hi, bottom], [hi, top], [lo, top]]), _seen_ends(alignment, pids, other, lo, hi, bottom, top)


def _seen_ends(alignment, pids, other, lo, hi, bottom, top):
    """view -> step to where its own marks put both ends of a part that spans
    lo..hi. What is closer to the camera looks larger, so that differs a little."""
    out = {}
    for view in SIDE if other == 2 else FRONTAL:
        seen = [alignment.points[i][other] for i in pids if view in alignment.seen[i]]
        if len(seen) >= 2:
            a, b = _ends(seen)
            if max(abs(a - lo), abs(b - hi)) < 0.2 * (hi - lo):  # it shows both ends
                two, ends = np.ones(2), np.array([bottom, top])
                out[view] = [Remap(1, other, ends, lo * two, hi * two, ends, a * two, b * two)]
    return out


def depth_from_points(alignment, result):
    """Move a part drawn in the front photo to the depth of the common points on
    it. A flat part also gets its thickness from them, if they are apart."""
    rings = result.rings()
    hull = cv2.convexHull(rings[..., :2].reshape(-1, 2).astype(np.float32)).reshape(-1, 2)
    pids = points_on(alignment, 0, hull)
    if not pids:
        return result
    z = np.array([alignment.points[i][2] for i in pids])
    edge = _edge_points(alignment, 0, hull, pids)
    lo, hi = _ends([alignment.points[i][2] for i in edge])
    deep = float(np.median(np.ptp(rings[..., 2], axis=1))) or float(np.ptp(rings[..., 2]))
    if result.profile.corners:
        middle, half = 0.5 * (lo + hi), 0.5 * (result.centers[-1, 2] - result.centers[0, 2])
        sized = hi - lo > 0.03 * np.ptp(hull, axis=0).max()
        if sized:
            half = 0.5 * (hi - lo)
        result.centers[:, 2] = middle - half, middle + half
        result.profile.center = result.centers[0].copy()
    elif result.kind == "rect" and slice_axis(result) is not None and hi - lo > max(0.3 * deep, 0.1 * np.ptp(hull[:, 0])):
        sized = True  # the points are on its near and its far side
        result = FittedSweep.of(result)
        result.stretch[:, 2] *= (hi - lo) / deep
        result.centers[:, 2] += 0.5 * (lo + hi) - result.centers[:, 2].mean()
        result.profile.center = result.centers[0].copy()
    else:
        sized, wanted = False, []
        for pid in pids:  # a point on the surface lies in front of the axis, one on the outline beside it
            p, centers = alignment.points[pid], result.centers
            i = int(np.argmin(np.linalg.norm(centers[:, :2] - p[:2], axis=1)))
            off = 0.0
            if result.kind == "rect":  # it shows its near side, and a photo from behind the far one
                off = 0.5 * float(np.ptp(rings[i, :, 2]))
            elif 0.03 < i / (len(centers) - 1) < 0.97:
                r = result.radii()[i]
                off = float(np.sqrt(max(r * r - np.sum((centers[i, :2] - p[:2]) ** 2), 0.0)))
            wanted.append(p[2] - (off if "front" in alignment.seen[pid] else -off) - centers[i, 2])
        shift = float(np.median(wanted))
        result.centers[:, 2] += shift
        result.profile.center[2] += shift
    if sized:
        result = FittedSweep.of(result)
        result.sized = True
        for view, steps in _seen_ends(alignment, edge, 2, lo, hi, hull[:, 1].min(), hull[:, 1].max()).items():
            result.drawn[view] = steps + result.drawn.get(view, [])
    result.measured = True
    return result


def build_body(alignment, outlines, kind, spacing=5.0):
    front = next((v for v in FRONTAL if outlines.get(v)), None)
    side = next((v for v in SIDE if outlines.get(v)), None)
    if front is None and side is None:
        raise ValueError("Draw the outline of the part in the front (or back) photo, in a side photo, or in both.")
    polys = [v and level_ends(_world_outline(alignment, v, outlines[v])) for v in (front, side)]
    drawn = {}
    if front is None:
        polys[0], drawn = _extent_from_points(alignment, 2, polys[1])
    if side is None:
        polys[1], drawn = _extent_from_points(alignment, 0, polys[0])
    ranges = np.array([[p[:, 1].max(), p[:, 1].min()] for p in polys])
    heights = ranges[:, 0] - ranges[:, 1]
    if np.abs(ranges[0] - ranges[1]).max() > 0.15 * heights.max():
        raise ValueError("The two outlines do not cover the same heights. Outline the same part in both photos.")
    # Hand-drawn outlines end a few pixels apart; each is stretched to their mean.
    top, bottom = ranges.mean(axis=0)
    t = np.linspace(0.0, 1.0, max(int(round((top - bottom) / spacing)), 4) + 1)
    if kind == "mv_box":  # straight sides: keep every corner exactly where it was drawn
        corners = np.concatenate([(r[0] - p[:, 1]) / h for p, r, h in zip(polys, ranges, heights)])
        t = np.unique(np.concatenate([t, corners]).clip(0.0, 1.0))
        t = t[np.concatenate([[True], np.diff(t) * (top - bottom) > 0.5])]
        t[-1] = 1.0
    middle, half = [], []
    for poly, r, h in zip(polys, ranges, heights):
        edge = 1e-6 * h
        down = np.array([0.0, -1.0])
        sides = _widths(poly, np.zeros(2), down, (-r[0] + t * h).clip(-r[0] + edge, -r[1] - edge))
        if kind == "mv_round" and len(t) >= 7:
            sides = np.stack([smooth_polyline(np.stack([t * h, s], axis=1), 1.5)[:, 1] for s in sides.T], axis=1)
        middle.append(sides.mean(axis=1))
        half.append(0.5 * (sides[:, 1] - sides[:, 0]))
    r = float(max(half[0].max(), half[1].max()))
    half = [np.maximum(h, 0.01 * r) for h in half]  # a pointed tip, but still a closed ring
    if kind == "mv_round":
        phi = np.linspace(0.0, 2.0 * np.pi, SEGMENTS, endpoint=False)
        section, shape = "free", r * np.stack([np.cos(phi), np.sin(phi)], axis=1)
    else:
        section, shape = "rect", r * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    centers = np.stack([middle[0], top - t * (top - bottom), middle[1]], axis=1)
    axis, u, n = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), len(t)
    body = BodySweep(Profile(section, centers[0].copy(), axis, u, shape), centers, np.tile(axis, (n, 1)),
                     np.tile(u, (n, 1)), half[0] / r, measured=True, depths=half[1] / r, drawn=drawn)
    body.drawn.update({v: [_remap(body, 1, v, p)] for v, p in zip((front, side), polys) if v})
    for view in VIEWS:  # outlines in the opposite photos only place the texture
        if view not in (front, side) and view in alignment.cameras and outlines.get(view):
            try:
                poly = level_ends(_world_outline(alignment, view, outlines[view]))
            except ValueError:
                continue
            if _near(body, view, poly):
                body.drawn[view] = [_remap(body, 1, view, poly)]
    return body


def build_plate(alignment, corners, thickness=PLATE_THICKNESS):
    if len(corners) < 3 or len(set(corners)) != len(corners):
        raise ValueError("A flat part needs at least 3 different common points.")
    for pid in corners:
        if not alignment.solved(pid):
            raise ValueError(f"Point {pid} has no 3D position yet. Mark it in the front or back photo and in a side photo.")
    p = np.array([alignment.points[i] for i in corners])
    center = 0.5 * (p.min(axis=0) + p.max(axis=0))
    size = float(np.linalg.norm(p[:, None] - p[None], axis=-1).max())
    middle = p.mean(axis=0)
    _, spread, axes = np.linalg.svd(p - middle)
    if size < 5 or spread[1] < 0.02 * size:
        raise ValueError("These points lie on one line. Choose corners that enclose the part.")
    normal = normalize(axes[2])
    if np.abs((p - middle) @ normal).max() > 0.15 * size:
        raise ValueError("These points do not lie on one flat surface. Check their marks, or split the part.")
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    center = center - ((center - middle) @ normal) * normal
    u = normalize(p[1] - p[0] - ((p[1] - p[0]) @ normal) * normal)
    v = np.cross(normal, u)
    shape = np.stack([(p - center) @ u, (p - center) @ v], axis=1)
    if not is_simple(shape):
        raise ValueError("The corners cross each other. Choose them in order around the part.")
    if polygon_area(shape) < 0:
        shape = shape[::-1].copy()
    half = 0.5 * float(np.clip(thickness, 0.005, 1.0)) * size
    return SweepResult(Profile("free", center - half * normal, normal, u, shape, corners=True),
                       np.array([center - half * normal, center + half * normal]),
                       np.array([normal, normal]), np.array([u, u]), np.ones(2), measured=True)


def change(model, edit):
    """Apply `edit(multiview)` to the marks, then rebuild the parts made from
    them. Raises ValueError and changes nothing if a part would be lost."""
    before = copy.deepcopy(model.multiview)
    edit(model.multiview)
    try:
        for spec in model.specs:
            if spec.kind in MULTIVIEW_KINDS:
                model.build(spec)
    except ValueError as err:
        model.multiview = before
        raise ValueError(f"A part depends on this mark. {err}") from None
    model.rebuild()
