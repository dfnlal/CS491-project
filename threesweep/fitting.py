"""Proposing a part's three strokes from its image region (pipeline step D).

Given the region one part covers, the fitter suggests what an artist would
draw: the profile (S1, S2, S3) at one end and the axis. Each reading is
built with the usual sweep and ranked by how well it covers the region
(scoring.py). This version handles straight parts:

  - Round: the axis runs down the middle of the region (both principal
    directions are tried; a squat can runs along the short one). At the
    end where edges (`shape_lines`) show the most of an ellipse, that
    ellipse is the profile: a full rim beats a base that only shows its
    outer half. The far end's center lies b inside the visible tip,
    because only the outer half of that ellipse is outline.
  - Box: the outline of a box is a hexagon whose opposite sides are
    parallel, one pair per box edge direction. The most upright pair are
    the side edges; the other four sides form the two end faces, and the
    face whose hidden corner has brightness steps running to it is the
    visible one, drawn as S1, S2, S3.

Which way a part leans in depth is not decided here: under the
orthographic camera both choices give the same outline. Suggest depth (AI)
decides that, as for drawn parts.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import normalize, perp, resample_polyline, smooth_polyline
from .scoring import distance_to, outline, rank
from .sweep import SweepOptions, build_primitive, total_turning

STEP = 5  # px between cross-lines along the axis (the sweep's slice spacing)
RIM_SAMPLES = 72
EDGE_TOL = 2.0  # px: a point counts as seen when an edge is this close
MIN_COVERAGE = 0.5  # share of an end ellipse that edges must show
MAX_MAJOR_TURN = 30.0  # degrees the ellipse's long axis may turn from square to the axis
RIM_SPAN = 1.15  # the region may be at most this much wider just inside an end ellipse
CONSTANT_SPREAD = 0.05  # (p90 - p10) / median width under which "constant" is offered
LINEAR_RMS = 0.03  # line-fit error / median width under which "linear" is offered
BOX_PARALLEL = 12.0  # degrees by which opposite sides of a box outline may differ
FACE_CONTRAST = 1.5  # the visible end face's inner edges must be this much stronger
MIN_AREA = 50  # px; smaller regions are not fitted
CURVE_TURN = 45.0  # degrees of total turning before an axis counts as curved
CURVE_IF_IOU = 0.9  # a straight fit this good does not need a curved reading
JOIN_REACH = 4  # px a skeleton tip may sit from another part and still be a join
PROFILE_ALONG = 0.6  # s3 sits this many radii along the tangent from the join


@dataclass
class Candidate:
    kind: str  # "circle" or "rect"
    s1: tuple
    s2: tuple
    s3: tuple
    axis: list  # image points
    straight_axis: bool = True
    radius_mode: str = "free"
    flat_curves: bool = True
    hold_ends: bool = False
    result: object = None  # SweepResult, once built
    metrics: dict = field(default_factory=dict)
    score: float = float("-inf")

    def label(self):
        shape = "round section" if self.kind == "circle" else "box section"
        axis = "straight axis" if self.straight_axis else "curved axis"
        return f"{shape} · {axis} · {self.radius_mode} size"

    def options(self):
        return SweepOptions(
            straight_axis=self.straight_axis,
            radius_mode=self.radius_mode,
            flat_curves=self.flat_curves,
            hold_ends=self.hold_ends,
        )

    def spec_fields(self):
        """Keyword arguments for a PartSpec."""
        return {
            "kind": self.kind,
            "s1": [float(v) for v in self.s1],
            "s2": [float(v) for v in self.s2],
            "s3": [float(v) for v in self.s3],
            "axis": [[float(x), float(y)] for x, y in self.axis],
            "straight_axis": self.straight_axis,
            "radius_mode": self.radius_mode,
            "flat_curves": self.flat_curves,
            "hold_ends": self.hold_ends,
        }


@dataclass
class Fit:
    candidates: list  # built and scored, best first
    status: str  # "ok", "review" or "unresolved"

    @property
    def best(self):
        return self.candidates[0] if self.candidates else None


def fit_part(mask, edge_map, exclude=None, weights=None, others=None):
    """Ranked candidates for the part covering `mask` (bool image).

    exclude: pixels of other parts in front of this one; the part may
    continue behind them, so covering them is not counted against it.
    others: masks of the other parts, so a curved tip that touches one
    can start its profile at that join.
    """
    mask = np.asarray(mask, bool)
    candidates = []
    if mask.sum() >= MIN_AREA:
        lines = shape_lines(mask, edge_map, exclude)
        line_dist = distance_to(lines)
        candidates = round_candidates(mask, lines, line_dist) + box_candidates(mask, edge_map)
    for c in candidates:
        try:
            c.result = build_primitive(c.kind, c.s1, c.s2, c.s3, c.axis, edge_map, c.options())
        except ValueError:
            c.result = None
    ranked, status = rank(candidates, mask, exclude, weights, edge_map.fine_edges())
    # A handle or a bent pipe is a poor straight fit. A can or a bottle is not.
    if mask.sum() >= MIN_AREA and (not ranked or ranked[0].metrics["iou"] < CURVE_IF_IOU):
        curved = curved_candidates(mask, others)
        for c in curved:
            try:
                c.result = build_primitive(c.kind, c.s1, c.s2, c.s3, c.axis, edge_map, c.options())
            except ValueError:
                c.result = None
        ranked, status = rank(list(ranked) + curved, mask, exclude, weights, edge_map.fine_edges())
    return Fit(ranked, status)


def shape_lines(mask, edge_map, exclude=None):
    """Lines that show a part's shape: photo edges, soft ones included, plus
    the region's own outline except where a part in front of it cuts it."""
    line = outline(mask)
    if exclude is not None:
        line &= ~(cv2.dilate(np.asarray(exclude, np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return edge_map.fine_edges() | line


# --- measuring a region along a direction ----------------------------------


def mask_points(mask):
    ys, xs = np.nonzero(mask)
    return np.stack([xs, ys], axis=1).astype(float)


def principal_directions(pts):
    c = pts - pts.mean(axis=0)
    _, vecs = np.linalg.eigh(c.T @ c / len(c))
    return [vecs[:, 1], vecs[:, 0]]  # long direction first


def robust_line(x, y, rounds=2):
    """(slope, intercept) of a line fit that ignores outliers."""
    p = np.polyfit(x, y, 1)
    for _ in range(rounds):
        r = y - np.polyval(p, x)
        keep = np.abs(r) <= 3.0 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1.0
        if keep.sum() < 2:
            break
        p = np.polyfit(x[keep], y[keep], 1)
    return p


class Section:
    """A region measured along direction d: at every 1 px step along d, the
    outermost pixels across it. `line` is the centerline, as the offset
    across d at each position along d."""

    def __init__(self, pts, d):
        self.d = normalize(np.asarray(d, float))
        self.n = perp(self.d)
        t, s = pts @ self.d, pts @ self.n
        self.t_min, self.t_max = float(t.min()), float(t.max())
        idx = np.round(t - self.t_min).astype(int)
        lo = np.full(idx.max() + 1, np.inf)
        hi = np.full(idx.max() + 1, -np.inf)
        np.minimum.at(lo, idx, s)
        np.maximum.at(hi, idx, s)
        self.ts = self.t_min + np.arange(len(lo), dtype=float)
        ok = np.isfinite(lo)
        self.lo = np.interp(self.ts, self.ts[ok], lo[ok])
        self.hi = np.interp(self.ts, self.ts[ok], hi[ok])
        self.line = np.array([0.0, float(np.median(0.5 * (self.lo + self.hi)))])

    @property
    def length(self):
        return self.t_max - self.t_min

    def width(self, t):
        return np.interp(t, self.ts, self.hi - self.lo)

    def point(self, t):
        """Image point on the centerline at position t along d."""
        t = np.asarray(t, float)
        return t[..., None] * self.d + np.polyval(self.line, t)[..., None] * self.n


def straight_section(pts, d, rounds=3):
    """Section whose direction follows the region's straight centerline."""
    for i in range(rounds):
        sec = Section(pts, d)
        ts = sec.ts[::STEP]
        widths, mids = sec.width(ts), 0.5 * (np.interp(ts, sec.ts, sec.lo) + np.interp(ts, sec.ts, sec.hi))
        keep = widths > 0.3 * np.median(widths)
        if keep.sum() < 2:
            return sec
        sec.line = robust_line(ts[keep], mids[keep])
        if abs(sec.line[0]) < 1e-3 or i == rounds - 1:
            return sec
        d = sec.d + sec.line[0] * sec.n
    return sec


def lookup(dist, pts):
    """Values of an image at points; inf outside it."""
    h, w = dist.shape
    x, y = np.rint(pts[..., 0]).astype(int), np.rint(pts[..., 1]).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.full(x.shape, np.inf, np.float32)
    out[inside] = dist[y[inside], x[inside]]
    return out


# --- round parts --------------------------------------------------------------


@dataclass
class Rim:
    center: np.ndarray
    major: np.ndarray  # unit direction of the long axis
    a: float  # half of the long axis
    b: float  # half of the short axis
    coverage: float


def ellipse_points(center, major, a, b, n=RIM_SAMPLES):
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)[:, None]
    return center + a * np.cos(phi) * major + b * np.sin(phi) * perp(major)


def coverage(edge_dist, center, major, a, b):
    return float((lookup(edge_dist, ellipse_points(center, major, a, b)) <= EDGE_TOL).mean())


def fit_rim(sec, end, edges, edge_dist):
    """The ellipse of the part's round end at the start (end=0) or the end
    (end=1) of the section, or None when the edges do not show one.

    `edges` are the shape lines (`shape_lines`), `edge_dist` the distance to
    them. The ellipse's long axis is square to the part's axis and spans
    the region's width; its short half-axis b is searched so the most of
    its outline lies on edges, then fitted exactly to those edge pixels.
    """
    sign = 1.0 if end == 0 else -1.0
    tip = sec.t_min if end == 0 else sec.t_max
    b_max = min(0.5 * float((sec.hi - sec.lo).max()), 0.5 * sec.length)
    bs = np.arange(1.0, b_max + 0.25, 0.5)
    if len(bs) == 0:
        return None
    tcs = tip + sign * bs
    a = 0.5 * sec.width(tcs)
    centers = sec.point(tcs)
    phi = np.linspace(0.0, 2.0 * np.pi, RIM_SAMPLES, endpoint=False)[None, :, None]
    pts = centers[:, None, :] + a[:, None, None] * np.cos(phi) * sec.n + bs[:, None, None] * np.sin(phi) * sec.d
    cov = (lookup(edge_dist, pts) <= EDGE_TOL).mean(axis=1)
    cov[bs > a] = 0.0  # the short axis cannot be the longer one
    # The rim spans the part's width: a small ellipse right at the tip, with
    # the outline still widening past it, is not the end of the part.
    inside = sec.width(tcs + sign * np.maximum(2.0 * bs, 4.0))
    cov[inside > RIM_SPAN * 2.0 * a + 2.0] = 0.0
    j = int(np.argmax(cov))
    if cov[j] < MIN_COVERAGE:
        return None
    # Middle of the plateau of near-best values around the best one.
    good = cov >= cov[j] - 0.02
    lo, hi = j, j
    while lo > 0 and good[lo - 1]:
        lo -= 1
    while hi < len(bs) - 1 and good[hi + 1]:
        hi += 1
    j = (lo + hi) // 2
    rim = Rim(centers[j], sec.n, float(a[j]), float(bs[j]), 0.0)
    rim = refine_rim(rim, edges) or rim
    rim.coverage = coverage(edge_dist, rim.center, rim.major, rim.a, rim.b)
    turn = np.degrees(np.arccos(min(1.0, abs(float(rim.major @ sec.n)))))
    if rim.coverage < MIN_COVERAGE or turn > MAX_MAJOR_TURN:
        return None
    return rim


def refine_rim(rim, edges, band=5):
    """The ellipse fitted to the edge pixels near `rim`, if it stays close."""
    near = np.zeros(edges.shape, np.uint8)
    outline = ellipse_points(rim.center, rim.major, rim.a, rim.b, 180)
    cv2.polylines(near, [np.round(outline).astype(np.int32)], True, 1, band)
    ys, xs = np.nonzero(edges & (near > 0))
    if len(xs) < 10:
        return None
    (cx, cy), (w, h), angle = cv2.fitEllipse(np.stack([xs, ys], axis=1).astype(np.float32))
    t = np.radians(angle)
    major = np.array([np.cos(t), np.sin(t)]) if w >= h else np.array([-np.sin(t), np.cos(t)])
    a, b, center = 0.5 * max(w, h), 0.5 * min(w, h), np.array([cx, cy])
    if (
        abs(a - rim.a) > 0.15 * rim.a
        or abs(b - rim.b) > max(2.0, 0.3 * rim.b)
        or np.linalg.norm(center - rim.center) > max(2.0, 0.15 * rim.a)
    ):
        return None
    return Rim(center, major, a, b, 0.0)


def size_modes(widths):
    """Size modes worth trying for this width curve; "free" always is."""
    modes = ["free"]
    if len(widths) < 3:
        return modes
    med = float(np.median(widths))
    if med <= 0:
        return modes
    p10, p90 = np.percentile(widths, [10, 90])
    if (p90 - p10) / med < CONSTANT_SPREAD:
        modes.append("constant")
    x = np.arange(len(widths), dtype=float)
    resid = widths - np.polyval(np.polyfit(x, widths, 1), x)
    if np.sqrt(np.mean(resid**2)) / med < LINEAR_RMS:
        modes.append("linear")
    return modes


def round_candidates(mask, edges, edge_dist):
    pts = mask_points(mask)
    out = []
    for d in principal_directions(pts):
        sec = straight_section(pts, d)
        rims = [(end, fit_rim(sec, end, edges, edge_dist)) for end in (0, 1)]
        rims = [(end, rim) for end, rim in rims if rim is not None]
        if not rims:
            continue
        end, rim = max(rims, key=lambda e: e[1].coverage)
        sign = 1.0 if end == 0 else -1.0
        # Far end: the same openness (b / a) as the profile, on its own width.
        far_tip = sec.t_max if end == 0 else sec.t_min
        ratio = rim.b / rim.a
        t_far = far_tip
        for _ in range(3):
            t_far = far_tip - sign * ratio * 0.5 * float(sec.width(t_far))
        t_near = float(rim.center @ sec.d)
        if sign * (t_far - t_near) < 2 * STEP:
            continue
        widths = sec.width(np.arange(t_near, t_far, sign * STEP))
        minor = perp(rim.major)
        if minor @ (sign * sec.d) < 0:
            minor = -minor
        s1, s2 = rim.center + rim.a * rim.major, rim.center - rim.a * rim.major
        s3 = rim.center + rim.b * minor
        axis = [tuple(rim.center), tuple(sec.point(t_far))]
        for mode in size_modes(widths):
            out.append(Candidate("circle", tuple(s1), tuple(s2), tuple(s3), axis, True, mode))
    return out


# --- box parts ----------------------------------------------------------------


def box_outline(mask):
    """Six corners of a box's outline (a hexagon with parallel opposite
    sides), refined to the region's boundary, or None."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    finer = approx = None
    for frac in np.linspace(0.005, 0.06, 23):
        approx = cv2.approxPolyDP(hull, frac * perimeter, True).reshape(-1, 2).astype(float)
        if len(approx) <= 6:
            break
        finer = approx
    # The simplification can keep a corner of a small notch and lose a real
    # one, or jump from seven corners to five; dropping the least important
    # corners of the finer outline is tried as well.
    tries = [p for p in (approx, finer) if p is not None and len(p) >= 6]
    hexagons = [box_corners(drop_corners(p, 6), contour) for p in tries]
    hexagons = [h for h in hexagons if h is not None]
    if not hexagons:
        return None
    return max(hexagons, key=lambda h: cv2.contourArea(h.astype(np.float32)))


def box_corners(poly, contour):
    """The six corners refined to the boundary, or None when opposite sides
    are not parallel."""
    corners = refine_corners(poly, contour.astype(float))
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 3.0:
        return None
    for i in range(3):
        if -(sides[i] @ sides[i + 3]) / (lengths[i] * lengths[i + 3]) < np.cos(np.radians(BOX_PARALLEL)):
            return None
    return corners


def drop_corners(poly, n):
    """The polygon with corners removed, the one cutting off the smallest
    triangle first, until n remain."""
    poly = list(poly)
    while len(poly) > n:
        cut = []
        for i in range(len(poly)):
            a, b = poly[i - 1] - poly[i], poly[(i + 1) % len(poly)] - poly[i]
            cut.append(abs(a[0] * b[1] - a[1] * b[0]))
        del poly[int(np.argmin(cut))]
    return np.array(poly)


def refine_corners(corners, contour, near=2.5, max_move=8.0):
    """Corners as intersections of lines fitted to the boundary along each side."""
    lines = []
    for i in range(len(corners)):
        p, q = corners[i], corners[(i + 1) % len(corners)]
        length = np.linalg.norm(q - p)
        u = (q - p) / max(length, 1e-9)
        rel = contour - p
        along, across = rel @ u, rel @ perp(u)
        on_side = (np.abs(across) < near) & (along > 0.15 * length) & (along < 0.85 * length)
        if on_side.sum() >= 5:
            vx, vy, x0, y0 = cv2.fitLine(contour[on_side].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        else:
            lines.append((p, u))
    out = corners.copy()
    for i in range(len(corners)):
        (p1, u1), (p2, u2) = lines[i - 1], lines[i]
        m = np.column_stack([u1, -u2])
        if abs(np.linalg.det(m)) < 1e-6:
            continue
        s, _ = np.linalg.solve(m, p2 - p1)
        x = p1 + s * u1
        if np.linalg.norm(x - corners[i]) < max_move:
            out[i] = x
    return out


def line_contrast(p, q, edge_map, n=20, reach=1.5):
    """Mean brightness change across the segment p-q (Sobel units). Face
    boundaries of a box are often too soft for the edge detector but
    still show as a step in brightness."""
    u = normalize(q - p)
    normal = perp(u)
    t = np.linspace(0.15, 0.85, n)[:, None, None]
    offsets = np.arange(-reach, reach + 1e-9, 0.5)[None, :, None]
    pts = p + t * (q - p) + offsets * normal
    x = np.clip(np.rint(pts[..., 0]).astype(int), 0, edge_map.w - 1)
    y = np.clip(np.rint(pts[..., 1]).astype(int), 0, edge_map.h - 1)
    across = np.abs(edge_map.gx[y, x] * normal[0] + edge_map.gy[y, x] * normal[1])
    return float(across.max(axis=1).mean())


def box_candidates(mask, edge_map):
    corners = box_outline(mask)
    if corners is None:
        return []
    sides = np.roll(corners, -1, axis=0) - corners
    v = lambda i: corners[i % 6]  # noqa: E731
    # Side edges: the most upright of the three directions (objects stand up).
    k = max(range(3), key=lambda i: abs(normalize(sides[i + 3] - sides[i])[1]))
    along = 0.5 * (sides[k + 3] - sides[k])  # from the first end face to the second
    faces = [((v(k + 1), v(k + 2), v(k + 3)), along), ((v(k + 4), v(k + 5), v(k)), -along)]

    def contrast(face):
        a, b, c = face[0]
        d = a + c - b  # the corner the outline does not show
        return line_contrast(d, a, edge_map) + line_contrast(d, c, edge_map)

    # The visible end face has real edges running to its inner corner. When
    # neither face shows them, take the upper one: photos of objects are
    # usually taken from a little above.
    strength = [contrast(f) for f in faces]
    if max(strength) >= FACE_CONTRAST * min(strength) + 1.0:
        (a, b, c), along = faces[int(np.argmax(strength))]
    else:
        (a, b, c), along = min(faces, key=lambda f: (f[0][0][1] + f[0][2][1]))
    mid = 0.5 * (a + c)
    axis = [tuple(mid), tuple(mid + along)]
    # A box is the same size all along its axis.
    return [Candidate("rect", tuple(a), tuple(b), tuple(c), axis, True, mode) for mode in ("constant", "free")]


# --- curved parts -------------------------------------------------------------


def zhang_suen(mask):
    """Skeleton of a binary region (Zhang-Suen thinning), True on the axis."""
    img = np.pad(np.asarray(mask, np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1))
                + ((p4 == 0) & (p5 == 1))
                + ((p5 == 0) & (p6 == 1))
                + ((p6 == 0) & (p7 == 1))
                + ((p7 == 0) & (p8 == 1))
                + ((p8 == 0) & (p9 == 1))
                + ((p9 == 0) & (p2 == 1))
            )
            if step == 0:
                kill = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
                kill &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                kill = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
                kill &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if kill.any():
                center[kill] = 0
                changed = True
    return img[1:-1, 1:-1] > 0


def skeleton_path(skel):
    """Longest path through an 8-connected skeleton, as (x, y) points."""
    ys, xs = np.nonzero(skel)
    if len(xs) < 2:
        return None
    pixels = set(zip(xs.tolist(), ys.tolist()))

    def nbrs(p):
        x, y = p
        found = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                q = (x + dx, y + dy)
                if q in pixels:
                    found.append(q)
        return found

    def farthest(src):
        prev = {src: None}
        order = [src]
        for p in order:
            for q in nbrs(p):
                if q not in prev:
                    prev[q] = p
                    order.append(q)
        return order[-1], prev

    ends = [p for p in pixels if len(nbrs(p)) == 1]
    start = ends[0] if ends else next(iter(pixels))
    far, _ = farthest(start)
    other, prev = farthest(far)
    path = []
    node = other
    while node is not None:
        path.append(node)
        node = prev[node]
    return np.array(path, float)


def _tip_radius(tip, dt):
    h, w = dt.shape
    x, y = int(round(tip[0])), int(round(tip[1]))
    if 0 <= x < w and 0 <= y < h and dt[y, x] >= 1.5:
        return float(dt[y, x])
    return float(dt.max()) if dt.size else 0.0


def _tip_joins(tip, others, radius):
    """A skeleton tip is a join when it sits within about one radius of another part.

    Thinning stops near the middle of a tube end, so the tip itself is
    often a radius short of the part it meets.
    """
    if not others:
        return False
    reach = int(np.ceil(radius + JOIN_REACH))
    x, y = int(round(tip[0])), int(round(tip[1]))
    for mask in others:
        h, w = mask.shape
        y0, y1 = max(0, y - reach), min(h, y + reach + 1)
        x0, x1 = max(0, x - reach), min(w, x + reach + 1)
        if y0 < y1 and x0 < x1 and mask[y0:y1, x0:x1].any():
            return True
    return False


def _extend_tip(path, mask, others, at_start, radius):
    """Carry a skeleton end out to the rim of the region, or to the part it joins.

    The medial axis ends about one radius before a tube's tip, which would
    otherwise leave a gap between a handle and the body.
    """
    tip = np.asarray(path[0] if at_start else path[-1], float)
    inward_pt = path[min(4, len(path) - 1)] if at_start else path[max(0, len(path) - 5)]
    inward = np.asarray(inward_pt, float) - tip
    if np.linalg.norm(inward) < 1e-6:
        return tip
    outward = -normalize(inward)
    h, w = mask.shape
    last = tip.copy()
    limit = int(np.ceil(radius * 2.5 + JOIN_REACH))
    gap = 0
    # A join may sit a few pixels past the child's own mask, where the
    # parent covers the contact. Keep walking across that gap.
    max_gap = int(np.ceil(radius + JOIN_REACH))
    for step in range(1, limit + 1):
        point = tip + outward * step
        x, y = int(round(point[0])), int(round(point[1]))
        if not (0 <= x < w and 0 <= y < h):
            break
        if others and any(other[y, x] for other in others):
            return point
        if mask[y, x]:
            last = point
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return last


def seat_on_parent(tip, neighbor, parent_mask, radius):
    """Move a join end onto the parent, then a little into it so the sweeps meet.

    Returns None when this end is not close enough to the parent to be a join.
    """
    tip = np.asarray(tip, float)
    parent = np.asarray(parent_mask, bool)
    h, w = parent.shape
    reach = float(radius) + 8.0
    dist = cv2.distanceTransform((~parent).astype(np.uint8), cv2.DIST_L2, 5)
    x, y = int(round(tip[0])), int(round(tip[1]))
    if not (0 <= x < w and 0 <= y < h) or float(dist[y, x]) > reach:
        # The tip may still be short: walk toward the parent before giving up.
        if not (0 <= x < w and 0 <= y < h):
            return None
    # Outward continues past the tip, away from the rest of the axis.
    outward = tip - np.asarray(neighbor, float)
    if np.linalg.norm(outward) < 1e-6:
        return None
    outward = normalize(outward)
    limit = int(np.ceil(reach + radius))
    hit = None
    for step in range(0, limit + 1):
        point = tip + outward * step
        px, py = int(round(point[0])), int(round(point[1]))
        if not (0 <= px < w and 0 <= py < h):
            break
        if parent[py, px]:
            hit = point
            break
    if hit is None:
        if float(dist[y, x]) > reach:
            return None
        # Closest parent pixel, when the tangent missed the contact.
        ys, xs = np.nonzero(parent)
        if len(xs) == 0:
            return None
        k = int(np.argmin((xs - tip[0]) ** 2 + (ys - tip[1]) ** 2))
        hit = np.array([float(xs[k]), float(ys[k])])
        outward = normalize(hit - tip) if np.linalg.norm(hit - tip) > 1e-6 else outward
    # Step into the parent so the tube overlaps it instead of stopping on the rim.
    inset = min(4.0, max(2.0, 0.35 * float(radius)))
    seated = hit.copy()
    for step in range(1, int(np.ceil(inset)) + 1):
        point = hit + outward * step
        px, py = int(round(point[0])), int(round(point[1]))
        if not (0 <= px < w and 0 <= py < h) or not parent[py, px]:
            break
        seated = point
    return seated


def curved_candidates(mask, others=None):
    """Round candidates whose axis follows the region's skeleton.

    A straight skeleton is left to `round_candidates`. The profile starts
    at a tip that touches another part, when there is one.
    """
    path = skeleton_path(zhang_suen(mask))
    if path is None or len(path) < 4:
        return []
    path = resample_polyline(smooth_polyline(path, 2.0), 4.0)
    path = smooth_polyline(path, 2.0)
    if len(path) < 4 or total_turning(path) <= np.radians(CURVE_TURN):
        return []
    dt = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    start_r = _tip_radius(path[0], dt)
    end_r = _tip_radius(path[-1], dt)
    start_join = _tip_joins(path[0], others, start_r)
    end_join = _tip_joins(path[-1], others, end_r)
    path = path.copy()
    path[0] = _extend_tip(path, mask, others, True, start_r)
    path[-1] = _extend_tip(path, mask, others, False, end_r)
    if end_join and not start_join:
        path = path[::-1]
        start_r, end_r = end_r, start_r
    tip = path[0]
    inward = path[min(3, len(path) - 1)] - tip
    if np.linalg.norm(inward) < 1e-6:
        return []
    tangent = normalize(inward)
    across = perp(tangent)
    h, w = mask.shape
    radius = start_r if start_r >= 1.5 else float(dt[mask].max()) if mask.any() else 0.0
    if radius < 1.5:
        return []
    s1 = tip + radius * across
    s2 = tip - radius * across
    s3 = tip + PROFILE_ALONG * radius * tangent
    widths = []
    for px, py in path[::5]:
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            widths.append(2.0 * float(dt[iy, ix]))
    axis = [tuple(p) for p in path]
    out = []
    for mode in size_modes(widths or [2.0 * radius]):
        out.append(Candidate(
            "circle", tuple(s1), tuple(s2), tuple(s3), axis,
            straight_axis=False, radius_mode=mode, flat_curves=True,
        ))
    return out
