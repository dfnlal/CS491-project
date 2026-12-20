"""The base of a swept part, drawn on a photo in one of four ways (no Qt in here).

  - "circle":   the two ends of a diameter, then any other point of the edge
  - "corners":  three or more corners, clicked in order
  - "freehand": the outline drawn with the mouse held down
  - automatic:  a click on the shape; `guess_shape` finds its outline from the
    pixels and returns it as one of the three above, so it is stored the same

A base is {"tool": one of these, "points": pixels of the photo, ...}.
"""

import cv2
import numpy as np

from .freeform import distance_to_outline, is_simple, polygon_area
from .geometry import normalize, perp, resample_polyline

TOOLS = ("circle", "corners", "freehand")
CIRCLE_POINTS = 48
ROUND = 0.1  # an ellipse this close to a circle was meant as one
FREEHAND_DETAIL = 0.008  # of the drawing's size; what is smaller is the hand shaking


def ellipse(points):
    """(center, unit direction of the clicked diameter, half of it, half of the other one)."""
    p1, p2, p3 = (np.asarray(p, dtype=float) for p in points)
    center, a = 0.5 * (p1 + p2), 0.5 * float(np.linalg.norm(p2 - p1))
    if a < 2.0:
        raise ValueError("The circle is too small. Click the two ends of its diameter first.")
    u = normalize(p2 - p1)
    x, y = (p3 - center) @ u / a, abs((p3 - center) @ perp(u))
    b = float(y / np.sqrt(1.0 - min(abs(x), 0.9) ** 2))  # the ellipse goes through the third point
    if b < 0.02 * a:
        raise ValueError("The third point must be on the circle's edge, away from the first two.")
    if abs(b / a - 1.0) < ROUND:
        a = b = 0.5 * (a + b)
    return center, u, a, b


def ellipse_outline(points):
    center, u, a, b = ellipse(points)
    phi = np.linspace(0.0, 2.0 * np.pi, CIRCLE_POINTS, endpoint=False)[:, None]
    return center + a * np.cos(phi) * u + b * np.sin(phi) * perp(u)


def freehand_points(stroke):
    """Corners of a hand-drawn closed outline, without the trembling of the hand."""
    stroke = np.asarray(stroke, dtype=float).reshape(-1, 2)
    size = float(np.ptp(stroke, axis=0).max()) if len(stroke) else 0.0
    if size < 5.0:
        raise ValueError("The drawn outline is too small. Keep the mouse button down while drawing around the shape.")
    closed = resample_polyline(np.vstack([stroke, stroke[:1]]), size / 100)[:-1]
    smooth = cv2.GaussianBlur(np.pad(closed, ((8, 8), (0, 0)), mode="wrap"), (1, 0), 1.0, sigmaY=1.5)[8:-8]
    out = cv2.approxPolyDP(smooth.astype(np.float32), FREEHAND_DETAIL * size, True).reshape(-1, 2).astype(float)
    return check_outline(out)


def check_outline(points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("The outline is damaged.")
    if len(points):
        points = points[np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 0.5]
    if len(points) < 3:
        raise ValueError("The base needs at least 3 corners.")
    if not is_simple(points):
        raise ValueError("The outline of the base crosses itself.")
    if abs(polygon_area(points)) < 20.0:
        raise ValueError("The base is too small.")
    return points


def base_outline(base):
    """(outline in pixels, whether its corners are sharp)."""
    if base.get("tool") not in TOOLS:
        raise ValueError("The base of this part is damaged.")
    if base["tool"] == "circle":
        if len(base["points"]) != 3:
            raise ValueError("A circle needs 3 points.")
        return ellipse_outline(base["points"]), False
    return check_outline(base["points"]), base["tool"] == "corners"


# --- automatic selection ---------------------------------------------------

ANGLES, STEPS = 120, 160
REGIONS = (8, 12, 18, 26, 36)  # color differences (CIELAB) tried when growing a region
FAINT = 3.5  # and one weaker than this is none
STRONG = 8.0  # an edge stronger than this counts no more, so that a shape with edges all around wins


def _edges(image):
    """Color change across and along x and y, smoothed."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    gx, gy = cv2.Sobel(lab, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(lab, cv2.CV_32F, 0, 1, scale=0.125)
    best = np.argmax((gx ** 2 + gy ** 2), axis=-1)[..., None]
    return np.take_along_axis(gx, best, -1)[..., 0], np.take_along_axis(gy, best, -1)[..., 0]


def _ring(gx, gy, center, r_min, r_max):
    """Closed line around `center` that follows the strongest edges facing it
    (shortest path in polar coordinates). None if it leaves the photo."""
    phi = np.linspace(0.0, 2.0 * np.pi, ANGLES, endpoint=False)
    d = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    r = np.linspace(r_min, r_max, STEPS)
    at = (center + r[:, None, None] * d).astype(np.float32)  # (steps, angles, 2)
    strength = np.abs(cv2.remap(gx, at, None, cv2.INTER_LINEAR) * d[:, 0] + cv2.remap(gy, at, None, cv2.INTER_LINEAR) * d[:, 1])
    cost = -np.minimum(strength, STRONG)
    move = max(int(np.ceil(0.12 * STEPS * 2 * np.pi / ANGLES * r_max / (r_max - r_min))), 2)
    bend = 0.6 * np.abs(np.arange(-move, move + 1))

    def path(pinned):
        total, back = np.full(STEPS, np.inf), []
        total[pinned] = cost[pinned, 0]
        for j in range(1, ANGLES + 1):
            wide = np.pad(total, move, constant_values=np.inf)
            options = np.lib.stride_tricks.sliding_window_view(wide, 2 * move + 1) + bend
            k = np.argmin(options, axis=1)
            total = options[np.arange(STEPS), k] + cost[:, j % ANGLES]
            back.append(np.arange(STEPS) + k - move)
        i, out = pinned, []
        for b in back[::-1]:
            i = int(np.clip(b[i], 0, STEPS - 1))
            out.append(i)
        return total[pinned], np.array(out[::-1])

    starts = np.argsort(cost[:, 0])[:12]
    _, line = min((path(int(s)) for s in starts), key=lambda p: p[0])
    return center + r[line][:, None] * d


def _support(gx, gy, outline):
    """Mean strength of the edge along an outline; lower when parts of it have none."""
    closed = resample_polyline(np.vstack([outline, outline[:1]]), 2.0)
    n = perp(normalize(np.roll(closed, -2, axis=0) - closed))[:-2]
    at = closed[1:-1]
    best = np.zeros(len(at))
    for offset in (-1.5, 0.0, 1.5):
        p = (at + offset * n).astype(np.float32)[None]
        g = np.abs(cv2.remap(gx, p, None, cv2.INTER_LINEAR)[0] * n[:, 0] + cv2.remap(gy, p, None, cv2.INTER_LINEAR)[0] * n[:, 1])
        best = np.maximum(best, g)
    strong = np.minimum(best, STRONG)
    return float(strong.mean() * (best > FAINT).mean() ** 2)


def _circles(gx, gy, seed, r_min, r_max):
    """Circles around the click with the strongest edge along them, at most one per size."""
    phi = np.linspace(0.0, 2.0 * np.pi, CIRCLE_POINTS, endpoint=False)
    d = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    grid = np.stack(np.meshgrid(*[np.linspace(-0.84, 0.84, 25)] * 2), axis=-1).reshape(-1, 2)
    grid = grid[np.linalg.norm(grid, axis=1) <= 0.85]

    def score(centers, r, ratio=1.0):
        at = (centers[:, None] + r * d * [1.0, ratio]).astype(np.float32)
        g = np.abs(cv2.remap(gx, at, None, cv2.INTER_LINEAR) * d[:, 0] + cv2.remap(gy, at, None, cv2.INTER_LINEAR) * d[:, 1])
        return np.minimum(g, STRONG).mean(axis=1) * (g > FAINT).mean(axis=1) ** 2

    found, r = [], r_min
    while r < r_max:
        s = score(seed + grid * r, r)
        found.append((float(s.max()), seed + grid[int(np.argmax(s))] * r, r, 1.0))
        r *= 1.06
    peaks = []
    for f in sorted(found, key=lambda f: -f[0]):
        if all(abs(np.log(f[2] / p[2])) > 0.2 or np.linalg.norm(f[1] - p[1]) > 0.4 * p[2] for p in peaks):
            peaks.append(f)
    out = []
    for _, c, r, ratio in peaks[:10]:
        step = 0.1
        while step > 0.004:  # to the exact place and size
            tries = [(c, r, ratio)] + [(c + r * step * np.array(m), r, ratio) for m in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            tries += [(c, r * (1 + k * step), ratio) for k in (-0.6, 0.6)] + [(c, r, ratio * (1 + k * step)) for k in (-0.6, 0.6)]
            values = [float(score(np.array([t[0]]), *t[1:])[0]) for t in tries]
            best = int(np.argmax(values))
            if best == 0:
                step *= 0.5
            c, r, ratio = tries[best]
        out.append(c + r * d * [1.0, ratio])
    return out


def _regions(image, seed):
    """Outlines of the areas around the click that have about its color. Narrow
    arms, where the color leaks into something else, are also cut off."""
    lab = cv2.cvtColor(cv2.medianBlur(image, 5), cv2.COLOR_BGR2LAB)
    x, y = (int(v) for v in seed)
    out = []
    for tolerance in REGIONS:
        mask = np.zeros((image.shape[0] + 2, image.shape[1] + 2), np.uint8)
        cv2.floodFill(lab.copy(), mask, (x, y), 0, (tolerance,) * 3, (tolerance,) * 3,
                      4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
        region = cv2.morphologyEx(mask[1:-1, 1:-1], cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        outer, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        region = cv2.drawContours(np.zeros_like(region), outer, -1, 1, -1)  # without holes
        wide = cv2.distanceTransform(region, cv2.DIST_C, 3)
        near = wide[max(y - 15, 0): y + 16, max(x - 15, 0): x + 16].max()
        for k in sorted({1, int(0.4 * near), int(0.7 * near)} - {0}):
            # Opening with a square of side 2k+1; by distances, as a large square takes seconds.
            core = (wide > k).astype(np.uint8)
            opened = (cv2.distanceTransform(1 - core, cv2.DIST_C, 3) <= k).astype(np.uint8) if core.any() else core
            contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            out += [c.reshape(-1, 2).astype(float) for c in contours
                    if cv2.pointPolygonTest(c, (float(x), float(y)), True) >= -5]
    return out


def tidy(outline):
    """The simplest base that fits an outline: a circle, a few corners, or freehand."""
    size = float(np.ptp(outline, axis=0).max())
    contour = outline.astype(np.float32)
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(contour)
    if min(d1, d2) > 0.05 * max(d1, d2):
        u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        points = [np.array([cx, cy]) - 0.5 * d1 * u, np.array([cx, cy]) + 0.5 * d1 * u, np.array([cx, cy]) + 0.5 * d2 * perp(u)]
        if np.mean(distance_to_outline(outline, ellipse_outline(points))) < 0.012 * size:
            return {"tool": "circle", "points": [p.tolist() for p in points]}
    for detail in (0.05, 0.035, 0.025):
        corners = cv2.approxPolyDP(contour, detail * size, True).reshape(-1, 2).astype(float)
        if 3 <= len(corners) <= 8 and is_simple(corners) and np.mean(distance_to_outline(outline, corners)) < 0.012 * size:
            return {"tool": "corners", "points": _sharpen(outline, corners).tolist()}
    return {"tool": "freehand", "points": freehand_points(outline).tolist()}


def _sharpen(outline, corners):
    """Corners where the straight sides between them meet. Found outlines are round there."""
    lines = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        d, along = normalize(b - a), (outline - a) @ normalize(b - a)
        length = np.linalg.norm(b - a)
        on = outline[(along > 0.15 * length) & (along < 0.85 * length) & (np.abs((outline - a) @ perp(d)) < 0.08 * length + 3)]
        if len(on) < 4:
            return corners
        middle = on.mean(axis=0)
        lines.append((middle, np.linalg.svd(on - middle, full_matrices=False)[2][0]))
    out = []
    for (p, d), (q, e), old in zip([lines[-1], *lines[:-1]], lines, corners):
        cross = d[0] * e[1] - d[1] * e[0]
        if abs(cross) < 0.1:
            return corners
        s = ((q - p)[0] * e[1] - (q - p)[1] * e[0]) / cross
        out.append(p + s * d)
    out = np.array(out)
    moved = np.linalg.norm(out - corners, axis=1).max()
    return out if moved < 0.15 * np.ptp(corners, axis=0).max() and is_simple(out) else corners


def guess_shape(image, click, smallest=6.0):
    """Shapes around a click, the most likely one first: [base, ...].

    Two ways of looking are combined: areas of the clicked color, and closed
    lines of strong edges around the click, which also work when the surface
    is shiny or has a pattern. Returns an empty list if there is nothing.
    """
    h, w = image.shape[:2]
    click = np.asarray(click, dtype=float)
    if not (0 <= click[0] < w and 0 <= click[1] < h):
        return []
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    seed = np.clip(click * scale, 0, np.array(small.shape[1::-1]) - 1)
    gx, gy = _edges(small)
    reach = float(np.linalg.norm(small.shape[:2]))
    radius = max(smallest * scale, 4.0)
    found = _regions(small, seed) + _circles(gx, gy, seed, radius, 0.4 * min(small.shape[:2]))
    while radius < 0.45 * reach:
        center = seed
        for _ in range(3):  # the click is seldom in the middle
            line = _ring(gx, gy, center, radius, 2.2 * radius)
            moved = line.mean(axis=0)
            away = cv2.pointPolygonTest(line.astype(np.float32), tuple(map(float, seed)), False) < 0
            if away or np.linalg.norm(moved - center) < 1:
                break
            center = moved
        found.append(line)
        radius *= 1.5
    inside = np.array(small.shape[1::-1]) - 3

    def rate(outlines):
        out = []
        for outline in outlines:
            size = np.ptp(outline, axis=0)
            if (size.min() < 2 * smallest * scale or len(outline) < 8 or (outline < 2).any() or (outline > inside).any()
                    or cv2.pointPolygonTest(outline.astype(np.float32), tuple(map(float, seed)), True) < -3):
                continue
            try:
                base = tidy(outline)
                clean = base_outline(base)[0]
            except (ValueError, cv2.error):
                continue
            # A simple shape is more likely meant than a ragged one with the same edges,
            simple = {"circle": 1.25, "corners": 1.15 if len(base["points"]) == 4 else 1.0, "freehand": 0.8}[base["tool"]]
            bigger = float(size.max()) ** 0.12  # and the whole dial rather than a speck on it.
            out.append((_support(gx, gy, clean) * simple * bigger, clean, base))
        return out

    scored = rate(found)
    if scored:  # what lies around the best one may have been meant too, but is never the first guess
        top, best, _ = max(scored, key=lambda s: s[0])
        around = []
        for side in (np.argmin(best[:, 0]), np.argmax(best[:, 0])):
            beside = best[side] + 8 * normalize(best[side] - best.mean(axis=0))
            if (beside > 2).all() and (beside < inside).all():
                around += rate(_regions(small, beside))
        scored += [(min(score, top) * 0.6, clean, base) for score, clean, base in around]
    scored.sort(key=lambda s: -s[0])
    out, kept = [], []
    for score, clean, base in scored:  # leave out near copies of a better one
        area, middle = abs(polygon_area(clean)), clean.mean(axis=0)
        if score < 0.25 * scored[0][0]:
            break
        if any(abs(area / a - 1.0) < 0.12 and np.linalg.norm(middle - m) < 0.1 * np.sqrt(a) for a, m in kept):
            continue
        kept.append((area, middle))
        out.append({**base, "points": [[float(x) / scale for x in p] for p in base["points"]]})
    return out
