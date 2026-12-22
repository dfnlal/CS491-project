"""Where the part that is being drawn ends in the photo. No Qt in here.

On a plain background the outline of the object is known from the start (see
silhouette.py). In front of a table, or with a pattern on the object, the edges
alone do not tell which of them is the side of the part. The strokes do: what
lies along the axis is the part, and what lies far from it is not.

With the object selection model installed, points on the axis are its clicks.
Without it, GrabCut (Rother et al. 2004) learns the colors along the axis and
those far from it, and cuts between them.
"""

import cv2
import numpy as np

SIZE = 320  # the longer side of the area that is cut, in pixels; more is slower and not better
CORE, LIKELY = 0.5, 1.0  # shares of the profile's half width around the axis: surely and probably the part
REACHES = (2.0, 3.2, 5.0)  # how far from the axis the part may reach, in half widths; more only if needed
MIN_ON_AXIS = 0.7  # share of the axis that has to lie on what was found
MIN_WIDTH = 0.6  # and how wide that has to be near the profile, compared with the profile
CLICKS = 5


def find_part(image, ends, axis, segmenter=None):
    """Mask of the part that is being drawn, or None if it does not stand out.

    ends: the two sides of the profile in the photo; axis: the stroke so far;
    segmenter: the object selection model, if it is installed."""
    ends, axis = np.asarray(ends, float).reshape(2, 2), np.asarray(axis, float).reshape(-1, 2)
    half = 0.5 * float(np.linalg.norm(ends[1] - ends[0]))
    if half < 2 or image.ndim != 3 or len(axis) < 2 or np.ptp(axis, axis=0).max() < 2:
        return None
    axis = _shortened(axis - axis[0] + ends.mean(axis=0), 0.0)  # the sweep starts in the middle of the profile
    if segmenter is not None:
        clicks = [p for p in axis[np.linspace(0, 0.92 * (len(axis) - 1), CLICKS).astype(int)] if _inside(image, p)]
        mask = segmenter.segment(image, clicks, [1] * len(clicks)) if clicks else None
        if mask is not None and _fits(mask, axis, half):
            return mask
    return _cut_out(image, axis, half)


def _inside(image, p):
    return 0 <= round(p[0]) < image.shape[1] and 0 <= round(p[1]) < image.shape[0]


def _fits(mask, axis, half):
    """Does the mask follow the strokes, or is it a detail on the part, or something else?"""
    on = np.array([_inside(mask, p) and mask[round(p[1]), round(p[0])] for p in axis])
    if on.mean() < MIN_ON_AXIS:
        return False
    widths = []
    for i in range(0, max(len(axis) // 4, 1), 3):
        d = axis[min(i + 3, len(axis) - 1)] - axis[max(i - 3, 0)]
        side = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        steps = np.arange(0.0, half, max(half / 20, 0.5))
        for sign in (1, -1):  # how far the part goes on without a gap
            hit = [_inside(mask, p) and mask[round(p[1]), round(p[0])] for p in axis[i] + sign * steps[:, None] * side]
            widths.append(1.0 if all(hit) else hit.index(False) / len(steps))
    return float(np.median(widths)) >= MIN_WIDTH


def _cut_out(image, axis, half):
    for reach in REACHES:
        found = _cut(image, axis, half, reach)
        if found is None:
            return None
        mask, full = found
        if not full:
            return mask if _fits(mask, axis, half) else None
    return None


def _cut(image, axis, half, reach):
    """(mask, True if the part fills all of the area it was looked for in)."""
    h, w = image.shape[:2]
    margin = (reach + 1.0) * half + 4
    x0, y0 = np.clip(np.floor(axis.min(axis=0) - margin), 0, (w, h)).astype(int)
    x1, y1 = np.clip(np.ceil(axis.max(axis=0) + margin), 0, (w, h)).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    f = min(SIZE / max(x1 - x0, y1 - y0), 1.0)
    area = cv2.resize(image[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    line, inner = ([np.rint((p - (x0, y0)) * f).astype(np.int32)] for p in (axis, _shortened(axis, CORE * half)))
    labels = np.full(area.shape[:2], cv2.GC_BGD, np.uint8)
    for path, share, label in ((line, reach, cv2.GC_PR_BGD), (inner, LIKELY, cv2.GC_PR_FGD), (inner, CORE, cv2.GC_FGD)):
        cv2.polylines(labels, path, False, int(label), max(int(2 * share * half * f), 1))
    far = (labels == cv2.GC_BGD).astype(np.uint8)
    if not far.any():
        return None  # nothing is left that is surely background
    rim = (far == 0) & (cv2.dilate(far, np.ones((5, 5), np.uint8)) > 0)
    cv2.setRNGSeed(0)  # the same strokes always give the same part
    cv2.grabCut(area, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    part = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
    _, pieces = cv2.connectedComponents(part)
    core = np.zeros_like(part)
    cv2.polylines(core, inner, False, 1, 1)
    names, counts = np.unique(pieces[(core > 0) & (part > 0)], return_counts=True)
    if not len(names):
        return None
    part = (pieces == names[np.argmax(counts)]).astype(np.uint8)
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = cv2.resize(part * 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 127
    return mask, bool(rim.any() and part[rim].mean() > 0.1)


def _shortened(axis, by, n=60):
    """The axis in even steps, without its ends: thick lines have round ends, which reach beyond them."""
    along = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1)))
    by = min(by, 0.4 * along[-1])
    at = np.linspace(by, along[-1] - by, n)
    return np.stack([np.interp(at, along, axis[:, k]) for k in range(2)], axis=1)
