"""How well a built part matches its image region (pipeline step D, ranking).

A candidate part is drawn back into the image (its projected outline) and
compared with the region it should cover. Pixels that belong to other
parts in front of it are not counted against it, because the part may
continue behind them.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import project

KERNEL = np.ones((3, 3), np.uint8)
SIZE_RANK = {"constant": 0, "linear": 1, "free": 2}


@dataclass
class ScoreWeights:
    """score = iou - boundary * b - support * (1 - s) - complexity * c.

    Starting values tuned on the synthetic scenes; WP7 tunes them on photos.
    """

    boundary: float = 0.5  # mean outline distance, as a share of the part's width
    support: float = 0.05  # share of slices whose rays found no photo edge
    explained: float = 0.1  # share of edges inside the region the part does not account for
    complexity: float = 0.03  # 0 for a straight, constant-size part, 1 for curved and free
    review_margin: float = 0.03  # a runner-up of another shape this close needs a look
    min_iou: float = 0.6  # below this, nothing fits: the part is unresolved
    score_slack: float = 0.005  # scores this close: keep the higher IoU


def rasterize(result, shape):
    """Image region covered by a built part: the hull of every pair of
    neighboring slice outlines (exact for convex profiles)."""
    h, w = shape[:2]
    out = np.zeros((h, w), np.uint8)
    rings = project(result.rings())
    if len(rings) == 1:
        rings = np.concatenate([rings, rings])
    for a, b in zip(rings[:-1], rings[1:]):
        hull = cv2.convexHull(np.concatenate([a, b]).astype(np.float32))
        cv2.fillConvexPoly(out, np.round(hull * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    return out > 0


def outline(mask):
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, KERNEL)) > 0


def distance_to(pixels):
    """Distance of every pixel to the nearest True pixel of `pixels`."""
    if not pixels.any():
        return np.full(pixels.shape, np.inf, np.float32)
    return cv2.distanceTransform((~pixels).astype(np.uint8), cv2.DIST_L2, 5)


def part_width(mask):
    """Width of a region: the diameter of the largest circle inside it."""
    inside = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)
    return max(2.0 * float(inside.max()), 1.0)


def complexity(straight, radius_mode):
    """0 for the simplest shape (straight axis, constant size) up to 1."""
    return ((0 if straight else 2) + SIZE_RANK.get(radius_mode, 2)) / 4.0


def part_lines(result, shape):
    """Lines a built part shows inside its outline: the rims of both ends
    and, for a box, its corner edges along the axis."""
    h, w = shape[:2]
    out = np.zeros((h, w), np.uint8)
    rings = project(result.rings())
    tracks = [rings[0], rings[-1]]
    if result.kind == "rect":
        tracks += [rings[:, k] for k in range(rings.shape[1])]
    for i, line in enumerate(tracks):
        closed = i < 2
        cv2.polylines(out, [np.round(line * 16).astype(np.int32)], closed, 1, 1, cv2.LINE_8, 4)
    return out > 0


def explained_share(result, inner_edges, tol=2.5):
    """Share of the edges inside a region that lie on the part's own lines.

    A can seen from above shows the rim of its top inside its outline; a
    reading of the same outline as a barrel lying on its side does not
    account for that edge, even when its outline fits as well.
    """
    if not inner_edges.any():
        return 1.0
    return float((distance_to(part_lines(result, inner_edges.shape))[inner_edges] <= tol).mean())


def inner_edges(edges, mask, exclude=None, margin=3):
    """Edge pixels inside the region, away from its outline and from parts in front."""
    size = 2 * margin + 1
    inside = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    if exclude is not None:
        inside &= ~(cv2.dilate(exclude.astype(np.uint8), np.ones((size, size), np.uint8)) > 0)
    return edges & inside


def metrics(result, mask, exclude=None, straight=True, radius_mode="free", inner=None):
    """IoU, outline distance (share of width), edge support, explained
    inner edges (see `inner_edges`) and complexity."""
    mask = mask.astype(bool)
    exclude = np.zeros_like(mask) if exclude is None else exclude.astype(bool) & ~mask
    pred = rasterize(result, mask.shape)
    inter = int((pred & mask).sum())
    false_pos = int((pred & ~mask & ~exclude).sum())
    iou = inter / max(int(mask.sum()) + false_pos, 1)

    # Outline pixels hidden behind other parts say nothing about the fit.
    near_exclude = cv2.dilate(exclude.astype(np.uint8), KERNEL) > 0
    pred_line = outline(pred) & ~exclude
    mask_line = outline(mask) & ~near_exclude
    dists = []
    if pred_line.any():
        dists.append(float(distance_to(outline(mask))[pred_line].mean()))
    if mask_line.any():
        dists.append(float(distance_to(outline(pred))[mask_line].mean()))
    boundary = (np.mean(dists) if dists else np.inf) / part_width(mask)

    rays = 2 * max(len(result.centers) - 1, 1)
    support = min(len(result.hits) / rays, 1.0)
    return {
        "iou": iou,
        "boundary": float(boundary),
        "support": support,
        "explained": 1.0 if inner is None else explained_share(result, inner),
        "complexity": complexity(straight, radius_mode),
    }


def score(m, weights):
    return (
        m["iou"]
        - weights.boundary * m["boundary"]
        - weights.support * (1.0 - m["support"])
        - weights.explained * (1.0 - m["explained"])
        - weights.complexity * m["complexity"]
    )


def rank(candidates, mask, exclude=None, weights=None, edges=None):
    """Score built candidates (those with a `result`) and sort them best first.

    edges: photo edges, to check which candidate accounts for the edges
    inside the region. Returns (candidates, status). Status is "ok";
    "review" when a candidate of another kind or axis type scores within
    the margin of the best; or "unresolved" when nothing was built or the
    best IoU is too low.
    """
    weights = weights or ScoreWeights()
    mask = np.asarray(mask, bool)
    inner = None if edges is None else inner_edges(edges, mask, exclude)
    built = [c for c in candidates if c.result is not None]
    for c in built:
        c.metrics = metrics(c.result, mask, exclude, c.straight_axis, c.radius_mode, inner)
        c.score = score(c.metrics, weights)
    built.sort(key=lambda c: c.score, reverse=True)
    if built:
        top = built[0].score
        close = [c for c in built if top - c.score <= weights.score_slack]
        close.sort(key=lambda c: c.metrics["iou"], reverse=True)
        built = close + [c for c in built if top - c.score > weights.score_slack]
    if not built or built[0].metrics["iou"] < weights.min_iou:
        return built, "unresolved"
    best = built[0]
    rival = next((c for c in built[1:] if (c.kind, c.straight_axis) != (best.kind, best.straight_axis)), None)
    if rival is not None and best.score - rival.score < weights.review_margin:
        return built, "review"
    return built, "ok"
