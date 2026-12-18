"""Splitting an object into part regions (pipeline step C).

MobileSAM is asked "what is here?" at points spread over the object. Each
answer is a mask; masks that say the same thing are merged, and a mask
that holds smaller ones (a whole bottle holding its cap) is split into
them only when the pieces fit sweeps better than the whole does: a little
better when a color step marks the seam, much better when nothing does (a
one-piece mug and its handle). Otherwise the whole stays one part, so a
logo printed on a can stays texture.

The result is a set of disjoint regions covering the object, each a part
or an unresolved area, plus which regions touch (for joins later).
Without the model files, each connected blob of the object is one part.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from .edges import EdgeMap
from .fitting import fit_part
from .segmentation import clean_mask

TARGET_PROMPTS = 48  # grid points over the object (plan: about 30 to 80)
MIN_PROMPTS = 30
MAX_PROMPTS = 80
RIDGE_PROMPTS = 20  # extra prompts along uncovered areas, e.g. thin legs the grid missed
STABLE = 0.92  # mask stability (logits > 1 vs > -1) above which its area is settled
WHOLE = 0.95  # a mask this share of the object is the whole object, not a part
DUPLICATE_IOU = 0.85
CONTAINED = 0.9  # share of the smaller mask B inside A for B to count as a piece of A
SPLIT_GAIN = 0.02  # pieces must fit sweeps this much better than the whole (score per pixel)
SEAMLESS_GAIN = 0.25  # ... or this much better when no color step marks the seam (a one-piece mug)
KEEP_WHOLE_IOU = 0.9  # a whole that already fits this well stays one part (a logo stays texture)
SEAM_SUPPORT = 0.5  # share of the seam between pieces that must run along a color step
SEAM_TOL = 2  # px
SEAM_STEP = 3.0  # color change per pixel (any channel, after blurring) that counts as a step
SLIVER = 5  # px; thinner leftovers along the outline do not count against a whole-object answer
MIN_PART = 0.004  # regions smaller than this share of the object are not parts
LEFTOVER_PART = 0.03  # uncovered areas at least this share of the object stay unresolved
MIN_CONTACT = 3  # px of shared boundary for two regions to touch
NEEDS_MODELS = "Splitting the object into parts needs the AI models. Run:  python tools/download_models.py"

KERNEL = np.ones((3, 3), np.uint8)


@dataclass
class Region:
    mask: np.ndarray
    status: str = "part"  # "part", or "unresolved": an area no proposed part explains
    contacts: dict = field(default_factory=dict)  # index of a touching region -> shared boundary in px

    @property
    def area(self):
        return int(self.mask.sum())


@dataclass
class Proposals:
    foreground: np.ndarray
    regions: list  # parts largest first, then unresolved areas
    message: str = ""
    prompts: int = 0  # segmenter calls made

    @property
    def parts(self):
        return [r for r in self.regions if r.status == "part"]


@dataclass
class Answer:
    """One mask from the segmenter."""

    mask: np.ndarray
    quality: float  # stability times predicted IoU
    stable: bool

    @property
    def area(self):
        return int(self.mask.sum())


def propose_parts(image, foreground, segmenter=None, edge_map=None):
    """Part regions of the object `foreground` (bool image) in `image`.

    segmenter: anything with segment_logits(image, points, labels) ->
    (logits, predicted IoU or None), e.g. segmentation.MobileSam; None when
    the models are missing.
    """
    fg = np.asarray(foreground, bool)
    if not fg.any():
        return Proposals(fg, [], "No object to split.")
    min_area = max(MIN_PART * fg.sum(), 20.0)
    if segmenter is None:
        return finish(fg, [Region(m) for m in components(fg, min_area)], NEEDS_MODELS, 0)

    asker = Asker(segmenter, image, fg, min_area)
    points, stride = grid_points(fg)
    for p in points:
        asker.ask(p)
    uncovered = np.any(components(fg & ~asker.settled, min_area) or [np.zeros_like(fg)], axis=0)
    for p in ridge_points(uncovered, stride, avoid=asker.asked):
        asker.ask(p)

    splitter = Splitter(image, fg, edge_map or EdgeMap(image), min_area)
    leaves = splitter.leaves(dedupe(asker.answers))
    return finish(fg, settle(leaves, fg, min_area), "", asker.prompts)


# --- asking the segmenter ------------------------------------------------------


class Asker:
    def __init__(self, segmenter, image, fg, min_area):
        self.segmenter, self.image, self.fg, self.min_area = segmenter, image, fg, min_area
        self.fg_area = int(fg.sum())
        self.answers = []
        self.asked = []
        self.prompts = 0
        # Points inside a stable answer smaller than the whole object are not
        # asked again: the answer would be the same part.
        self.settled = np.zeros_like(fg)

    def ask(self, p):
        x, y = int(round(p[0])), int(round(p[1]))
        if self.settled[y, x] or self.prompts >= MAX_PROMPTS + RIDGE_PROMPTS:
            return
        logits, iou = self.segmenter.segment_logits(self.image, [(float(p[0]), float(p[1]))], [1])
        self.prompts += 1
        self.asked.append((float(p[0]), float(p[1])))
        on = (logits > 0) & self.fg
        if not on.any():
            return
        mask = clean_mask(on, [p], [1]) & self.fg
        if mask.sum() < self.min_area:
            return
        loose = int(((logits > -1) & self.fg).sum())
        stability = int(((logits > 1) & self.fg).sum()) / max(loose, 1)
        quality = stability * (min(iou, 1.0) if iou is not None else 1.0)
        answer = Answer(mask, quality, stability >= STABLE)
        self.answers.append(answer)
        if answer.stable and not self.is_whole(mask):
            self.settled |= mask

    def is_whole(self, mask):
        """The mask is the whole object, apart from slivers along its outline."""
        rest = (self.fg & ~mask).astype(np.uint8)
        rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((SLIVER, SLIVER), np.uint8))
        return np.count_nonzero(rest) < (1.0 - WHOLE) * self.fg_area


def grid_points(fg):
    """About TARGET_PROMPTS points on a square grid inside the object, away
    from its outline. Returns (points, spacing)."""
    area = float(fg.sum())
    inner = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if inner.sum() < MIN_PROMPTS:
        inner = fg
    ys, xs = np.nonzero(inner)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    stride = max(np.sqrt(area / TARGET_PROMPTS), 3.0)
    pts = np.zeros((0, 2))
    for _ in range(10):
        gx, gy = np.meshgrid(np.arange(x0 + stride / 2, x1 + 1, stride), np.arange(y0 + stride / 2, y1 + 1, stride))
        cand = np.stack([gx.ravel(), gy.ravel()], axis=1)
        pts = cand[inner[np.rint(cand[:, 1]).astype(int), np.rint(cand[:, 0]).astype(int)]]
        if len(pts) < MIN_PROMPTS and stride > 3.0:
            stride = max(stride * 0.85, 3.0)
        elif len(pts) > MAX_PROMPTS:
            stride *= 1.15
        else:
            break
    return pts, stride


def ridge_points(region, spacing, avoid=(), limit=RIDGE_PROMPTS):
    """Points along the middle of a region (distance-transform ridges), at
    least `spacing` apart and half that from the `avoid` points (already
    asked), thickest first. Thin parts the grid stepped over get points."""
    if not region.any():
        return []
    dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dt >= 2.0) & (dt >= maximum_filter(dt, size=5) - 1e-6)
    ys, xs = np.nonzero(ridge)
    if len(avoid):
        a = np.asarray(avoid, float)
        near = np.min(np.hypot(xs[:, None] - a[:, 0], ys[:, None] - a[:, 1]), axis=1)
        ys, xs = ys[near >= spacing / 2], xs[near >= spacing / 2]
    chosen = []
    for k in np.argsort(-dt[ys, xs], kind="stable"):
        p = np.array([xs[k], ys[k]], float)
        sep = max(spacing, float(dt[ys[k], xs[k]]))
        if all(np.hypot(*(p - c)) >= sep for c in chosen):
            chosen.append(p)
            if len(chosen) >= limit:
                break
    return chosen


def dedupe(answers):
    """Best answers first; one that overlaps a better one by more than
    DUPLICATE_IOU says the same thing and is dropped."""
    kept = []
    for a in sorted(answers, key=lambda a: a.quality, reverse=True):
        if all(iou(a.mask, k.mask) <= DUPLICATE_IOU for k in kept):
            kept.append(a)
    return [k.mask for k in kept]


def iou(a, b):
    inter = np.count_nonzero(a & b)
    return inter / max(np.count_nonzero(a) + np.count_nonzero(b) - inter, 1)


# --- containment and splitting -------------------------------------------------


class Splitter:
    def __init__(self, image, fg, edge_map, min_area):
        self.fg, self.edge_map, self.min_area = fg, edge_map, min_area
        self.steps = color_steps(image, fg)
        # The seam is judged away from the outline, where anti-aliasing leaves
        # thin rings that belong to no piece.
        self.inside = cv2.erode(fg.astype(np.uint8), KERNEL, iterations=2) > 0

    def leaves(self, masks):
        """Final pieces: each mask that is not inside a bigger one, split
        into the masks inside it when that explains it better."""
        masks = sorted(masks, key=np.count_nonzero, reverse=True)
        areas = [np.count_nonzero(m) for m in masks]
        parent = [-1] * len(masks)
        for i in range(len(masks)):
            for j in range(i - 1, -1, -1):  # the smallest bigger mask holding it
                if areas[i] < areas[j] and np.count_nonzero(masks[i] & masks[j]) >= CONTAINED * areas[i]:
                    parent[i] = j
                    break
        pieces = [None] * len(masks)
        for i in reversed(range(len(masks))):
            inner = [p for k in range(len(masks)) if parent[k] == i for p in pieces[k]]
            pieces[i] = self.split(masks[i], inner) if inner else [masks[i]]
        return [p for i in range(len(masks)) if parent[i] < 0 for p in pieces[i]]

    def split(self, whole, inner):
        """Pieces of `whole`: the masks inside it plus what they leave over,
        or [whole] when splitting does not explain it better."""
        kids = [m & whole for m in inner]
        kids = [k for k in kids if np.count_nonzero(k) >= self.min_area]
        if not kids:
            return [whole]
        pieces = kids + components(whole & ~np.any(kids, axis=0), self.min_area)
        if len(pieces) < 2:
            return [whole]
        whole_fit = fit_part(whole, self.edge_map, None)
        # A can with a printed logo already fits as one part; keeping it stops
        # the logo from becoming a second piece. A bottle or mug as one part
        # fits poorly, so the split below still runs.
        if whole_fit.best is not None and whole_fit.best.metrics["iou"] >= KEEP_WHOLE_IOU:
            return [whole]
        gain = SPLIT_GAIN if self.seam_support(pieces) >= SEAM_SUPPORT else SEAMLESS_GAIN
        whole_score = max(whole_fit.best.score, 0.0) if whole_fit.best is not None else 0.0
        sizes = [np.count_nonzero(p) for p in pieces]
        split_score = sum(self.score(p, whole & ~p) * s for p, s in zip(pieces, sizes)) / sum(sizes)
        return pieces if split_score > whole_score + gain else [whole]

    def score(self, mask, exclude):
        best = fit_part(mask, self.edge_map, exclude).best
        return max(best.score, 0.0) if best is not None else 0.0

    def seam_support(self, pieces):
        """Share of the boundary between pieces that runs along a color step."""
        label = np.zeros(self.fg.shape, np.int32)
        for i, p in enumerate(pieces):
            label[p] = i + 1
        seam = np.zeros(self.fg.shape, bool)
        for i, p in enumerate(pieces):
            seam |= (cv2.dilate(p.astype(np.uint8), KERNEL) > 0) & (label > 0) & (label != i + 1)
        seam &= self.inside
        if not seam.any():
            return 1.0  # the pieces do not touch: nothing joins them
        return float(self.steps[seam].mean())


def color_steps(image, fg):
    """Pixels within SEAM_TOL of a place where the color changes by at least
    SEAM_STEP per pixel in some channel. Two colors of the same brightness
    (a red handle on a darker red body) still make a step."""
    blurred = cv2.GaussianBlur(np.asarray(image, np.float32), (0, 0), 1.2)
    if blurred.ndim == 2:
        blurred = blurred[:, :, None]
    rate = np.zeros(fg.shape, np.float32)
    for c in range(blurred.shape[2]):
        gx = cv2.Sobel(blurred[:, :, c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred[:, :, c], cv2.CV_32F, 0, 1, ksize=3)
        rate = np.maximum(rate, np.hypot(gx, gy) / 8.0)  # the 3x3 Sobel is 8 times the slope
    size = 2 * SEAM_TOL + 1
    return cv2.dilate((rate >= SEAM_STEP).astype(np.uint8), np.ones((size, size), np.uint8)) > 0


# --- final regions -------------------------------------------------------------


def components(mask, min_area):
    """Connected blobs of at least min_area pixels, largest first."""
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [comp == i for i in order if stats[i, cv2.CC_STAT_AREA] >= min_area]


def settle(leaves, fg, min_area):
    """Disjoint regions covering the object. Where pieces overlap, the
    smaller (usually the one in front) keeps the pixels. Small uncovered
    bits join the neighbor they share most boundary with; large ones stay
    unresolved."""
    label = np.zeros(fg.shape, np.int32)
    for i in sorted(range(len(leaves)), key=lambda i: -np.count_nonzero(leaves[i])):
        label[leaves[i] & fg] = i + 1
    regions = []
    for i in range(len(leaves)):
        blobs = components(label == i + 1, min_area)
        if blobs:
            regions.append(blobs[0])
    label = np.zeros(fg.shape, np.int32)
    for k, r in enumerate(regions):
        label[r] = k + 1
    unresolved = []
    for blob in components(fg & (label == 0), 1):
        if blob.sum() >= LEFTOVER_PART * fg.sum():
            unresolved.append(blob)
            continue
        touching = label[(cv2.dilate(blob.astype(np.uint8), KERNEL) > 0) & (label > 0)]
        if len(touching):
            k = int(np.bincount(touching).argmax())
            regions[k - 1] = regions[k - 1] | blob
            label[blob] = k
        elif blob.sum() >= min_area:
            regions.append(blob)
            label[blob] = len(regions)
    return [Region(r) for r in regions] + [Region(u, "unresolved") for u in unresolved]


def finish(fg, regions, message, prompts):
    regions = sorted(regions, key=lambda r: (r.status != "part", -r.area))
    for i, a in enumerate(regions):
        grown = cv2.dilate(a.mask.astype(np.uint8), KERNEL) > 0
        for j in range(i + 1, len(regions)):
            shared = int(np.count_nonzero(grown & regions[j].mask))
            if shared >= MIN_CONTACT:
                a.contacts[j] = shared
                regions[j].contacts[i] = shared
    return Proposals(fg, regions, message, prompts)
