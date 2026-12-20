"""Texture from several photos: every surface from the photo that sees it best.

The photos, each cut to the object, are put side by side in one image (an
atlas), so that the 3D view, the exporters and the merging of parts still
deal with a single texture. Each triangle gets its coordinates in the photo
it faces most directly. A photo where another part stands in front of the
triangle is only used when no other photo shows that side.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .edges import load_image
from .gameready import LOD_LEVELS, lod_args
from .mesh import PartMesh, back_to_front, primitive_mesh
from .multiview import ACROSS, MULTIVIEW_KINDS, VIEWS
from .refine import part_pixels, placed
from .texture import filled_texture, parts_silhouette

TOWARD = {"front": (0, 0, 1), "right": (1, 0, 0), "back": (0, 0, -1), "left": (-1, 0, 0)}  # to the camera
MARGIN = 20  # pixels around the object in each photo, for the repainted background
HIDDEN = 0.3  # how much a photo counts where another part is in the way
UNSEEN = 0.2  # and for a side that faces away from it
BAND = 0.17  # of the object's smaller side, along its edge, may turn out to be background
SAME = 22.0  # colors (CIELAB) closer than this are one surface
CELL = 4  # pixels per cell of the coarse depth image


@lru_cache(maxsize=8)
def _load(path, _changed):
    return load_image(path)


def load_photo(path):
    """The photo, or None if it cannot be read (then the others are used)."""
    try:
        return _load(path, Path(path).stat().st_mtime_ns)
    except (OSError, ValueError, cv2.error):
        return None


def _depth_image(shape, triangles, depths):
    """Nearest surface per cell, and the pixels that are covered at all."""
    h, w = shape
    near = np.full((h // CELL + 1, w // CELL + 1), -np.inf)
    covered = np.zeros(shape, np.uint8)
    for tri, z in zip(triangles, depths):
        cv2.fillConvexPoly(covered, np.rint(tri).astype(np.int32), 1)
        t = tri / CELL
        x0, y0 = np.maximum(np.floor(t.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(t.max(axis=0)).astype(int) + 1, (near.shape[1], near.shape[0]))
        (ax, ay), (bx, by), (cx, cy) = t
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-9 or x0 >= x1 or y0 >= y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        b = ((gx - ax) * (cy - ay) - (cx - ax) * (gy - ay)) / area
        c = ((bx - ax) * (gy - ay) - (gx - ax) * (by - ay)) / area
        inside = (b >= 0) & (c >= 0) & (b + c <= 1)
        cell = near[y0:y1, x0:x1]
        cell[inside] = np.maximum(cell, z[0] + b * (z[1] - z[0]) + c * (z[2] - z[0]))[inside]
    return near, covered > 0


def _grabcut(image, part, band, outside):
    """Object pixels by color, where a band inside the edge of the parts is open to doubt."""
    inner = cv2.distanceTransform(cv2.copyMakeBorder(part, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1] > band
    outer = cv2.distanceTransform(1 - part, cv2.DIST_L2, 5) <= outside
    if not inner.any() or outer.all():
        return None
    mask = np.where(part > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[inner], mask[~outer] = cv2.GC_FGD, cv2.GC_BGD
    cv2.setRNGSeed(0)  # the same texture every time
    try:
        cv2.grabCut(image, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    found = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    if found[(part > 0) & ~inner].mean() < 0.4:  # most of the edge "is background": the colors are too alike
        return None
    return found


def _runs_on(image, part, step):
    """For each pixel of the parts: does the photo simply go on across the part's
    nearest edge? Then that edge is not the object's, and what lies there is background.
    If it changes soon after, the object is just a little larger than the part."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    depth = cv2.distanceTransform(part, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - part, cv2.DIST_L2, 5)
    soft = cv2.GaussianBlur(depth, (0, 0), 2.0)
    normal = np.stack([cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)], axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    ys, xs = np.nonzero((part > 0) & (cv2.erode(part, np.ones((3, 3), np.uint8)) == 0))
    n, h, w = normal[ys, xs], *part.shape

    def color(offset):
        x = np.clip(np.rint(xs + offset * n[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.rint(ys + offset * n[:, 1]).astype(int), 0, h - 1)
        return lab[y, x]

    inside = color(step)  # the normal points into the part
    change = np.maximum(*(np.linalg.norm(color(-d) - inside, axis=1) for d in (step, 5.0 * step)))
    edge = np.zeros(part.shape, np.float32)
    weight = edge.copy()
    edge[ys, xs], weight[ys, xs] = change, 1.0
    blur = (0, 0), 2.0 * step  # one pixel says little, a stretch of the edge does
    mean = cv2.GaussianBlur(edge, *blur) / np.maximum(cv2.GaussianBlur(weight, *blur), 1e-6)
    _, labels = cv2.distanceTransformWithLabels((weight == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.full(labels.max() + 1, np.inf)
    lookup[labels[ys, xs]] = mean[ys, xs]
    return lookup[labels] < SAME


def object_in_photo(photo, covered):
    """Pixels of the object itself, close to where the parts are.

    The parts never match a photo exactly, so along their edges a bit of the
    table or the wall would get into the texture. GrabCut separates the two by
    color. It may only doubt a narrow band along the edge, and a wide one where
    the background visibly runs on into the part (a box beside a narrower
    section of the object). Returns None when there is no clear difference.
    """
    ys, xs = np.nonzero(covered)
    size = max(np.ptp(xs), np.ptp(ys)) + 1
    scale = min(1.0, 400.0 / size)
    pad = int(0.12 * size) + 4
    h, w = covered.shape
    box = np.s_[max(ys.min() - pad, 0): min(ys.max() + pad, h), max(xs.min() - pad, 0): min(xs.max() + pad, w)]
    small = cv2.resize(photo[box], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    part = cv2.resize(covered[box].astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    gap = np.ones((2 * max(int(0.02 * size * scale), 1) + 1,) * 2, np.uint8)
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, gap)  # a slit between two parts is not an edge of the object
    outside = 0.03 * size * scale
    found = _grabcut(small, part, 0.06 * size * scale, outside)
    wide = _grabcut(small, part, BAND * min(np.ptp(xs), np.ptp(ys)) * scale, outside)
    if wide is not None:
        doubtful = ~wide & (part > 0) & _runs_on(small, part, max(0.012 * size * scale, 2.0))
        found = (part > 0) & ~doubtful if found is None else found & ~doubtful
    if found is None:
        return None
    out = np.zeros(covered.shape, bool)
    out[box] = cv2.resize(found.astype(np.uint8), photo[box].shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    return out


def _keep_whole(found, triangles, sure):
    """A shiny knob can look just like the wall behind it. Where a part that has its
    outline in this photo would be mostly background, the colors are no help."""
    masks = []
    for part in triangles:
        mask = np.zeros(found.shape, np.uint8)
        for tri in part:
            cv2.fillConvexPoly(mask, np.rint(tri).astype(np.int32), 1)
        masks.append(mask > 0)
    count = np.sum(masks, axis=0)
    for mask, known in zip(masks, sure):
        alone = mask & (count == 1)
        if known and alone.any() and found[alone].mean() < 0.5:
            found |= alone


@dataclass
class Tile:
    shape: tuple  # of the whole photo
    corner: np.ndarray  # top left pixel that is kept
    size: np.ndarray  # width and height that are kept
    left: int  # where it starts in the atlas
    near: np.ndarray


class Atlas:
    def __init__(self, image, tiles, alignment, reach):
        self.image, self.tiles, self.alignment, self.reach = image, tiles, alignment, reach

    def _pixels(self, view, points, bent, result):
        return part_pixels(self.alignment, view, points, result, bent)

    def _uv(self, view, pixels):
        tile = self.tiles[view]
        p = np.clip(pixels - tile.corner, 0.5, tile.size - 0.5)
        h, w = self.image.shape[:2]
        return np.stack([(p[:, 0] + tile.left) / w, 1.0 - p[:, 1] / h], axis=1)

    def _choose(self, vertices, faces, views, bent, result):
        """Best photo for each triangle, and whether it faces that photo."""
        corners = vertices[faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        middle = corners.mean(axis=1)
        scores, facing = [], []
        for view in views:
            toward, tile = np.array(TOWARD[view], float), self.tiles[view]
            faces_it = normals @ toward
            p = self._pixels(view, middle, bent, result)
            inside = ((p >= 0) & (p < tile.shape[::-1])).all(axis=1)
            cell = np.clip(np.rint(np.nan_to_num(p) / CELL).astype(int), 0, np.array(tile.near.shape[::-1]) - 1)
            free = middle @ toward >= tile.near[cell[:, 1], cell[:, 0]] - self.reach
            score = np.where(faces_it > 0, faces_it * np.where(free, 1.0, HIDDEN), -faces_it * UNSEEN)
            scores.append(np.where(inside, score, -1.0) + 1e-6 * (view == "front"))  # tops and bottoms: the front
            facing.append(faces_it >= 0)
        best = np.argmax(scores, axis=0)
        return best, np.array(facing)[best, np.arange(len(faces))]

    def part_mesh(self, result, name, kind, place=None, hollow=None, back="repeat", shape=None, slices=None):
        """Like mesh.part_mesh. Vertices where two photos meet are doubled, since
        they have a place in both."""
        v, f = primitive_mesh(result, shape, slices, hollow)
        bent = kind in MULTIVIEW_KINDS
        # A part that only touches a measured one is not seen exactly there in the side photos.
        views = list(self.tiles) if result.measured else ["front"]
        best, facing = self._choose(v, f, views, bent, result)
        # The back of a part is a copy of its front when there is no photo of it.
        copied = (best == views.index("front")) & ~facing
        source = np.where(copied, len(views), best)
        turned = back_to_front(v, result, back) if copied.any() else v
        pairs = (source[:, None] * len(v) + f).reshape(-1)
        used, new_faces = np.unique(pairs, return_inverse=True)
        origin, index = used // len(v), used % len(v)
        uv = np.zeros((len(used), 2))
        for i, view in enumerate([*views, "front"]):
            at = origin == i
            if at.any():
                uv[at] = self._uv(view, self._pixels(view, (turned if i == len(views) else v)[index[at]], bent, result))
        if place is not None:
            v = place(v)
        return PartMesh(name, result.kind, v[index], new_faces.reshape(-1, 3), uv, weld=index)


def build_atlas(model):
    """Atlas for a model with several aligned photos, or None when there is just one."""
    measured = [(r, s.kind in MULTIVIEW_KINDS) for r, s, known in zip(model.results, model.specs, placed(model.results)) if known]
    if not measured or not model.multiview.photos:
        return None
    alignment = model.multiview.align()
    photos = {v: model.image if v == "front" else load_photo(model.multiview.photos.get(v, ""))
              for v in VIEWS if v in alignment.cameras}
    photos = {v: p for v, p in photos.items() if p is not None}
    if len(photos) < 2:
        return None
    coarse = [(*primitive_mesh(r, **lod_args(r, LOD_LEVELS[2])), bent, r) for r, bent in measured]
    points = np.concatenate([v for v, _, _, _ in coarse])
    reach = 0.04 * float(np.ptp(points, axis=0).max())
    atlas = Atlas(None, {}, alignment, reach)
    images, left = [], 0
    for view, photo in photos.items():
        axis = 2 - ACROSS[view][0]
        sign = TOWARD[view][axis]
        triangles, depths = [], []
        for v, f, bent, r in coarse:
            triangles.append(atlas._pixels(view, v, bent, r)[f])
            depths.append(sign * v[:, axis][f])
        near, covered = _depth_image(photo.shape[:2], np.concatenate(triangles), np.concatenate(depths))
        if view == "front":  # parts without a common point are only in this photo
            covered |= parts_silhouette(model.results, photo.shape[:2])
        full = photo
        if model.fill_texture and covered.any():
            found = model.mask if view == "front" else None  # the selection the user accepted
            if found is None and (found := object_in_photo(photo, covered)) is not None:
                _keep_whole(found, [t for t, (_, _, _, r) in zip(triangles, coarse)],
                            [view in getattr(r, "drawn", {}) for _, _, _, r in coarse])
            full = filled_texture(photo, model.results, found, silhouette=covered)
        ys, xs = np.nonzero(covered)
        if not len(xs):
            if view == "front":
                return None
            continue
        h, w = photo.shape[:2]
        x0, y0 = max(xs.min() - MARGIN, 0), max(ys.min() - MARGIN, 0)
        x1, y1 = min(xs.max() + MARGIN + 1, w), min(ys.max() + MARGIN + 1, h)
        atlas.tiles[view] = Tile((h, w), np.array([x0, y0], float), np.array([x1 - x0, y1 - y0], float), left, near)
        images.append(full[y0:y1, x0:x1])
        left += int(x1 - x0)
    if len(images) < 2:
        return None
    atlas.image = np.zeros((max(i.shape[0] for i in images), left, 3), np.uint8)
    for tile, image in zip(atlas.tiles.values(), images):
        atlas.image[: image.shape[0], tile.left: tile.left + image.shape[1]] = image
    return atlas
