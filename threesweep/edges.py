"""Image loading, edge detection and snapping to edges (paper section 3-4).

The paper uses gPb contours [Arbelaez et al. 2011] plus edge linking.
Here a Canny edge map is enough for a first version; a better edge
detector can replace `EdgeMap.__init__` without touching the rest.
"""

import copy
from pathlib import Path

import cv2
import numpy as np

from .geometry import normalize
from .silhouette import plain_background_silhouette


def load_image(path, max_size=1600):
    """Read an image as BGR, shrinking it so its longer side is at most max_size."""
    return load_image_alpha(path, max_size)[0]


def load_image_alpha(path, max_size=1600):
    """(BGR image, alpha or None), both shrunk so the longer side is at most max_size.

    cv2.imread cannot open paths with non-ASCII characters on Windows
    (e.g. Turkish letters), so the bytes are read with NumPy first.
    An image with transparency (e.g. a sprite) is laid over a flat color
    that stands out from the object's outline, so its edges are found;
    alpha is None when the image has no transparent pixels.
    """
    data = np.fromfile(str(Path(path)), dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    alpha = None
    if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
        if raw.dtype != np.uint8:
            raw = (raw / 257).astype(np.uint8)
        if (raw[..., 3] < 255).any():
            alpha = raw[..., 3]
            image = composite_over_flat(raw[..., :3], alpha)
        else:
            image = np.ascontiguousarray(raw[..., :3])
    else:
        # IMREAD_COLOR also turns photos the right way up (EXIF orientation).
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = image.shape[:2]
    s = max_size / max(h, w)
    if s < 1.0:
        size = (round(w * s), round(h * s))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    return image, alpha


BACKDROPS = np.array([[255, 255, 255], [0, 0, 0], [128, 128, 128]], float)
FINE_EDGES = 0.5  # threshold of EdgeMap.fine_edges, relative to the main edges


def composite_over_flat(bgr, alpha):
    """Lay a transparent image over whichever of white, black or gray
    differs most from the colors along the object's outline."""
    solid = alpha > 127
    ring = solid & ~(cv2.erode(solid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    edge_color = bgr[ring].mean(axis=0) if ring.any() else np.full(3, 128.0)
    backdrop = BACKDROPS[np.argmax(np.linalg.norm(BACKDROPS - edge_color, axis=1))]
    a = alpha.astype(float)[..., None] / 255.0
    return np.round(a * bgr + (1 - a) * backdrop).astype(np.uint8)


class EdgeMap:
    """Edge pixels of a photo plus the image gradient used to check edge direction."""

    def __init__(self, image_bgr, sensitivity=1.0, blur_sigma=1.2, mask=None):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        blurred = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
        otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high = max(float(otsu), 20.0) / max(sensitivity, 1e-3)
        self.edges = cv2.Canny(blurred, 0.5 * high, high, L2gradient=True) > 0
        self.blurred, self.high, self._fine = blurred, high, None
        # Canny edges are 1 px thin; a ray stepping half a pixel can slip
        # between diagonal pixels, so hits are tested on a slightly thicker mask.
        self.hit_mask = cv2.dilate(self.edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        self.h, self.w = gray.shape
        self.colors, self._in_color = (image_bgr, high, blur_sigma), None
        self.mask = self.reach = self.outline = None
        if mask is None:
            # On a plain background the object's outline is known even where
            # its sides are too faint for Canny (see silhouette.py).
            mask = plain_background_silhouette(image_bgr)
        if mask is not None and mask.any():
            self._use_mask(mask)

    def _use_mask(self, mask, gap=3, margin=4):
        """Let the outline of a selected object guide the snapping.

        Photo edges near the outline are kept, because they are more exact
        than a predicted mask; the outline only fills the gaps between them.
        Rays that start on the object also ignore edges beyond it.
        """
        m = mask.astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        outline = (m - cv2.erode(m, kernel)) > 0  # none along the photo's border
        near_edge = cv2.dilate(self.edges.astype(np.uint8), np.ones((2 * gap + 1,) * 2, np.uint8)) > 0
        added = outline & ~near_edge
        thick = (cv2.dilate(added.astype(np.uint8), kernel) > 0) & ~self.hit_mask
        soft = cv2.GaussianBlur(m.astype(np.float32) * 255, (0, 0), 2.0)
        self.gx[thick] = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)[thick]
        self.gy[thick] = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)[thick]
        self.edges |= added
        self.hit_mask |= thick
        self.mask = mask.astype(bool)
        self.reach = cv2.dilate(m, np.ones((2 * margin + 1,) * 2, np.uint8)) > 0

    def fine_edges(self):
        """Edges at a lower threshold, including softer ones such as the rim
        of a can's top against its side. For reading a part's shape (fitting),
        not for snapping, where they would catch on shading."""
        if self._fine is None:
            high = FINE_EDGES * self.high
            self._fine = cv2.Canny(self.blurred, 0.5 * high, high, L2gradient=True) > 0
        return self._fine

    def _on_object(self, p):
        x, y = int(round(p[0])), int(round(p[1]))
        return self.mask is not None and 0 <= x < self.w and 0 <= y < self.h and bool(self.mask[y, x])

    def cast_ray(self, origin, direction, d_min, d_max, expected=None, step=0.5, max_angle_deg=60.0):
        """Distance along a ray (image space) to the best edge crossing, or None.

        Only edges roughly across the ray count: the angle between the ray
        and the edge normal must be under max_angle_deg (paper: pi/3).
        Among the crossings in [d_min, d_max], the one closest to `expected`
        wins, because the nearest edge is often the wrong one (paper section 4).
        """
        origin = np.asarray(origin, dtype=float)
        direction = normalize(direction)
        d_min = max(float(d_min), 0.0)
        if d_max <= d_min:
            return None
        ts = np.arange(d_min, d_max + 1e-9, step)
        pts = origin + ts[:, None] * direction
        xi = np.rint(pts[:, 0]).astype(int)
        yi = np.rint(pts[:, 1]).astype(int)
        inside = (xi >= 0) & (xi < self.w) & (yi >= 0) & (yi < self.h)
        if not inside.any():
            return None
        ts, xi, yi = ts[inside], xi[inside], yi[inside]
        g = np.stack([self.gx[yi, xi], self.gy[yi, xi]], axis=1)
        gn = np.linalg.norm(g, axis=1)
        cos_angle = np.abs(g @ direction) / np.maximum(gn, 1e-9)
        ok = self.hit_mask[yi, xi] & (gn > 1e-6) & (cos_angle >= np.cos(np.radians(max_angle_deg)))
        if self._on_object(origin):
            ok &= self.reach[yi, xi]
        if not ok.any():
            return None
        cand = ts[ok]
        breaks = np.where(np.diff(cand) > 1.5 * step + 1e-9)[0]
        centers = np.array([grp.mean() for grp in np.split(cand, breaks + 1)])
        if expected is None:
            return float(centers[0])
        nearest = float(centers[np.argmin(np.abs(centers - expected))])
        if self.outline is not None:  # a pattern on the part has edges too, but the part does not end there
            outer = [c for c in centers if self.on_outline(origin + c * direction)]
            if outer:
                return float(min(outer, key=lambda c: abs(c - expected)))
        return nearest

    def on_outline(self, p):
        """True if p lies on the outline of the part, if that was found (see with_mask)."""
        x, y = int(round(p[0])), int(round(p[1]))
        return self.outline is not None and 0 <= x < self.w and 0 <= y < self.h and bool(self.outline[y, x])

    def snap_point(self, p, direction, radius):
        """Move p along +/- direction to the nearest edge within radius."""
        p = np.asarray(p, dtype=float)
        best = None
        for sign in (1.0, -1.0):
            t = self.cast_ray(p, sign * np.asarray(direction, dtype=float), 0.0, radius, expected=0.0)
            if t is not None and (best is None or t < best[0]):
                best = (t, sign)
        if best is None:
            return p
        return p + best[1] * best[0] * normalize(direction)

    def in_color(self):
        """The same edges, and those between colors that are equally bright, such as
        a gray body in front of a red fin."""
        if self._in_color is None:
            image, high, blur_sigma = self.colors
            other = self._in_color = copy.copy(self)
            if image.ndim == 3:
                blurred = cv2.GaussianBlur(image, (0, 0), blur_sigma)
                gx, gy = (cv2.Sobel(blurred, cv2.CV_16S, *d, ksize=3) for d in ((1, 0), (0, 1)))
                strongest = np.argmax(gx.astype(np.int32) ** 2 + gy.astype(np.int32) ** 2, axis=2)[..., None]
                gx, gy = (np.ascontiguousarray(np.take_along_axis(g, strongest, axis=2)[..., 0]) for g in (gx, gy))
                edges = cv2.Canny(gx, gy, 0.5 * high, high, L2gradient=True) > 0
                other.edges = self.edges | edges
                other.hit_mask = self.hit_mask | (cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                other.gx, other.gy = np.where(self.hit_mask, self.gx, gx), np.where(self.hit_mask, self.gy, gy)
        return self._in_color

    def with_mask(self, mask):
        """The same edges, guided by the outline of one part: there its sides are. The outline of
        a whole object does not say that, because it also goes around a handle or a fin."""
        other = copy.copy(self)
        other.edges, other.hit_mask, other.gx, other.gy = (a.copy() for a in (self.edges, self.hit_mask, self.gx, self.gy))
        other._in_color = None
        if mask.any():
            other._use_mask(mask)
            m, wide = mask.astype(np.uint8), np.ones((7, 7), np.uint8)
            other.outline = (cv2.dilate(m, wide) > 0) & (cv2.erode(m, wide) == 0)
        return other

    def overlay_rgba(self, color=(255, 60, 60, 220)):
        """RGBA image with edge pixels colored, for drawing over the photo."""
        out = np.zeros((self.h, self.w, 4), dtype=np.uint8)
        out[self.edges] = color
        return out
