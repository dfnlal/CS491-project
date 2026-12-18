"""Which pixels belong to the object (pipeline step B).

Tried in this order:
  1. the object selection the artist accepted (Select object, FR15)
  2. the image's own transparency (a sprite)
  3. a plain background: studio photos and flat-colored images, where the
     border of the image is one color
Otherwise there is no answer here, and the artist is asked to click the
object (the Select object flow), which gives case 1.
"""

from dataclasses import dataclass

import cv2
import numpy as np

BORDER = 3  # px: width of the image border that shows the background
PLAIN_SHARE = 0.9  # share of border pixels close to the border's median color
COLOR_TOL = 10  # largest channel difference that still counts as background
MIN_OBJECT = 0.002  # blobs smaller than this share of the image are noise
PINHOLE = 0.002  # holes smaller than this share of the object are filled


@dataclass
class Foreground:
    mask: np.ndarray  # bool, image size
    source: str  # "selection", "alpha" or "plain background"


def resolve_foreground(image, selection=None, alpha=None):
    """The object's pixels, or None when the image does not tell."""
    if selection is not None and np.any(selection):
        return Foreground(np.asarray(selection, bool), "selection")
    if alpha is not None:
        mask = tidy(np.asarray(alpha) > 127)
        if mask.any():
            return Foreground(mask, "alpha")
    mask = plain_background_object(image)
    if mask is not None:
        return Foreground(mask, "plain background")
    return None


def plain_background_object(image):
    """Pixels that differ from a one-colored image border, or None."""
    img = image.astype(np.int16)
    if img.ndim == 2:
        img = img[..., None]
    border = np.concatenate([
        img[:BORDER].reshape(-1, img.shape[2]), img[-BORDER:].reshape(-1, img.shape[2]),
        img[:, :BORDER].reshape(-1, img.shape[2]), img[:, -BORDER:].reshape(-1, img.shape[2]),
    ])
    reference = np.median(border, axis=0)
    border_diff = np.abs(border - reference).max(axis=1)
    if (border_diff <= COLOR_TOL).mean() < PLAIN_SHARE:
        return None
    # JPEG noise or a soft gradient raises the threshold with the border's spread.
    tol = max(COLOR_TOL, 2.0 * float(np.percentile(border_diff, 90)))
    mask = tidy(np.abs(img - reference).max(axis=2) > tol)
    return mask if mask.any() else None


def tidy(mask):
    """Drop specks and fill pinholes; real holes (inside a handle) stay open."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_OBJECT * mask.size]
    out = np.isin(comp, keep)
    n, comp, stats, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    limit = PINHOLE * out.sum()
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches_border = x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]
        if area < limit and not touches_border:
            out[comp == i] = True
    return out
