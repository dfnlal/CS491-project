"""The object's outline in photos with a plain background.

Snapping looks for edges in the photo, but a light object on a white
background (a cartoon rocket, a white mug in a studio) can differ from it
so little that the edge detector misses its sides; the sweep then finds
nothing and keeps one size, so a narrowing body comes out as a cylinder.

When the image's border is one color, everything connected to the border
in that color is background, and the rest is the object. Light patches
inside the object (a highlight, a white ring) are not connected to the
border, so they stay part of it. Photos without a plain background get no
outline here and are snapped as before.
"""

import cv2
import numpy as np

BORDER = 3  # px: width of the image border that shows the background
PLAIN_SHARE = 0.9  # share of border pixels close to the border's median color
COLOR_TOL = 10  # largest channel difference that still counts as background
MIN_OBJECT = 0.002  # pieces smaller than this share of the image are noise


def plain_background_silhouette(image):
    """Bool mask of the object, or None when the background is not plain."""
    img = np.asarray(image).astype(np.int16)
    if img.ndim == 2:
        img = img[..., None]
    h, w = img.shape[:2]
    if min(h, w) <= 4 * BORDER:
        return None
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
    like_background = (np.abs(img - reference).max(axis=2) <= tol).astype(np.uint8)

    n, comp, stats, _ = cv2.connectedComponentsWithStats(like_background, connectivity=4)
    x, y, cw, ch = (stats[:, i] for i in range(4))
    touches = (x == 0) | (y == 0) | (x + cw == w) | (y + ch == h)
    touches[0] = False  # label 0 is the object side
    obj = ~touches[comp]

    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(obj, connectivity=8)
    big = stats[:, cv2.CC_STAT_AREA] >= MIN_OBJECT * h * w
    big[0] = False
    obj = big[comp]
    if not obj.any() or obj.mean() > 0.95:
        return None
    return obj
