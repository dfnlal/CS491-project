"""Texture that keeps the background out of the model (FR21).

Each vertex takes the color of the photo pixel under it. Vertices on a
part's outline, and the hidden sides that mirror them, often land just
outside the object and pick up the table or the wall. Here the pixels
around the parts that are not on the object are repainted from the
object's own colors before they are used as texture.
"""

import cv2
import numpy as np

from .sweep import projected_outline


def parts_silhouette(results, shape):
    """Pixels covered by the parts in the photo."""
    out = np.zeros(shape, np.uint8)
    for result in results:
        rings = np.rint(projected_outline(result)).astype(np.int32)
        if result.kind == "free":  # may be concave, so its hull would include background
            for a, b in zip(rings[:-1], rings[1:]):
                for quad in np.stack([a, np.roll(a, -1, axis=0), np.roll(b, -1, axis=0), b], axis=1):
                    cv2.fillConvexPoly(out, cv2.convexHull(quad), 1)
            cv2.fillPoly(out, [rings[0]], 1)
            cv2.fillPoly(out, [rings[-1]], 1)
            continue
        for a, b in zip(rings[:-1], rings[1:]):
            cv2.fillConvexPoly(out, cv2.convexHull(np.vstack([a, b])), 1)
    return out > 0


def filled_texture(image_bgr, results, object_mask=None, band=15, shrink=3, silhouette=None):
    """The photo with the background near the parts painted over.

    With an accepted object selection, that outline says what is object;
    without one, the parts' own outline does. Either is pulled in by
    `shrink` pixels so that the mixed pixels along it are repainted too.
    silhouette: the parts' outline in this photo, if it is not the front one.
    """
    if not results:
        return image_bgr
    sil = (parts_silhouette(results, image_bgr.shape[:2]) if silhouette is None else silhouette).astype(np.uint8)
    kernel = np.ones((2 * shrink + 1,) * 2, np.uint8)
    if object_mask is not None:
        keep = (cv2.erode(object_mask.astype(np.uint8), kernel) > 0) & (sil > 0)
    else:
        keep = cv2.erode(sil, kernel) > 0
    if not keep.any():
        return image_bgr
    near = cv2.dilate(sil, np.ones((2 * band + 1,) * 2, np.uint8)) > 0
    fill = near & ~keep
    if not fill.any():
        return image_bgr
    # Each pixel to fill takes the color of the nearest object pixel, so no
    # background can leak in, then a light blur hides the seams.
    _, labels = cv2.distanceTransformWithLabels(
        (~keep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(keep)
    lookup = np.zeros((labels.max() + 1, 3), np.uint8)
    lookup[labels[ys, xs]] = image_bgr[ys, xs]
    painted = lookup[labels]
    soft = cv2.GaussianBlur(painted, (0, 0), 1.5)
    out = image_bgr.copy()
    out[fill] = soft[fill]
    return out
