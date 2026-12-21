"""Snapping on a plain background uses the object's outline where the photo's
edges are too faint: a light, narrowing body on white (a cartoon rocket)."""

import cv2
import numpy as np
import pytest

from threesweep.edges import EdgeMap
from threesweep.silhouette import plain_background_silhouette
from threesweep.sweep import SweepOptions, build_primitive, projected_outline

TOP, BOTTOM, MIDDLE = 60, 340, 200


def half_width(y):
    """A body widest in the middle that narrows toward both ends."""
    return 25 + 70 * np.sin(np.pi * (y - TOP) / (BOTTOM - TOP)) ** 0.8


def rocket_body():
    img = np.full((400, 400, 3), 255, np.uint8)
    for y in range(TOP, BOTTOM + 1):
        w = half_width(y)
        img[y, round(MIDDLE - w):round(MIDDLE + w) + 1] = (254, 241, 225)  # light blue
    img[100:300, 240:252] = 255  # a highlight in the background's color
    cv2.circle(img, (MIDDLE, 150), 30, (180, 100, 40), -1)  # a dark window
    return img


def widths(result, ys):
    out = projected_outline(result)
    mids, size = out[..., 1].mean(axis=1), np.ptp(out[..., 0], axis=1)
    return np.array([size[np.argmin(np.abs(mids - y))] for y in ys])


def sweep(edge_map, start, end):
    w = half_width(start)
    s1, s2, s3 = (MIDDLE - w, start), (MIDDLE + w, start), (MIDDLE, start + 4)
    axis = np.linspace((MIDDLE, start), (MIDDLE, end), 80)
    return build_primitive("circle", s1, s2, s3, axis, edge_map, SweepOptions())


def test_outline_is_found_on_a_plain_background():
    img = rocket_body()
    mask = plain_background_silhouette(img)
    assert mask is not None
    assert mask[200, 246]  # the highlight inside stays part of the object
    assert not mask[200, 10] and not mask[30, MIDDLE]
    assert mask[200, MIDDLE - 90] and not mask[200, MIDDLE - 100]


@pytest.mark.parametrize("start, end", [(330, 75), (75, 330)])
def test_a_narrowing_body_is_followed_from_either_end(start, end):
    img = rocket_body()
    ys = np.array([90, 130, 200, 270, 310])
    truth = 2 * half_width(ys)

    old = widths(sweep(EdgeMap(img, mask=np.zeros(img.shape[:2], bool)), start, end), ys)
    assert np.abs(old - truth).max() > 40  # Canny alone misses the light sides

    new = widths(sweep(EdgeMap(img), start, end), ys)
    assert np.abs(new - truth).max() < 6


def test_photos_without_a_plain_background_are_left_alone():
    rng = np.random.default_rng(0)
    busy = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    assert plain_background_silhouette(busy) is None
    two_tone = np.full((300, 300, 3), 240, np.uint8)
    two_tone[150:] = (60, 90, 120)  # a wall and a table
    assert plain_background_silhouette(two_tone) is None
    assert plain_background_silhouette(np.full((300, 300, 3), 200, np.uint8)) is None  # nothing on it
    assert EdgeMap(busy).mask is None


def test_a_selected_object_wins_over_the_outline():
    img = rocket_body()
    chosen = np.zeros(img.shape[:2], bool)
    chosen[140:260, 150:250] = True
    assert np.array_equal(EdgeMap(img, mask=chosen).mask, chosen)
