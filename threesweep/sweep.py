"""Sweeping a profile along the third stroke (paper section 4, "Sweeping").

The axis stroke is sampled every few pixels. At each sample a copy of the
previous profile is moved there, turned to follow the stroke, and its size
and position are corrected by casting two rays sideways and snapping them
to the object's outline:
  - both sides hit an edge: resize to fit and recenter between the hits
  - one side hits: mirror that side's size to the other side
  - no hits: keep the previous size
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .freeform import free_profile
from .geometry import (
    normalize,
    perp,
    polyline_length,
    project,
    resample_polyline,
    rotation_between,
    smooth_polyline,
    tangents,
    to_image,
    to_world2,
)
from .outline import OUTLINE_KINDS, build_from_outline
from .primitives import MIN_TILT, Profile, circle_profile, rect_profile

RADIUS_MODES = ("free", "constant", "linear")


@dataclass
class SweepOptions:
    straight_axis: bool = False  # sweep along the straight line from start to end
    radius_mode: str = "free"  # "free", "constant" or "linear" size along the axis
    flip_depth: bool = False  # use the other depth solution for the profile
    flat_curves: bool = True  # curved cylinder axes lie parallel to the photo (paper's assumption)
    hold_ends: bool = False  # keep the stroke's two ends, and the direction they are approached from
    spacing: float = 5.0  # pixels between slices (paper: 5)
    max_change: float = 0.2  # largest size change between slices (paper: 20%)
    snap: bool = True
    section: list | None = None  # control points of a free-form cross-section, or an outline


@dataclass
class SweepResult:
    profile: Profile
    centers: np.ndarray  # (N, 3)
    axes: np.ndarray  # (N, 3)
    us: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N,) size of each slice relative to the profile
    hits: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # image points
    measured: bool = False  # the depth is known (see multiview.py), not just assumed

    @property
    def kind(self):
        return self.profile.kind

    def rings(self, shape=None, idx=None):
        """(N, K, 3) outline of every slice in world space.

        shape: a different outline to use (e.g. a circle with fewer points);
        idx: only these slices.
        """
        shape = self.profile.shape if shape is None else shape
        idx = slice(None) if idx is None else np.asarray(idx)
        centers, us, axes, scales = self.centers[idx], self.us[idx], self.axes[idx], self.scales[idx]
        vs = np.cross(axes, us)
        return (
            centers[:, None, :]
            + scales[:, None, None]
            * (shape[None, :, 0:1] * us[:, None, :] + shape[None, :, 1:2] * vs[:, None, :])
        )

    def pivot(self):
        """Point that 3D edits (rotate, scale) turn around: the axis' middle."""
        return self.centers.mean(axis=0)

    def radii(self):
        """Approximate half-width of each slice (circle: the radius)."""
        return self.scales * np.linalg.norm(self.profile.shape, axis=1).max()

    def sizes(self):
        """(N, 1 or more) what a simpler version of the part has to keep, see gameready.py."""
        return self.radii()[:, None]

    def length(self):
        return float(np.linalg.norm(np.diff(self.centers, axis=0), axis=1).sum())


STEP_OUT = 2.5  # pixels per slice; a side that turns outward faster, alone, is where another part begins


def fit_slice(edge_map, center, normal, w_pos, w_neg, max_change, slack=0.0):
    """One step of the sweep, also used with several photos (refine.py): how much
    larger a slice has to be than the one before it, and how far it has to move
    along `normal`, to touch the edges. Also the distances of the hits, or None.

    w_pos, w_neg: the previous slice's extent on both sides of `center`, in pixels."""
    m = max_change
    h_pos = edge_map.cast_ray(center, normal, (1 - m) * w_pos - slack, (1 + m) * w_pos + slack, expected=w_pos)
    h_neg = edge_map.cast_ray(center, -normal, (1 - m) * w_neg - slack, (1 + m) * w_neg + slack, expected=w_neg)
    if h_pos is not None and h_neg is not None:
        # On one side something else begins, such as a handle, so what was hit there is not the end of the part.
        outer = [edge_map.on_outline(center + h * normal) for h in (h_pos, -h_neg)]
        if outer[0] != outer[1]:
            h_pos, h_neg = (h_pos, None) if outer[0] else (None, h_neg)
        elif outer[0]:
            out_pos, out_neg = h_pos - w_pos, h_neg - w_neg
            if max(out_pos, out_neg) > STEP_OUT and min(abs(out_pos), abs(out_neg)) < max(out_pos, out_neg) / 3:
                h_pos, h_neg = (None, h_neg) if out_pos > out_neg else (h_pos, None)
    factor, shift = 1.0, 0.0
    if h_pos is not None and h_neg is not None:
        factor = (h_pos + h_neg) / (w_pos + w_neg)
        shift = h_pos - factor * w_pos
    elif h_pos is not None:
        factor = h_pos / w_pos
    elif h_neg is not None:
        factor = h_neg / w_neg
    return factor, shift, h_pos, h_neg


def build_primitive(kind, s1, s2, s3, axis_stroke, edge_map=None, options=None):
    """Build one part from the three sweeps. All inputs are image pixel coordinates."""
    options = options or SweepOptions()
    if kind in OUTLINE_KINDS:  # no strokes: the section holds the outline in the photo
        return build_from_outline(kind, options.section or [], options.spacing)
    s1, s2, s3 = (np.asarray(p, dtype=float) for p in (s1, s2, s3))
    stroke_img = np.asarray(axis_stroke, dtype=float)
    if len(stroke_img) < 2 or polyline_length(stroke_img) < 2 * options.spacing:
        raise ValueError("The axis stroke is too short.")

    snapping = edge_map is not None and options.snap
    if snapping and kind != "rect":
        # Pull the diameter's (or the section width's) ends onto the outline.
        reach = 0.1 * np.linalg.norm(s2 - s1) + 4.0
        s1_new = edge_map.snap_point(s1, s1 - s2, reach)
        s2_new = edge_map.snap_point(s2, s2 - s1, reach)
        shift = 0.5 * ((s1_new + s2_new) - (s1 + s2))
        s1, s2, s3 = s1_new, s2_new, s3 + shift

    stroke = to_world2(stroke_img)
    if options.straight_axis:
        stroke = stroke[[0, -1]]
    pts = resample_polyline(stroke, options.spacing)
    if len(pts) >= 7 and not options.straight_axis:
        # Hand-drawn strokes wobble; the wobble should not end up in the 3D axis.
        pts = smooth_polyline(pts, 2.0)
    d0 = normalize(pts[min(len(pts) - 1, 4)] - pts[0])
    curved = not options.straight_axis and total_turning(pts) > np.radians(45)
    flat = kind != "rect" and curved and options.flat_curves

    w1, w2, w3 = to_world2(s1), to_world2(s2), to_world2(s3)
    if kind == "circle":
        profile = circle_profile(w1, w2, w3, d0, flip=options.flip_depth, flat=flat)
    elif kind == "rect":
        profile = rect_profile(w1, w2, w3, d0, flip=options.flip_depth)
    elif kind == "free":
        profile = free_profile(w1, w2, w3, d0, options.section or [], flip=options.flip_depth, flat=flat)
    else:
        raise ValueError(f"Unknown primitive kind: {kind}")

    # The sweep starts at the profile center, wherever the stroke began.
    pts = pts - pts[0] + profile.center[:2]
    tan = tangents(pts)

    # The axis lies in a plane (paper section 5, "Curved shapes"): depth
    # changes linearly with image position, z = grad . (p - p0). The plane
    # holds the profile's 3D normal, so straight axes keep the drawn tilt,
    # and a curve that comes back (a mug handle) also comes back in depth.
    # With `flat`, the plane is parallel to the photo, the paper's default
    # assumption for curved parts.
    sin0 = max(float(np.linalg.norm(profile.axis[:2])), MIN_TILT)
    grad = (float(profile.axis[2]) / sin0) * d0

    centers, axes, us, scales, hits = [profile.center.copy()], [profile.axis], [profile.u], [1.0], []
    offset = np.zeros(2)
    for i in range(1, len(pts)):
        d = tan[i]
        axis = normalize(np.array([d[0], d[1], grad @ d]))
        u = rotation_between(axes[-1], axis) @ us[-1]
        u = normalize(u - (u @ axis) * axis)
        n2 = perp(d)

        cxy = pts[i] + (offset @ n2) * n2  # keep the previous sideways correction
        cz = profile.center[2] + grad @ (pts[i] - pts[0])
        scale = scales[-1]

        if snapping and not (options.hold_ends and (i < 2 or i >= len(pts) - 2)):
            v = np.cross(axis, u)
            ring = profile.shape * scale
            side = (ring[:, 0:1] * u[:2] + ring[:, 1:2] * v[:2]) @ n2
            w_pos, w_neg = max(side.max(), 1.0), max(-side.min(), 1.0)
            c_img, n_img = to_image(cxy), to_image(n2)
            factor, shift, h_pos, h_neg = fit_slice(edge_map, c_img, n_img, w_pos, w_neg, options.max_change)
            if h_pos is not None:
                hits.append(c_img + h_pos * n_img)
            if h_neg is not None:
                hits.append(c_img - h_neg * n_img)
            scale *= factor
            cxy = cxy + shift * n2

        offset = cxy - pts[i]
        centers.append(np.array([cxy[0], cxy[1], cz]))
        axes.append(axis)
        us.append(u)
        scales.append(scale)

    centers = np.array(centers)
    scales = _apply_radius_mode(np.array(scales), centers, options.radius_mode)
    if len(centers) >= 7:
        # Snapping recenters each slice on its own; smooth out the jitter.
        centers[:, :2] = smooth_polyline(centers[:, :2], 2.0)
    if options.hold_ends and len(centers) >= 2:
        centers[0, :2] = to_world2(stroke_img[0])
        centers[-1, :2] = to_world2(stroke_img[-1])
        _hold_approach(centers, stroke_img)
        axes, us = _refit_frames(centers, us[0])

    return SweepResult(
        profile=profile,
        centers=centers,
        axes=np.array(axes),
        us=np.array(us),
        scales=scales,
        hits=np.array(hits).reshape(-1, 2),
    )


def _hold_approach(centers, stroke_img):
    """Keep the direction of the first and last stroke segments after smoothing."""
    stroke = np.asarray(stroke_img, float)
    if len(centers) < 3 or len(stroke) < 2:
        return
    start = stroke[1] - stroke[0]
    end = stroke[-1] - stroke[-2]
    for index, direction, sign in ((1, start, 1), (-2, end, -1)):
        if np.linalg.norm(direction) < 1e-6:
            continue
        step = float(np.linalg.norm(centers[index, :2] - centers[index - sign, :2]))
        step = max(step, 1.0)
        centers[index, :2] = centers[index - sign, :2] + sign * to_world2(normalize(direction)) * step


def _refit_frames(centers, u0):
    axes = normalize(np.gradient(centers, axis=0))
    u = np.asarray(u0, float) - (np.asarray(u0, float) @ axes[0]) * axes[0]
    us = [normalize(u)]
    for i in range(1, len(axes)):
        u = rotation_between(axes[i - 1], axes[i]) @ us[-1]
        us.append(normalize(u - (u @ axes[i]) * axes[i]))
    return axes, np.array(us)


def _apply_radius_mode(scales, centers, mode):
    """Size constraints from the paper: constant or linearly changing radius."""
    if mode == "constant":
        return np.full_like(scales, np.median(scales))
    if mode == "linear" and len(scales) >= 2:
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))])
        a, b = np.polyfit(s, scales, 1)
        return np.maximum(a * s + b, 1e-3)
    if len(scales) >= 5:
        # A few missed or wrong edge hits should not dent the surface, and
        # small pixel-level noise should not make it wavy.
        scales = median_filter(scales, size=5, mode="nearest")
        return gaussian_filter1d(scales, 1.5, mode="nearest")
    return scales


def total_turning(pts):
    """Total absolute change of direction along a polyline, in radians."""
    seg = np.diff(pts, axis=0)
    seg = seg[np.linalg.norm(seg, axis=1) > 1e-9]
    if len(seg) < 2:
        return 0.0
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turn = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    return float(np.abs(turn).sum())


def projected_outline(result):
    """Image-space outlines of all slices, (N, K, 2)."""
    return project(result.rings())
