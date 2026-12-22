"""Outlines of parts that can be corrected in any photo, by hand or by the edges (no Qt in here)."""

from dataclasses import replace

import numpy as np

from .multiview import MULTIVIEW_KINDS
from .outline import OUTLINE_KINDS
from .refine import ACROSS, find_outline, find_shift, follow_edges, placed, shown_outline, slice_axis
from .shapes import ellipse_outline


def own_view(spec):
    """The photo a part was made in."""
    return spec.base["view"] if spec.kind == "mv_sweep" else "front"


def shows_base(spec, view):
    """The base is what can be corrected in this photo. If the part was also swept
    here along the edges, it is the line around the whole part instead."""
    return spec.kind == "mv_sweep" and view == spec.base["view"] and not spec.outlines.get(view)


def editable_outline(alignment, spec, result, view):
    """Points (pixels) whose moving changes the part in this photo, or None."""
    if view not in alignment.cameras or spec.kind == "mv_plate":
        return None  # the corners of a flat part are common points; those are moved instead
    if shows_base(spec, view):
        return np.array(spec.base["points"], dtype=float)
    if spec.kind in OUTLINE_KINDS and view == "front":
        return np.array(spec.section, dtype=float)
    if len(spec.outlines.get(view, ())) >= 3 and view in getattr(result, "drawn", {}):
        points = np.array(spec.outlines[view], dtype=float)
        # A corner that was clicked twice would leave a spike behind when it is dragged.
        apart = points[np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 2.0]
        return apart if len(apart) >= 3 else points
    return shown_outline(alignment, result, view, spec.kind in MULTIVIEW_KINDS)


def is_circle(spec, view):
    """The outline in this photo is a circle given by 3 points, not a polygon."""
    return shows_base(spec, view) and spec.base["tool"] == "circle"


def drawn_line(spec, view, points):
    return ellipse_outline(points) if is_circle(spec, view) else np.asarray(points, dtype=float)


def with_outline(spec, view, points):
    """The part with a corrected outline in one photo."""
    points = [[float(x), float(y)] for x, y in points]
    if shows_base(spec, view):
        return replace(spec, base={**spec.base, "points": points})
    if spec.kind in OUTLINE_KINDS and view == "front":
        return replace(spec, section=points)
    return replace(spec, outlines={**spec.outlines, view: points})


def followed(spec, outline):
    """A swept part with the outline that the edges gave it in the photo it was swept in."""
    return replace(spec, outlines={**spec.outlines, spec.sweep["view"]: np.asarray(outline, dtype=float).tolist()})


def without_corrections(spec):
    """The part as it was before outlines were found or corrected in the other photos."""
    if spec.kind in ("mv_box", "mv_round"):
        return spec  # its outlines are what it is made of
    return replace(spec, outlines={})


def _area(alignment, result, view, bent):
    return float(np.prod(np.ptp(shown_outline(alignment, result, view, bent), axis=0)))


def place_photos(alignment, specs, results, edge_maps):
    """MultiView.beside for the photos that share no common point with the
    opposite one: moved sideways until the parts lie on the edges there."""
    out = {}
    known = placed(results)
    for view, other in alignment.assumed.items():
        if view not in edge_maps or not {view, other} <= set(alignment.cameras):
            continue
        parts, done = [], 0.0
        for spec, result, sure in zip(specs, results, known):
            bent = spec.kind in MULTIVIEW_KINDS
            if view in spec.outlines:
                done = max(done, _area(alignment, result, view, bent))  # it lies right already
            # One drawn in this photo moves with it, so it says nothing.
            elif (sure or ACROSS[own_view(spec)][0] == ACROSS[view][0]) and own_view(spec) != view and spec.kind != "mv_plate":
                parts.append((result, bent))
        if sum(_area(alignment, r, view, bent) for r, bent in parts) <= done:
            continue
        shift = find_shift(alignment, view, parts, edge_maps[view])
        if shift is None:
            continue
        x = edge_maps[view].w / 2
        there = alignment.cameras[other].project(np.repeat(alignment.cameras[view].to_world([x, 0.0])[:1], 3))[0]
        out[view] = [x + shift, other, float(there)]
    return out


def fit_part(alignment, spec, result, edge_maps):
    """(part with the outlines that the photos' edges show, photos with a clear
    outline, photos without). Outlines that a body was made from are kept."""
    own, bent, found, unclear = own_view(spec), spec.kind in MULTIVIEW_KINDS, {}, []
    made_from = spec.outlines if spec.kind in ("mv_box", "mv_round") else {}
    for view, edge_map in edge_maps.items():
        axis = slice_axis(result)
        if axis not in (1, ACROSS[view][0]) or (axis != 1 and result.kind == "circle" and spec.kind != "mv_sweep"):
            continue  # seen from its end, or a tube like a handle
        if view == own or view in made_from or view not in alignment.cameras or spec.kind == "mv_plate":
            continue
        # Where a part lies in the photos from the side is only known if it was measured; else it is looked for.
        if spec.kind == "mv_sweep" and ACROSS[view][0] != ACROSS[own][0] and result.measured:
            outline = follow_edges(alignment, result, view, edge_map, bent, ends=view != spec.sweep["view"],
                                   line=spec.sweep["line"] if view == spec.sweep["view"] else None)
        else:
            outline = find_outline(alignment, result, view, edge_map, own, bent)
        if outline is None:
            unclear.append(view)
        else:
            found[view] = outline
    for view, outline in found.items():
        spec = with_outline(spec, view, outline)
    return spec, list(found), unclear
