"""A draft of proposed parts, before the artist accepts them (pipeline step E).

Qt-free. A draft holds one region per proposed part, the sweep candidates
fitted to it (best first) and which regions touch. Accepting writes the
chosen sweeps into the model as one undo step. Parts are added largest
first, and a part that touches an already added part comes before one
that does not, so a cap is attached to its bottle rather than the other
way round.
"""

import copy
from dataclasses import dataclass, field

import cv2
import numpy as np

from .attachments import invalidate_attachments, place_attachments, resolve_attachments
from .fitting import Candidate, fit_part, mask_points, principal_directions, straight_section
from .geometry import normalize, perp
from .model import PartSpec, apply_end_depth, attach_depth, mask_to_text, new_part_id
from .sweep import SweepOptions, build_primitive


@dataclass
class ProposedPart:
    id: str
    mask: np.ndarray
    color: int
    candidates: list = field(default_factory=list)  # fitting.Candidate, best first
    chosen: int = 0
    status: str = "ok"  # ok, review, unresolved, excluded
    contacts: list = field(default_factory=list)  # ids of parts this one touches
    fitted: bool = False
    hold_status: bool = False  # a leftover region stays unresolved after fitting
    anchor: tuple = (0.0, 0.0)  # image point for the number label
    kind_override: str = "auto"  # auto, circle, rect
    axis_override: str = "auto"  # auto, straight
    size_override: str = "auto"  # auto, free, constant, linear
    edited: bool = False  # artist moved a handle or drew the strokes; do not re-rank
    prev_status: str = ""  # status to restore when the part is included again
    parent: str = ""  # id of the part this one attaches to
    locked: bool = False
    depth_offset: float = 0.0
    pin_start: bool = False  # axis start stays on the parent while the other end moves
    pin_end: bool = False
    end_depth: list = field(default_factory=lambda: [0.0, 0.0])
    attach_start: dict = field(default_factory=dict)
    attach_end: dict = field(default_factory=dict)

    @property
    def chosen_candidate(self):
        if not self.candidates or not (0 <= self.chosen < len(self.candidates)):
            return None
        return self.candidates[self.chosen]


def label_point(mask):
    """The point deepest inside the region, where its number is drawn."""
    dt = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return float(x), float(y)


def part_caption(part, number):
    """List text: "Part 2 · round section · straight axis · constant size"."""
    if part.status == "excluded":
        return f"Part {number} · excluded"
    if not part.fitted:
        return f"Part {number} · fitting..."
    cand = part.chosen_candidate
    shape = cand.label() if cand is not None else "no sweep"
    if part.status == "review":
        shape += " · review"
    elif part.status == "unresolved":
        shape += " · unresolved"
    if part.locked:
        shape += " · locked"
    return f"Part {number} · {shape}"


@dataclass
class Draft:
    parts: list
    message: str = ""
    shown: dict = field(default_factory=dict)  # part id -> attached SweepResult

    def part(self, part_id):
        return next((p for p in self.parts if p.id == part_id), None)

    def index_of(self, part_id):
        return next((i for i, p in enumerate(self.parts) if p.id == part_id), None)

    @classmethod
    def from_proposals(cls, proposals, model):
        """One proposed part per region. Colors continue the model's palette."""
        start = model.next_color()
        parts = []
        for i, region in enumerate(proposals.regions):
            parts.append(ProposedPart(
                id=new_part_id(),
                mask=region.mask,
                color=start + i,
                status="unresolved" if region.status != "part" else "ok",
                hold_status=region.status != "part",
                anchor=label_point(region.mask),
            ))
        ids = [p.id for p in parts]
        for part, region in zip(parts, proposals.regions):
            part.contacts = [ids[j] for j in region.contacts if j < len(ids)]
        draft = cls(parts, proposals.message)
        draft.assign_parents()
        return draft

    def attachment_order(self):
        """Largest first; then parts that touch an already chosen part."""
        remaining = list(self.parts)
        ordered = []
        while remaining:
            if ordered:
                placed = {p.id for p in ordered}
                touching = [p for p in remaining if any(c in placed for c in p.contacts)]
                pool = touching or remaining
            else:
                pool = remaining
            nxt = max(pool, key=lambda p: int(p.mask.sum()))
            ordered.append(nxt)
            remaining.remove(nxt)
        return ordered

    def fit(self, part, edge_map):
        """Fit one part. Other parts' pixels are not counted against it."""
        others = [p.mask for p in self.parts if p is not part]
        exclude = np.any(others, axis=0) if others else None
        fit = fit_part(part.mask, edge_map, exclude, others=others)
        part.candidates = fit.candidates
        part.fitted = True
        part.edited = False
        if part.status != "excluded" and not part.hold_status:
            part.status = fit.status if fit.candidates else "unresolved"
        self.choose(part)
        self.seat_joins(part, edge_map)
        return fit

    def choose(self, part):
        """Pick the best cached candidate that matches the artist's overrides.

        Returns True when a candidate was chosen. False means the list has
        none and the part should be fitted again.
        """
        if part.edited and part.candidates:
            return True
        matches = [i for i, c in enumerate(part.candidates) if _matches(c, part)]
        if not matches:
            part.chosen = 0
            return False
        part.chosen = matches[0]  # candidates are already best first
        return True

    def apply_override(self, part, edge_map, kind=None, axis=None, size=None):
        """Set shape, axis or size. Uses the cached list, and refits only if it has no match."""
        if kind is not None:
            part.kind_override = kind
        if axis is not None:
            part.axis_override = axis
        if size is not None:
            part.size_override = size
        part.edited = False
        if self.choose(part) and _size_ok(part):
            if part.status not in ("excluded",) and not part.hold_status:
                part.status = "ok" if part.chosen_candidate is not None else "unresolved"
            return
        self.fit(part, edge_map)
        if part.kind_override != "auto" and (
            part.chosen_candidate is None or part.chosen_candidate.kind != part.kind_override
        ):
            forced = synthesize_candidate(part.mask, part.kind_override, edge_map, part.size_override)
            if forced is not None:
                part.candidates = [forced] + list(part.candidates)
                part.chosen = 0
                part.fitted = True
                if part.status not in ("excluded",) and not part.hold_status:
                    part.status = "ok"
        if not _size_ok(part) and part.chosen_candidate is not None and part.size_override != "auto":
            self._rebuild_with_size(part, edge_map)

    def _rebuild_with_size(self, part, edge_map):
        """No cached candidate has this size mode: rebuild the chosen shape with it."""
        base = part.chosen_candidate
        cand = Candidate(
            base.kind, base.s1, base.s2, base.s3, list(base.axis),
            base.straight_axis, part.size_override,
        )
        try:
            cand.result = build_primitive(cand.kind, cand.s1, cand.s2, cand.s3, cand.axis, edge_map, cand.options())
        except ValueError:
            return
        cand.metrics, cand.score = base.metrics, base.score
        part.candidates = [cand] + list(part.candidates)
        part.chosen = 0

    def seat_joins(self, part, edge_map):
        """Attach each end that meets another part, and rebuild that sweep."""
        return resolve_attachments(self, part, edge_map)

    def follow_children(self, part, edge_map):
        """A target moved. Children keep their anchors and meet the new surface."""
        for other in self.parts:
            if other is part or other.locked:
                continue
            used = False
            for name in ("attach_start", "attach_end"):
                att = getattr(other, name) or {}
                if att.get("target") == part.id and att.get("state") == "attached":
                    used = True
            if used:
                resolve_attachments(self, other, edge_map, follow_only=part.id)

    def rebuild(self, part, edge_map):
        """Rebuild the chosen candidate after a handle move. Leaves other parts alone."""
        if part.locked:
            return False
        cand = part.chosen_candidate
        if cand is None:
            return False
        try:
            cand.result = build_primitive(
                cand.kind, cand.s1, cand.s2, cand.s3, cand.axis, edge_map, cand.options(),
            )
        except ValueError:
            return False
        part.edited = True
        if part.status != "excluded":
            part.status = "ok"
            part.hold_status = False
        self.follow_children(part, edge_map)
        return True

    def set_manual(self, part, spec, edge_map):
        """The artist drew the three strokes of an unresolved part."""
        cand = Candidate(
            spec.kind, tuple(spec.s1), tuple(spec.s2), tuple(spec.s3),
            [tuple(p) for p in spec.axis], spec.straight_axis, spec.radius_mode,
        )
        try:
            cand.result = build_primitive(
                cand.kind, cand.s1, cand.s2, cand.s3, cand.axis, edge_map, cand.options(),
            )
        except ValueError:
            return False
        part.candidates = [cand]
        part.chosen = 0
        part.fitted = True
        part.edited = True
        part.hold_status = False
        if part.status != "excluded":
            part.status = "ok"
        return True

    def blocks_accept(self):
        """Accept all waits until every kept part has a sweep."""
        for part in self.parts:
            if part.status == "excluded":
                continue
            if not part.fitted or part.status == "unresolved" or part.chosen_candidate is None:
                return True
        return False

    def assign_parents(self):
        """A part attaches to the largest part it touches that was placed before it."""
        for part in self.parts:
            part.parent = ""
        placed = []
        for part in self.attachment_order():
            choices = [p for p in placed if p.id in part.contacts]
            if choices:
                part.parent = max(choices, key=lambda p: int(p.mask.sum())).id
            placed.append(part)

    def alternative(self, part):
        """For a review part, the best candidate of another shape, or None."""
        chosen = part.chosen_candidate
        if part.status != "review" or chosen is None:
            return None
        return next((c for c in part.candidates if c.kind != chosen.kind and c.result is not None), None)

    def preview_results(self):
        """(results, ids) of the parts that have a sweep, attached in order.

        The cached candidate is copied: attaching moves it in depth, and the
        candidate itself stays as fitted.
        """
        results, ids = [], []
        shown = {}
        for part in self.attachment_order():
            if part.status == "excluded":
                continue
            cand = part.chosen_candidate
            if cand is None or cand.result is None:
                continue
            result = copy.deepcopy(cand.result)
            parent = shown.get(part.parent) if part.parent else None
            attach_depth(result, results, parent=parent)
            results.append(result)
            ids.append(part.id)
            shown[part.id] = result
        pending = [(self.part(i), result) for i, result in zip(ids, results)]
        placed = set()
        for _ in range(len(pending) + 1):
            rest = []
            for part, result in pending:
                if part is None:
                    continue
                targets = []
                for att in (part.attach_start, part.attach_end):
                    target = (att or {}).get("target") or ""
                    if target and (att or {}).get("state") in ("attached", "proposed", "review"):
                        targets.append(target)
                if any(target in shown and target not in placed for target in targets):
                    rest.append((part, result))
                    continue
                place_attachments(result, part, shown)
                if part.depth_offset:
                    result.centers[:, 2] += float(part.depth_offset)
                apply_end_depth(result, part.end_depth)
                placed.add(part.id)
            if not rest:
                break
            pending = rest
        for part, result in pending:
            if part is None or part.id in placed:
                continue
            place_attachments(result, part, shown)
            if part.depth_offset:
                result.centers[:, 2] += float(part.depth_offset)
            apply_end_depth(result, part.end_depth)
        self.shown = shown
        return results, ids

    def accept(self, model, only_id=None):
        """Add the chosen sweeps to the model as one undo step.

        only_id: add just that part. Excluded parts and parts with no sweep
        are skipped. Returns the ids that were added.
        """
        take = []
        for part in self.attachment_order():
            if part.status == "excluded" or part.chosen_candidate is None:
                continue
            if only_id is not None and part.id != only_id:
                continue
            take.append(part)
        if not take:
            return []
        model.checkpoint()
        added = []
        for part in take:
            spec = PartSpec(
                **part.chosen_candidate.spec_fields(),
                id=part.id,
                source="proposed",
                color=part.color,
                mask=mask_to_text(part.mask),
                parent=part.parent,
                locked=part.locked,
                depth_offset=part.depth_offset,
                pin_start=part.pin_start,
                pin_end=part.pin_end,
                end_depth=list(part.end_depth),
                attach_start=copy.deepcopy(part.attach_start),
                attach_end=copy.deepcopy(part.attach_end),
            )
            try:
                model.add_part(spec, record=False)
            except ValueError:
                continue
            added.append(part.id)
        if not added:
            model.history.pop()
            return []
        self.parts = [p for p in self.parts if p.id not in added]
        return added


def synthesize_candidate(mask, kind, edge_map, size="auto"):
    """A sweep of the requested shape when the fitter proposed none.

    The artist can force Round on a box, or Box on a round part. The
    strokes come from the region's own length and width.
    """
    pts = mask_points(mask)
    if len(pts) < 10 or kind not in ("circle", "rect"):
        return None
    sec = straight_section(pts, principal_directions(pts)[0])
    # The extreme ends of a box are its corners, where the section is a point.
    # Start the profile where the region is already wide.
    widths = sec.hi - sec.lo
    wide = np.flatnonzero(widths >= 0.7 * float(np.median(widths)))
    if len(wide) < 2:
        return None
    t_a, t_b = float(sec.ts[wide[0]]), float(sec.ts[wide[-1]])
    ends = (sec.point(t_a), sec.point(t_b))
    near_is_a = ends[0][1] <= ends[1][1]
    near, far = ends if near_is_a else ends[::-1]
    t_near = t_a if near_is_a else t_b
    along = normalize(np.asarray(far, float) - np.asarray(near, float))
    across = perp(along)
    half = 0.5 * float(sec.width(t_near))
    if half < 2.0 or np.linalg.norm(np.asarray(far) - np.asarray(near)) < 8.0:
        return None
    near = np.asarray(near, float)
    if kind == "circle":
        s1, s2 = near + half * across, near - half * across
        s3 = near + max(4.0, 0.35 * half) * along
        mode = "constant" if size == "auto" else size
    else:
        left, right = near - half * across, near + half * across
        depth = max(8.0, 0.35 * float(np.linalg.norm(np.asarray(far) - near)))
        s1, s2, s3 = left, right, right + depth * along
        mode = "constant" if size == "auto" else size
    cand = Candidate(
        kind,
        tuple(float(v) for v in s1),
        tuple(float(v) for v in s2),
        tuple(float(v) for v in s3),
        [tuple(float(v) for v in near), tuple(float(v) for v in far)],
        True,
        mode,
    )
    try:
        cand.result = build_primitive(cand.kind, cand.s1, cand.s2, cand.s3, cand.axis, edge_map, cand.options())
    except ValueError:
        return None
    return cand


def _matches(cand, part):
    if part.kind_override != "auto" and cand.kind != part.kind_override:
        return False
    if part.axis_override == "straight" and not cand.straight_axis:
        return False
    if part.size_override != "auto" and cand.radius_mode != part.size_override:
        return False
    return cand.result is not None


def _size_ok(part):
    cand = part.chosen_candidate
    return cand is not None and (part.size_override == "auto" or cand.radius_mode == part.size_override)


def split_mask(mask, stroke, width=3):
    """Cut a region along a stroke and return the pieces, largest first."""
    cut = mask.astype(np.uint8).copy()
    pts = np.round(np.asarray(stroke, float)).astype(np.int32)
    if len(pts) >= 2:
        cv2.polylines(cut, [pts], False, 0, width)
    n, labels = cv2.connectedComponents(cut, connectivity=8)
    pieces = [labels == i for i in range(1, n)]
    pieces = [p for p in pieces if p.sum() >= 20]
    pieces.sort(key=lambda p: -int(p.sum()))
    return pieces


def paint_mask(mask, points, radius, add):
    """Add to or erase from a region with a round brush."""
    out = mask.astype(np.uint8)
    value = 1 if add else 0
    for x, y in points:
        cv2.circle(out, (int(round(x)), int(round(y))), int(radius), value, -1)
    return out > 0


def refresh_contacts(draft, min_contact=3, edge_map=None):
    """Which regions touch, after a mask edit.

    Unpinned attachments are cleared first, so a join cannot silently move
    to a different part. Fitted parts are matched again when an edge map
    is available.
    """
    kernel = np.ones((3, 3), np.uint8)
    for part in draft.parts:
        part.contacts = []
    for i, a in enumerate(draft.parts):
        if a.status == "excluded":
            continue
        grown = cv2.dilate(a.mask.astype(np.uint8), kernel) > 0
        for b in draft.parts[i + 1:]:
            if b.status == "excluded":
                continue
            if int(np.count_nonzero(grown & b.mask)) >= min_contact:
                a.contacts.append(b.id)
                b.contacts.append(a.id)
    draft.assign_parents()
    for part in draft.parts:
        for name, pinned in (("attach_start", part.pin_start), ("attach_end", part.pin_end)):
            att = getattr(part, name) or {}
            target = att.get("target") or ""
            owner = draft.part(target) if target and hasattr(draft, "part") else None
            stale = owner is None or owner.status == "excluded" or target not in part.contacts
            if att.get("state") not in ("", "free") and (not pinned or stale):
                setattr(part, name, {"state": "free"})
                if name == "attach_start":
                    part.pin_start = False
                else:
                    part.pin_end = False
    if edge_map is not None:
        for part in draft.attachment_order():
            if part.status != "excluded" and part.chosen_candidate is not None:
                draft.seat_joins(part, edge_map)


def reshape_axis(axis, index, point, pin_start, pin_end):
    """Move one axis point. A pinned end stays put unless it is the point being dragged.

    Points between the dragged point and a pinned end follow with a smooth
    falloff, so the sweep stays a curve.
    """
    pts = [np.asarray(p, float) for p in axis]
    n = len(pts)
    if n == 0 or not (0 <= index < n):
        return pts
    hold = set()
    if pin_start and index != 0:
        hold.add(0)
    if pin_end and index != n - 1:
        hold.add(n - 1)
    target = np.asarray(point, float)
    if not hold:
        if index in (0, n - 1):
            pts[index] = target
        else:
            delta = target - pts[index]
            for k in range(n):
                weight = max(0.0, 1.0 - abs(k - index) / 4.0)
                pts[k] = pts[k] + weight * delta
        return pts
    delta = target - pts[index]
    for k in range(n):
        if k in hold:
            continue
        weight = 1.0
        for held in hold:
            span = abs(held - index)
            if span == 0:
                continue
            if (k - index) * (held - index) < 0:
                continue
            dist = abs(k - index)
            weight = 0.0 if dist >= span else min(weight, 1.0 - dist / span)
        pts[k] = pts[k] + weight * delta
    return pts


def end_is_join(part, end, draft):
    """True when this axis end meets the parent part, so it can be pinned."""
    if not part.parent or part.chosen_candidate is None:
        return False
    parent = draft.part(part.parent)
    if parent is None or not parent.mask.any():
        return False
    axis = part.chosen_candidate.axis
    tip = np.asarray(axis[0] if end == 0 else axis[-1], float)
    dist = cv2.distanceTransform((~parent.mask).astype(np.uint8), cv2.DIST_L2, 5)
    x, y = int(round(tip[0])), int(round(tip[1]))
    h, w = dist.shape
    if not (0 <= x < w and 0 <= y < h):
        return False
    radius = 12.0
    result = part.chosen_candidate.result
    if result is not None:
        radii = result.radii()
        radius = float(radii[0] if end == 0 else radii[-1]) + 8.0
    return float(dist[y, x]) <= radius


def axis_handles(cand, count=6):
    """About `count` points along the axis, for dragging."""
    pts = np.asarray(cand.axis, float)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return pts[:1]
    t = np.linspace(0.0, s[-1], count)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)
