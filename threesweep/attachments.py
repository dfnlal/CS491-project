"""Surface attachments between rigid sweeps.

Each end of a part is free, a reviewable proposal, or attached to one
target. Two ends may share a target, use different targets, or attach to
nothing. Image contact patches are evidence used while fitting. What is
saved is the target id and a position on that target's section, which
still makes sense after the target moves.
"""

import copy

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import normalize, perp, polyline_length, project, to_world2
from .sweep import build_primitive

ATTACHED = "attached"
PROPOSED = "proposed"
REVIEW = "review"
FREE = "free"


class ContactPatch:
    """One place where two visible regions meet."""

    def __init__(self, a, b, points, tangent, into_a, into_b, strength):
        self.a = a
        self.b = b
        self.points = np.asarray(points, float)
        self.midpoint = self.points.mean(axis=0)
        self.tangent = normalize(tangent)
        along = (self.points - self.midpoint) @ self.tangent
        self.span = float(along.max() - along.min()) if len(along) else 0.0
        self.into = {a: normalize(into_a), b: normalize(into_b)}
        self.strength = float(strength)

    def other(self, part_id):
        if part_id == self.a:
            return self.b
        if part_id == self.b:
            return self.a
        return ""

    def into_target(self, target):
        return self.into.get(target, np.zeros(2))


def contact_patches(parts, edge_map=None):
    """Separate connected meetings of each pair of masks.

    A mug handle produces two patches on the cup. A count of shared pixels
    would only say that the two regions touch.
    """
    patches = []
    usable = [
        p for p in parts
        if p.mask is not None and np.any(p.mask) and getattr(p, "status", "ok") != "excluded"
    ]
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            patches.extend(_pair_patches(a, b, edge_map))
    return patches


def _width(mask):
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    vals = dt[mask]
    return float(np.median(vals) * 2.0) if len(vals) else 4.0


def _pair_patches(a, b, edge_map):
    width = min(_width(a.mask), _width(b.mask))
    gap = max(2, int(round(0.35 * width)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    edge = np.ones((3, 3), np.uint8)
    a_rim = (cv2.dilate(a.mask.astype(np.uint8), edge) > 0) & ~a.mask
    b_rim = (cv2.dilate(b.mask.astype(np.uint8), edge) > 0) & ~b.mask
    near_b = cv2.dilate(b.mask.astype(np.uint8), kernel) > 0
    near_a = cv2.dilate(a.mask.astype(np.uint8), kernel) > 0
    band = (a_rim & near_b) | (b_rim & near_a)
    count, labels = cv2.connectedComponents(band.astype(np.uint8), connectivity=8)
    out = []
    for label in range(1, count):
        ys, xs = np.nonzero(labels == label)
        if len(xs) < 3:
            continue
        pts = np.stack([xs, ys], axis=1).astype(float)
        for cluster in _clusters(pts, max(width, 8.0)):
            if len(cluster) < 3:
                continue
            tangent = _major_axis(cluster)
            origin = cluster[int(np.argmin(np.linalg.norm(cluster - cluster.mean(axis=0), axis=1)))]
            into_a = _into(origin, tangent, a.mask, reach=max(gap + 4, 8))
            into_b = _into(origin, tangent, b.mask, reach=max(gap + 4, 8))
            if into_a is None or into_b is None:
                continue
            strength = _edge_strength(cluster[:, 0].astype(int), cluster[:, 1].astype(int), edge_map)
            out.append(ContactPatch(a.id, b.id, _compact(cluster), tangent, into_a, into_b, strength))
    return out


def _clusters(pts, radius):
    """Group contact pixels that belong to different joins."""
    unused = np.ones(len(pts), bool)
    clusters = []
    radius = float(radius)
    while np.any(unused):
        seed = pts[int(np.argmax(unused))]
        member = unused & (np.linalg.norm(pts - seed, axis=1) <= radius)
        changed = True
        while changed:
            changed = False
            near = np.min(np.linalg.norm(pts[:, None, :] - pts[member][None, :, :], axis=2), axis=1) <= radius
            grown = unused & near
            if int(grown.sum()) > int(member.sum()):
                member = grown
                changed = True
        clusters.append(pts[member])
        unused[member] = False
    return clusters


def _major_axis(pts):
    centered = pts - pts.mean(axis=0)
    if len(pts) < 2:
        return np.array([0.0, 1.0])
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if np.linalg.norm(axis) < 1e-9:
        return np.array([0.0, 1.0])
    return axis


def _into(mid, tangent, mask, reach=8):
    normal = perp(tangent)
    h, w = mask.shape
    for sign in (1.0, -1.0):
        for dist in range(1, int(reach) + 1):
            step = mid + sign * normal * dist
            x, y = int(round(step[0])), int(round(step[1]))
            if 0 <= x < w and 0 <= y < h and mask[y, x]:
                return sign * normal
    return None


def _edge_strength(xs, ys, edge_map):
    if edge_map is None or not len(xs):
        return 1.0
    edges = edge_map.edges
    h, w = edges.shape
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(ok):
        return 0.0
    return float(edges[ys[ok], xs[ok]].mean())


def _compact(pts):
    if len(pts) <= 12:
        return pts
    step = max(len(pts) // 12, 1)
    return pts[::step]


def _wall_normal(mask, patch, into):
    """Estimate the supporting edge from the exposed wall on both sides of a join.

    A segmentation can assign a wedge of the child to the parent right at
    the joint. Only use a wall if both flanks support the same straight line.
    """
    span = patch.span
    if span < 5:
        return into
    x, y = np.rint(patch.midpoint).astype(int)
    reach = int(np.ceil(1.6 * span)) + 2
    x0, y0 = max(0, x - reach), max(0, y - reach)
    roi = mask[y0:y + reach + 1, x0:x + reach + 1].astype(np.uint8)
    edge = roi - cv2.erode(roi, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(edge)
    points = np.column_stack((xs + x0, ys + y0))
    rel = points - patch.midpoint
    along = rel @ patch.tangent
    near = np.abs(rel @ into) <= max(3.0, 0.4 * span)
    flanks = []
    for sign in (-1, 1):
        use = near & (sign * along >= 0.65 * span) & (sign * along <= 1.4 * span)
        flank = points[use]
        if len(flank) < 4 or np.ptp(along[use]) < 0.45 * span:
            return into
        flanks.append(flank)
    wall = np.concatenate(flanks)
    tangent = _major_axis(wall)
    normal = perp(tangent)
    if normal @ into < 0:
        normal = -normal
    origin = wall.mean(axis=0)
    tolerance = max(1.25, 0.04 * span)
    if normal @ into < np.cos(np.radians(15)) or any(
        np.quantile(np.abs((flank - origin) @ normal), 0.9) > tolerance
        or abs(_major_axis(flank) @ tangent) < np.cos(np.radians(9))
        for flank in flanks
    ):
        return into
    return normal


def resolve_attachments(draft, part, edge_map, follow_only=None):
    """Match this part's ends to contact patches and rebuild the sweep.

    The previous strokes are restored when the new sweep cannot be built.
    `follow_only` keeps the current targets and moves the ends to where
    those targets are now.
    """
    cand = part.chosen_candidate
    if cand is None or cand.result is None or len(cand.axis) < 2:
        return False
    saved = _snapshot(part)
    try:
        _preserve_identity(part, cand.axis)
        patches = contact_patches(draft.parts, edge_map)
        if follow_only:
            _follow_target(draft, part, follow_only)
        else:
            _assign_ends(draft, part, patches)
        if not _refit(draft, part, edge_map):
            _restore(part, saved)
            return False
        return True
    except (ValueError, np.linalg.LinAlgError):
        _restore(part, saved)
        return False


def _snapshot(part):
    cand = part.chosen_candidate
    return {
        "axis": [tuple(p) for p in cand.axis],
        "s1": tuple(cand.s1),
        "s2": tuple(cand.s2),
        "s3": tuple(cand.s3),
        "result": copy.deepcopy(cand.result),
        "hold_ends": cand.hold_ends,
        "parent": part.parent,
        "pin_start": part.pin_start,
        "pin_end": part.pin_end,
        "attach_start": copy.deepcopy(part.attach_start),
        "attach_end": copy.deepcopy(part.attach_end),
    }


def _restore(part, saved):
    cand = part.chosen_candidate
    cand.axis = saved["axis"]
    cand.s1, cand.s2, cand.s3 = saved["s1"], saved["s2"], saved["s3"]
    cand.result = saved["result"]
    cand.hold_ends = saved["hold_ends"]
    part.parent = saved["parent"]
    part.pin_start = saved["pin_start"]
    part.pin_end = saved["pin_end"]
    part.attach_start = saved["attach_start"]
    part.attach_end = saved["attach_end"]


def _preserve_identity(part, axis):
    """Keep a pin on the same physical end when a refit reverses the axis."""
    start = part.attach_start.get("at")
    end = part.attach_end.get("at")
    if not start or not end:
        return
    axis = np.asarray(axis, float)
    same = np.linalg.norm(axis[0] - start) + np.linalg.norm(axis[-1] - end)
    flipped = np.linalg.norm(axis[0] - end) + np.linalg.norm(axis[-1] - start)
    if flipped + 1.0 < same:
        part.attach_start, part.attach_end = part.attach_end, part.attach_start
        part.pin_start, part.pin_end = part.pin_end, part.pin_start


def _assign_ends(draft, part, patches):
    cand = part.chosen_candidate
    axis = np.asarray(cand.axis, float)
    radii = cand.result.radii()
    ends = {
        "start": (axis[0], axis[0] - axis[min(3, len(axis) - 1)], float(radii[0])),
        "end": (axis[-1], axis[-1] - axis[max(0, len(axis) - 4)], float(radii[-1])),
    }
    chosen = {}
    for name, (tip, raw_dir, radius) in ends.items():
        if np.linalg.norm(raw_dir) < 1e-6:
            chosen[name] = {"state": FREE}
            continue
        approach = normalize(raw_dir)
        best = None
        second = None
        for patch in patches:
            if part.id not in (patch.a, patch.b):
                continue
            if _crossing(axis, tip, patch.midpoint, radius):
                continue
            scored = _score_end(tip, approach, radius, patch, part.id)
            if scored is None:
                continue
            if not _target_supports(draft, part, scored[2], patch):
                continue
            if best is None or scored[0] > best[0]:
                second = best
                best = scored
            elif second is None or scored[0] > second[0]:
                second = scored
        if best is None:
            chosen[name] = {"state": FREE}
            continue
        score, state, target, patch = best
        if second is not None and second[0] > score - 0.08 and second[2] != target:
            state = REVIEW
        into = _wall_normal(draft.part(target).mask, patch, patch.into_target(target))
        record = {
            "state": state,
            "target": target,
            "seam": patch.midpoint.tolist(),
            "tangent": perp(into).tolist(),
            "into": into.tolist(),
            "span": float(patch.span),
            "score": float(score),
            "at": [float(tip[0]), float(tip[1])],
        }
        if state == REVIEW and second is not None:
            record["alternative"] = second[2]
        chosen[name] = record
    # A pin the artist already set stays on its target.
    for name, pin in (("start", part.pin_start), ("end", part.pin_end)):
        old = part.attach_start if name == "start" else part.attach_end
        if pin and old.get("state") in (ATTACHED, REVIEW, PROPOSED) and old.get("target"):
            chosen[name] = copy.deepcopy(old)
            chosen[name]["state"] = ATTACHED
    part.attach_start = chosen["start"]
    part.attach_end = chosen["end"]
    targets = [a.get("target") for a in (part.attach_start, part.attach_end) if a.get("state") in (ATTACHED, REVIEW, PROPOSED)]
    part.parent = targets[0] if len(set(targets)) == 1 else (targets[0] if targets else "")


def _target_supports(draft, part, target_id, patch):
    """False when this part is the support and the target only ends at the contact.

    A bottle body must not attach to its cap. The cap ends at the contact;
    the body continues past it. Size is used only when both ends meet there.
    """
    target = draft.part(target_id) if hasattr(draft, "part") else None
    if target is None or target.chosen_candidate is None:
        return False
    axis = np.asarray(target.chosen_candidate.axis, float)
    near = min(
        float(np.linalg.norm(axis[0] - patch.midpoint)),
        float(np.linalg.norm(axis[-1] - patch.midpoint)),
    )
    target_ends_here = near <= max(patch.span, 8.0) + 0.5 * patch.span
    if target_ends_here and int(np.count_nonzero(part.mask)) > int(np.count_nonzero(target.mask)):
        return False
    return True


def _crossing(axis, tip, midpoint, radius):
    """True when the curve meets this patch in the middle and continues past it."""
    tip = np.asarray(tip, float)
    midpoint = np.asarray(midpoint, float)
    end_dist = float(np.linalg.norm(tip - midpoint))
    if len(axis) < 2:
        return False
    if len(axis) >= 5:
        middle = axis[2:-2]
        mid_dist = float(np.min(np.linalg.norm(middle - midpoint, axis=1)))
    else:
        # A straight axis has only its ends. The contact is a crossing when it
        # lies beside the segment and away from the end being scored.
        span = axis[-1] - axis[0]
        length = float(np.linalg.norm(span))
        if length < 1e-6:
            return False
        t = float(np.clip(((midpoint - axis[0]) @ span) / (length * length), 0.0, 1.0))
        mid_dist = float(np.linalg.norm(midpoint - (axis[0] + t * span)))
        if t < 0.15 or t > 0.85:
            return False
    return mid_dist + radius < end_dist


def _score_end(tip, approach, radius, patch, part_id):
    target = patch.other(part_id)
    into = patch.into_target(target)
    if np.linalg.norm(into) < 1e-6:
        return None
    dist = float(np.linalg.norm(tip - patch.midpoint))
    limit = max(2.0 * radius, 8.0)
    if dist > limit + 0.5 * patch.span:
        return None
    align = float(np.dot(approach, into))
    if align < 0.15:
        return None
    dist_norm = min(dist / max(radius, 1.0), 2.0) / 2.0
    side = _side_support(tip, approach, radius, patch)
    score = 0.5 * align + 0.3 * (1.0 - dist_norm) + 0.2 * side
    score *= 0.5 + 0.5 * patch.strength
    state = ATTACHED if align >= 0.55 and dist <= limit else REVIEW
    return score, state, target, patch


def _side_support(tip, approach, radius, patch):
    normal = perp(approach)
    hits = 0
    for sign in (-1.0, 1.0):
        sample = tip + sign * radius * normal
        rel = sample - patch.midpoint
        along = abs(float(rel @ patch.tangent))
        across = abs(float(rel @ perp(patch.tangent)))
        if along <= 0.5 * patch.span + radius and across <= radius + 4.0:
            hits += 1
    return hits / 2.0


def _follow_target(draft, part, target_id):
    """Move stored anchors onto the target's current surface. Do not rematch."""
    parent = draft.part(target_id) if hasattr(draft, "part") else None
    result = None if parent is None else parent.chosen_candidate and parent.chosen_candidate.result
    if result is None:
        return
    for name in ("attach_start", "attach_end"):
        att = getattr(part, name)
        if att.get("target") != target_id or att.get("state") != ATTACHED:
            continue
        if "along" not in att:
            continue
        point = section_point(result, att["along"], att.get("around", 0.0))
        image = project(point[None, :])[0]
        att["seam"] = [float(image[0]), float(image[1])]


def _refit(draft, part, edge_map):
    cand = part.chosen_candidate
    active = [name for name in ("start", "end") if (getattr(part, f"attach_{name}") or {}).get("state") in (ATTACHED, REVIEW, PROPOSED)]
    if not active:
        return True
    if cand.straight_axis:
        axis = np.asarray(cand.axis, float).copy()
        radius = float(np.median(cand.result.radii()))
        for name, index in (("start", 0), ("end", -1)):
            att = getattr(part, f"attach_{name}")
            if att.get("state") in (ATTACHED, REVIEW, PROPOSED):
                axis[index] = _end_target(att, radius)[0]
        cand.axis = [tuple(p) for p in axis]
        cand.hold_ends = True
        rebuilt = _build_trial(cand, axis, edge_map)
        if rebuilt is None:
            return False
        cand.result = rebuilt
        _store_surface(draft, part)
        for name, tip in (("start", cand.axis[0]), ("end", cand.axis[-1])):
            att = getattr(part, f"attach_{name}")
            if att.get("state") in (ATTACHED, REVIEW, PROPOSED):
                att["at"] = [float(tip[0]), float(tip[1])]
        return True
    axis = np.asarray(cand.axis, float)
    radii = cand.result.radii()
    radius = float(np.median(radii))
    best = None
    reaches = (2.0, 3.0, 4.0)
    trials = [(reaches[0], reaches[0])]
    if len(active) == 2:
        trials = [(a, b) for a in reaches for b in reaches]
    elif active == ["end"]:
        trials = [(0.0, r) for r in reaches]
    else:
        trials = [(r, 0.0) for r in reaches]
    for reach_a, reach_b in trials:
        moved = _bend(axis, part, radius, reach_a, reach_b)
        if moved is None:
            continue
        trial = _build_trial(cand, moved, edge_map)
        if trial is None:
            continue
        err = _seam_cost(trial, part, radius)
        if best is None or err < best[0]:
            best = (err, moved, trial)
    if best is None:
        return False
    _, moved, trial = best
    delta = moved[0] - axis[0]
    cand.axis = [tuple(p) for p in moved]
    cand.s1 = tuple(np.asarray(cand.s1, float) + delta)
    cand.s2 = tuple(np.asarray(cand.s2, float) + delta)
    cand.s3 = tuple(np.asarray(cand.s3, float) + delta)
    _aim_profile(cand, part)
    cand.hold_ends = True
    cand.result = _build_trial(cand, np.asarray(cand.axis, float), edge_map)
    if cand.result is None:
        return False
    _store_surface(draft, part)
    for name, tip in (("start", cand.axis[0]), ("end", cand.axis[-1])):
        att = getattr(part, f"attach_{name}")
        if att.get("state") in (ATTACHED, REVIEW, PROPOSED):
            att["at"] = [float(tip[0]), float(tip[1])]
    return True


def _bend(axis, part, radius, reach_a, reach_b):
    pts = np.asarray(axis, float).copy()
    length = polyline_length(pts)
    if length < 4.0:
        return None
    start = part.attach_start if reach_a else {"state": FREE}
    end = part.attach_end if reach_b else {"state": FREE}
    targets = {}
    if start.get("state") in (ATTACHED, REVIEW, PROPOSED):
        targets[0] = _end_target(start, radius)
    if end.get("state") in (ATTACHED, REVIEW, PROPOSED):
        targets[len(pts) - 1] = _end_target(end, radius)
    if not targets:
        return pts
    reach = {
        0: min(reach_a * radius, 0.35 * length) if 0 in targets else 0.0,
        len(pts) - 1: min(reach_b * radius, 0.35 * length) if len(pts) - 1 in targets else 0.0,
    }
    if reach[0] + reach[len(pts) - 1] >= length * 0.9:
        return _bend_both(pts, targets, radius)
    out = pts.copy()
    for index, (point, direction) in targets.items():
        _hermite_end(out, index, point, direction, reach[index])
    return out


def _end_target(att, radius):
    seam = np.asarray(att["seam"], float)
    into = normalize(np.asarray(att["into"], float))
    overlap = max(0.15 * radius, 0.2 * radius)
    return seam + overlap * into, into


def _hermite_end(pts, index, point, direction, reach):
    # Work from the tip into the stroke at either end. Keep the far point
    # fixed and match the untouched curve's tangent where the blend ends.
    path = pts if index == 0 else pts[::-1]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    far = min(int(np.searchsorted(distance, reach)), len(path) - 1)
    if far < 2 or distance[far] < 1e-6:
        path[0] = point
        return
    interior = path[far].copy()
    towards_middle = (path[far + 1] - interior if far + 1 < len(path)
                      else interior - path[far - 1])
    chord = np.linalg.norm(interior - point)
    u = (distance[:far] / distance[far])[:, None]
    start_tangent = -normalize(direction)
    path[:far] = ((1 + 2*u) * (1-u)**2 * point + u * (1-u)**2 * chord * start_tangent
                  + u**2 * (3-2*u) * interior + u**2 * (u-1) * chord * normalize(towards_middle))
    # The sweep derives its terminal frame from the first discrete segment.
    step = np.linalg.norm(path[1] - point)
    path[1] = point + step * start_tangent


def _bend_both(pts, targets, radius):
    n = len(pts)
    if n < 4 or 0 not in targets or n - 1 not in targets:
        out = pts.copy()
        for index, (point, direction) in targets.items():
            _hermite_end(out, index, point, direction, radius * 2.0)
        return out
    interior = pts[1:-1].copy()
    start_point, start_dir = targets[0]
    end_point, end_dir = targets[n - 1]

    def pack(block):
        return block.reshape(-1)

    def unpack(vec):
        whole = pts.copy()
        whole[0] = start_point
        whole[-1] = end_point
        whole[1:-1] = vec.reshape(-1, 2)
        return whole

    def residual(vec):
        whole = unpack(vec)
        stay = (whole[1:-1] - interior).reshape(-1) / max(radius, 1.0)
        smooth = np.diff(whole, n=2, axis=0).reshape(-1) / max(radius, 1.0)
        a0 = normalize(whole[1] - whole[0]) - normalize(start_dir)
        a1 = normalize(whole[-1] - whole[-2]) - normalize(end_dir)
        return np.concatenate([stay, smooth, a0, a1])

    bound = np.maximum(radius, 4.0)
    lower = pack(interior - bound)
    upper = pack(interior + bound)
    solved = least_squares(residual, pack(interior), bounds=(lower, upper), max_nfev=40)
    return unpack(solved.x)


def _aim_profile(cand, part):
    att = part.attach_start
    if att.get("state") not in (ATTACHED, REVIEW, PROPOSED):
        return
    tip = np.asarray(cand.axis[0], float)
    into = normalize(np.asarray(att["into"], float))
    across = perp(into)
    radius = float(np.linalg.norm(np.asarray(cand.s2, float) - np.asarray(cand.s1, float)) * 0.5)
    if radius < 1.0:
        return
    cand.s1 = tuple(tip + radius * across)
    cand.s2 = tuple(tip - radius * across)
    cand.s3 = tuple(tip - 0.6 * radius * into)


def _build_trial(cand, axis, edge_map):
    options = cand.options()
    options.hold_ends = True
    try:
        return build_primitive(cand.kind, cand.s1, cand.s2, cand.s3, [tuple(p) for p in axis], edge_map, options)
    except ValueError:
        return None


def _seam_cost(result, part, radius):
    cost = 0.0
    rings = project(result.rings())
    for name, index in (("start", 0), ("end", -1)):
        att = getattr(part, f"attach_{name}")
        if att.get("state") not in (ATTACHED, REVIEW, PROPOSED):
            continue
        seam = np.asarray(att["seam"], float)
        tangent = normalize(np.asarray(att["tangent"], float))
        into = normalize(np.asarray(att["into"], float))
        half = 0.5 * float(att.get("span") or (2.0 * radius))
        sides = _ring_sides(rings[index], into)
        for side in sides:
            rel = side - seam
            along = abs(float(rel @ tangent))
            across = abs(float(rel @ perp(tangent)))
            cost += max(0.0, along - half) + across
        center = project(result.centers[index:index + 1] if index == 0 else result.centers[-1:])[0]
        approach = center - project(result.centers[1:2] if index == 0 else result.centers[-2:-1])[0]
        if np.linalg.norm(approach) > 1e-6:
            cost += radius * (1.0 - float(np.dot(normalize(approach), into)))
    return cost / max(radius, 1.0)


def _ring_sides(ring, into):
    normal = perp(normalize(into))
    rel = (ring - ring.mean(axis=0)) @ normal
    return ring[int(np.argmax(rel))], ring[int(np.argmin(rel))]


def _store_surface(draft, part):
    for name in ("attach_start", "attach_end"):
        att = getattr(part, name)
        if att.get("state") not in (ATTACHED, REVIEW, PROPOSED) or not att.get("target"):
            continue
        parent = draft.part(att["target"]) if hasattr(draft, "part") else None
        result = None if parent is None or parent.chosen_candidate is None else parent.chosen_candidate.result
        if result is None:
            continue
        child = part.chosen_candidate.result
        prefer = float(child.centers[0 if name == "attach_start" else -1, 2])
        along, around = surface_parameters(
            result, np.asarray(att["seam"], float), np.asarray(att["into"], float), prefer,
        )
        att["along"] = float(along)
        att["around"] = float(around)
        att["face"] = ""


def surface_parameters(parent, seam, into, prefer_z=0.0):
    """Position on the parent's section that projects to the seam."""
    centers = project(parent.centers)
    k = int(np.argmin(np.linalg.norm(centers - seam, axis=1)))
    along = _along(parent.centers, k)
    around = _around(parent, k, seam, into, prefer_z)
    return along, around


def _along(centers, index):
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))])
    if lengths[-1] < 1e-6:
        return 0.0
    return float(lengths[index] / lengths[-1])


def _around(parent, index, seam, into, prefer_z=0.0):
    shape = parent.profile.shape
    best_j, best = 0, None
    center = parent.centers[index]
    axis = parent.axes[index]
    u = parent.us[index]
    v = np.cross(axis, u)
    scale = float(parent.scales[index])
    outward = -normalize(into)
    for j, (a, b) in enumerate(shape):
        world = center + scale * (a * u + b * v)
        image = project(world[None, :])[0]
        err = float(np.linalg.norm(image - seam))
        radial = image - project(center[None, :])[0]
        agree = 0.0
        if np.linalg.norm(radial) > 1e-6:
            agree = float(np.dot(normalize(radial), outward))
        # Front and back of a silhouette project to the same pixel. Stay near
        # the sweep plane unless the image clearly asks for another depth.
        score = err - 8.0 * agree + 0.5 * abs(float(world[2]) - float(prefer_z))
        if best is None or score < best:
            best, best_j = score, j
    return best_j / max(len(shape), 1)


def section_point(parent, along, around, overlap=0.0):
    """World point on the outer wall, moved `overlap` pixels into the wall."""
    centers = parent.centers
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))])
    if len(centers) < 2 or lengths[-1] < 1e-6:
        index, frac = 0, 0.0
    else:
        dist = float(along) * lengths[-1]
        index = int(np.searchsorted(lengths, dist, side="right") - 1)
        index = min(max(index, 0), len(centers) - 2)
        span = max(lengths[index + 1] - lengths[index], 1e-6)
        frac = float(np.clip((dist - lengths[index]) / span, 0.0, 1.0))
    def mix(arr):
        return (1.0 - frac) * arr[index] + frac * arr[min(index + 1, len(arr) - 1)]
    center = mix(centers)
    axis = normalize(mix(parent.axes))
    u = normalize(mix(parent.us))
    u = normalize(u - (u @ axis) * axis)
    v = np.cross(axis, u)
    scale = float(mix(parent.scales))
    shape = parent.profile.shape
    j = float(around) * len(shape)
    j0 = int(np.floor(j)) % len(shape)
    j1 = (j0 + 1) % len(shape)
    t = j - np.floor(j)
    local = (1.0 - t) * shape[j0] + t * shape[j1]
    radial = local[0] * u + local[1] * v
    length = float(np.linalg.norm(radial))
    if length < 1e-6:
        return center
    inset = min(overlap, 0.45 * length)
    return center + (length - inset) / length * radial


def place_attachments(result, spec, parents, hollow=False, wall=0.15):
    """Move attached ends onto their targets. `parents` maps id to SweepResult.

    XY stays on the fitted stroke. Depth comes from the target surface, so
    two supports can sit at different depths. A small overlap avoids a crack.
    """
    ends = []
    for name, index in (("attach_start", 0), ("attach_end", -1)):
        att = getattr(spec, name, None) or {}
        if att.get("state") not in (ATTACHED, PROPOSED, REVIEW) or "along" not in att:
            continue
        parent = parents.get(att.get("target", ""))
        if parent is None:
            continue
        # A cap sitting on a bottle meets the end. Depth for that stack is
        # attach_depth. A handle or a bar meets the side of its target.
        into = np.asarray(att.get("into", [0.0, 0.0]), float)
        axis_img = project(parent.centers[-1][None, :])[0] - project(parent.centers[0][None, :])[0]
        if np.linalg.norm(into) > 1e-6 and np.linalg.norm(axis_img) > 1e-6:
            if abs(float(np.dot(normalize(into), normalize(axis_img)))) > 0.75:
                continue
        radius = float(parent.radii()[int(round(att["along"] * (len(parent.centers) - 1)))])
        child_r = float(result.radii()[index])
        overlap = 0.2 * child_r
        if hollow:
            overlap = min(overlap, max(wall * radius, 0.05 * radius))
        point = section_point(parent, att["along"], att.get("around", 0.0), overlap)
        ends.append((index, point))
    if not ends:
        return
    for index, point in ends:
        result.centers[index, 2] = point[2]
    if len(ends) == 2:
        z0, z1 = ends[0][1][2], ends[1][1][2]
        lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(result.centers, axis=0), axis=1))])
        if lengths[-1] > 1e-6:
            t = lengths / lengths[-1]
            result.centers[:, 2] = (1.0 - t) * z0 + t * z1
    elif len(ends) == 1:
        index, point = ends[0]
        result.centers[index, 2] = point[2]


def occluded_samples(points, occluders):
    """True where a 3D sample is behind another part's outer surface.

    Being inside that part's image mask is not enough: a foreground part
    may overlap it in the photo.
    """
    points = np.asarray(points, float)
    hidden = np.zeros(len(points), bool)
    if not len(points) or not occluders:
        return hidden
    images = project(points)
    for parent in occluders:
        if parent is None:
            continue
        centers = project(parent.centers)
        for i, (image, world) in enumerate(zip(images, points)):
            k = int(np.argmin(np.linalg.norm(centers - image, axis=1)))
            radius = float(parent.radii()[k])
            if np.linalg.norm(image - centers[k]) > radius + 2.0:
                continue
            if world[2] < parent.centers[k, 2] - 1.0:
                hidden[i] = True
    return hidden


def remember_surface(draft, part):
    """Store parent-local coordinates for the seams the artist just moved."""
    _store_surface(draft, part)


def invalidate_attachments(draft, part_id):
    """Drop joins that pointed at a part which was removed or whose mask changed."""
    for part in draft.parts:
        for name in ("attach_start", "attach_end"):
            att = getattr(part, name) or {}
            if att.get("target") == part_id:
                setattr(part, name, {"state": FREE})
                if name == "attach_start":
                    part.pin_start = False
                else:
                    part.pin_end = False
        targets = [a.get("target") for a in (part.attach_start, part.attach_end) if a.get("target")]
        if part.parent == part_id or (part.parent and part.parent not in targets and not targets):
            part.parent = targets[0] if targets else ""
