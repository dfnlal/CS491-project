"""Synthetic test images with known 3D shapes.

Used by the tests and by tools/make_samples.py. The single-part functions
return the image and the strokes a user would draw on it, so results can
be checked against the true size. The multi-part scenes (bottle_with_cap,
crate, mug_parts, table, sprite_rgba) return a Scene that also has every
part's image region, for checking parts the app finds by itself.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import euler_matrix

BACKGROUND = (235, 235, 235)


@dataclass
class ScenePart:
    name: str
    kind: str  # "circle" or "rect"
    full_mask: np.ndarray  # where the part would be if nothing covered it
    visible_mask: np.ndarray  # what the image shows of it
    strokes: dict
    truth: dict


@dataclass
class Scene:
    image: np.ndarray  # BGR, or BGRA for a sprite
    parts: list
    truth: dict = field(default_factory=dict)

    def part(self, name):
        return next(p for p in self.parts if p.name == name)

    def foreground(self):
        return np.any([p.visible_mask for p in self.parts], axis=0)


def _visible_masks(full_masks):
    """Visible region of each part when later parts are drawn in front."""
    out = []
    for i, m in enumerate(full_masks):
        covered = np.any(full_masks[i + 1:], axis=0) if i + 1 < len(full_masks) else np.zeros_like(m)
        out.append(m & ~covered)
    return out


def cylinder(size=(400, 420), x0=150, x1=250, top=100, bottom=330, b=15):
    """Upright can seen slightly from above. True radius = (x1 - x0) / 2."""
    w, h = size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    cx, a = (x0 + x1) // 2, (x1 - x0) // 2
    cv2.ellipse(img, (cx, bottom), (a, b), 0, 0, 360, (150, 90, 60), -1, cv2.LINE_AA)
    for x in range(x0, x1 + 1):
        shade = 0.6 + 0.4 * np.cos((x - cx) / a * 1.2)
        img[top:bottom, x] = (int(170 * shade), int(110 * shade), int(70 * shade))
    cv2.ellipse(img, (cx, top), (a, b), 0, 0, 360, (210, 160, 120), -1, cv2.LINE_AA)
    strokes = {
        "kind": "circle",
        "s1": (x0, top),
        "s2": (x1, top),
        "s3": (cx, top + b),
        "axis": [(cx, top), (cx, (top + bottom) / 2), (cx, bottom - 10)],
    }
    return img, strokes, {"radius": a, "length": bottom - 10 - top}


def cone(size=(400, 420), top=100, bottom=330, r_top=60, r_bottom=30):
    """Tapered can: radius shrinks linearly from top to bottom."""
    w, h = size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    cx = w // 2
    poly = np.array([[cx - r_top, top], [cx + r_top, top], [cx + r_bottom, bottom], [cx - r_bottom, bottom]])
    cv2.fillPoly(img, [poly.astype(np.int32)], (60, 120, 40), cv2.LINE_AA)
    cv2.ellipse(img, (cx, bottom), (r_bottom, 8), 0, 0, 360, (60, 120, 40), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, top), (r_top, 14), 0, 0, 360, (120, 200, 90), -1, cv2.LINE_AA)
    strokes = {
        "kind": "circle",
        "s1": (cx - r_top, top),
        "s2": (cx + r_top, top),
        "s3": (cx, top + 14),
        "axis": [(cx, top), (cx, bottom - 10)],
    }
    return img, strokes, {"r_top": r_top, "r_bottom": r_bottom, "top": top, "bottom": bottom}


def bent_pipe(size=(500, 420), center=(250, 330), radius=150, thickness=50, start=200, end=340):
    """Tube bent along a circular arc in the image plane. True radius = thickness / 2."""
    w, h = size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    cv2.ellipse(img, center, (radius, radius), 0, start, end, (40, 60, 160), thickness, cv2.LINE_8)
    cx, cy = center
    r_in, r_out = radius - thickness / 2, radius + thickness / 2

    def at(r, deg):
        t = np.radians(deg)
        return (cx + r * np.cos(t), cy + r * np.sin(t))

    s = start + 2
    tangent = np.array([-np.sin(np.radians(s)), np.cos(np.radians(s))])
    mid = np.array(at(radius, s))
    strokes = {
        "kind": "circle",
        "s1": at(r_in, s),
        "s2": at(r_out, s),
        "s3": tuple(mid + 6 * tangent),
        "axis": [at(radius, t) for t in np.linspace(s, end - 3, 40)],
    }
    return img, strokes, {"radius": thickness / 2}


def mug(size=(520, 440), body=(120, 300, 90, 360), handle_center=(300, 225), handle_radius=(70, 80), thickness=28):
    """Mug seen from the side: a can-shaped body and a C-shaped handle on the right.

    The handle strokes start with a fat ellipse (as people tend to draw it)
    to check that the handle still comes out flat, not twisted in depth.
    """
    w, h = size
    x0, x1, top, bottom = body
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    cx, cy = handle_center
    rx, ry = handle_radius
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, -90, 90, (40, 40, 190), thickness, cv2.LINE_AA)
    cv2.rectangle(img, (x0, top), (x1, bottom), (40, 40, 200), -1, cv2.LINE_AA)
    cv2.ellipse(img, ((x0 + x1) // 2, bottom), ((x1 - x0) // 2, 12), 0, 0, 180, (40, 40, 200), -1, cv2.LINE_AA)

    def at(rx_, ry_, deg):
        t = np.radians(deg)
        return np.array([cx + rx_ * np.cos(t), cy + ry_ * np.sin(t)])

    start, end = -70, 70
    inner = at(rx - thickness / 2, ry - thickness / 2, start)
    outer = at(rx + thickness / 2, ry + thickness / 2, start)
    mid = 0.5 * (inner + outer)
    tangent = at(rx, ry, start + 1) - at(rx, ry, start)
    tangent /= np.linalg.norm(tangent)
    strokes = {
        "kind": "circle",
        "s1": tuple(outer),
        "s2": tuple(inner),
        "s3": tuple(mid + 0.6 * (thickness / 2) * tangent),
        "axis": [tuple(at(rx, ry, t)) for t in np.linspace(start, end, 50)],
    }
    return img, strokes, {"radius": thickness / 2, "handle_height": 2 * ry}


def box(size=(420, 440), dims=(120, 150, 80), yaw=35.0, pitch=25.0, center=(210, 230)):
    """Box (width, height, depth) seen from above at an angle.

    The strokes follow two edges of the visible top face, then sweep down
    through the box's center line.
    """
    w, h = size
    W, H, D = dims
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    rot = euler_matrix(pitch, yaw, 0.0)
    cx, cy = center

    def to_img(p):
        q = rot @ np.asarray(p, float)
        return np.array([cx + q[0], cy - q[1]]), q

    signs = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    corner = {s: to_img((s[0] * W / 2, s[1] * H / 2, s[2] * D / 2))[0] for s in signs}
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            normal = np.zeros(3)
            normal[axis] = sign
            n_world = rot @ normal
            if n_world[2] <= 0:
                continue
            quad = [s for s in signs if s[axis] == sign]
            pts = np.array([corner[s] for s in quad])
            hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
            shade = 0.45 + 0.55 * n_world[2]
            faces.append((n_world[2], hull, shade))
    for _, hull, shade in sorted(faces, key=lambda f: f[0]):
        color = (int(80 * shade), int(160 * shade), int(220 * shade))
        cv2.fillPoly(img, [np.round(hull).astype(np.int32)], color, cv2.LINE_AA)

    t0 = corner[(-1, 1, 1)]  # top face, front-left
    t1 = corner[(1, 1, 1)]  # top face, front-right
    t2 = corner[(1, 1, -1)]  # top face, back-right
    top_center = to_img((0, H / 2, 0))[0]
    bottom_center = to_img((0, -H / 2, 0))[0]
    strokes = {
        "kind": "rect",
        "s1": tuple(t0),
        "s2": tuple(t1),
        "s3": tuple(t2),
        "axis": [tuple(top_center), tuple(bottom_center)],
    }
    return img, strokes, {"width": W, "height": H, "depth": D}


def low_contrast(img, keep=0.12):
    """Fade the object into the background, like a white cup on a white wall.

    Edge detection mostly fails on such photos; object selection (AI) is
    meant to help here.
    """
    return (keep * img.astype(float) + (1 - keep) * np.array(BACKGROUND, float)).round().astype(np.uint8)


# --- multi-part scenes ------------------------------------------------------

def bottle_with_cap(size=(420, 480), body=(60, 170, 420), cap=(25, 50), ratio=0.2):
    """Bottle seen slightly from above, with a narrow cap on its top.

    body: (radius, top, bottom); cap: (radius, height). Both rims have the
    same openness (ratio = minor / major axis), so in 3D the cap leans
    exactly as much as the body: it stands straight on it.
    """
    w, h = size
    a, top, bottom = body
    ac, hc = cap
    cx, ctop = w // 2, top - hc
    b, bc = round(a * ratio), round(ac * ratio)

    def draw_body(target, side, rim, line):
        cv2.rectangle(target, (cx - a, top), (cx + a, bottom), side, -1)
        cv2.ellipse(target, (cx, bottom), (a, b), 0, 0, 180, side, -1, line)
        cv2.ellipse(target, (cx, top), (a, b), 0, 0, 360, rim, -1, line)

    def draw_cap(target, side, rim, line):
        cv2.rectangle(target, (cx - ac, ctop), (cx + ac, top), side, -1)
        cv2.ellipse(target, (cx, top), (ac, bc), 0, 0, 180, side, -1, line)
        cv2.ellipse(target, (cx, ctop), (ac, bc), 0, 0, 360, rim, -1, line)

    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    draw_body(img, (60, 120, 40), (120, 200, 90), cv2.LINE_AA)
    draw_cap(img, (40, 40, 190), (100, 100, 240), cv2.LINE_AA)
    full = []
    for draw in (draw_body, draw_cap):
        m = np.zeros((h, w), np.uint8)
        draw(m, 1, 1, cv2.LINE_8)
        full.append(m > 0)
    visible = _visible_masks(full)
    body_part = ScenePart(
        "body", "circle", full[0], visible[0],
        {"kind": "circle", "s1": (cx - a, top), "s2": (cx + a, top), "s3": (cx, top + b), "axis": [(cx, top), (cx, bottom)]},
        {"radius": a, "length": bottom - top},
    )
    cap_part = ScenePart(
        "cap", "circle", full[1], visible[1],
        {"kind": "circle", "s1": (cx - ac, ctop), "s2": (cx + ac, ctop), "s3": (cx, ctop + bc), "axis": [(cx, ctop), (cx, top)]},
        {"radius": ac, "length": hc},
    )
    return Scene(img, [body_part, cap_part])


def _box_corners(center, dims, rot, origin):
    """Image position and depth of a box's 8 corners, keyed by (+-1, +-1, +-1)."""
    out = {}
    for s in [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]:
        q = rot @ (np.asarray(center, float) + np.array(s) * np.asarray(dims, float) / 2)
        out[s] = (np.array([origin[0] + q[0], origin[1] - q[1]]), q[2])
    return out


def _box_strokes(corners, end="top"):
    """The strokes a user would draw for a box: three corners of the face
    at `end`, then the axis from that face's center to the other one's."""
    sy = 1 if end == "top" else -1
    p = {s: corners[s][0] for s in corners}
    near = (p[(-1, sy, 1)] + p[(1, sy, -1)]) / 2
    far = (p[(-1, -sy, 1)] + p[(1, -sy, -1)]) / 2
    return {
        "kind": "rect",
        "s1": tuple(p[(-1, sy, 1)]),
        "s2": tuple(p[(1, sy, 1)]),
        "s3": tuple(p[(1, sy, -1)]),
        "axis": [tuple(near), tuple(far)],
    }


def _render_boxes(size, boxes, rot, origin, last=()):
    """Draw boxes (center, dims, BGR color) given in object space, far ones
    first; the boxes listed in `last` are drawn after all others (a table
    top covers the upper ends of its legs, even of the front ones).

    Returns the image, every box's corners, and its full and visible masks.
    """
    w, h = size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    label = np.zeros((h, w), np.int32)
    corners = [_box_corners(c, d, rot, origin) for c, d, _ in boxes]
    full = [None] * len(boxes)
    order = sorted((i for i in range(len(boxes)) if i not in last), key=lambda i: (rot @ np.asarray(boxes[i][0], float))[2])
    for i in order + list(last):
        m = np.zeros((h, w), np.uint8)
        for axis in range(3):
            for sign in (-1, 1):
                normal = np.zeros(3)
                normal[axis] = sign
                nz = (rot @ normal)[2]
                if nz <= 0:
                    continue
                pts = np.array([corners[i][s][0] for s in corners[i] if s[axis] == sign], np.float32)
                poly = np.round(cv2.convexHull(pts).reshape(-1, 2)).astype(np.int32)
                shade = 0.45 + 0.55 * nz
                cv2.fillPoly(img, [poly], tuple(int(c * shade) for c in boxes[i][2]), cv2.LINE_AA)
                cv2.fillPoly(m, [poly], 1)
        full[i] = m > 0
        label[full[i]] = i + 1
    visible = [label == i + 1 for i in range(len(boxes))]
    return img, corners, full, visible


def crate(size=(440, 460), dims=(160, 110, 120), yaw=30.0, pitch=25.0, center=(220, 240)):
    """A wooden crate (width, height, depth) seen from above at an angle."""
    W, H, D = dims
    img, corners, full, visible = _render_boxes(
        size, [((0, 0, 0), dims, (60, 110, 170))], euler_matrix(pitch, yaw, 0.0), center
    )
    part = ScenePart("crate", "rect", full[0], visible[0], _box_strokes(corners[0]), {"width": W, "height": H, "depth": D})
    return Scene(img, [part])


def mug_parts(size=(520, 440), body=(120, 300, 90, 360), handle_center=(300, 225), handle_radius=(70, 80), thickness=28):
    """The mug from `mug` with the body and the handle as separate parts."""
    img, handle_strokes, truth = mug(size, body, handle_center, handle_radius, thickness)
    w, h = size
    x0, x1, top, bottom = body
    cx = (x0 + x1) // 2
    handle = np.zeros((h, w), np.uint8)
    cv2.ellipse(handle, handle_center, handle_radius, 0, -90, 90, 1, thickness, cv2.LINE_8)
    cup = np.zeros((h, w), np.uint8)
    cv2.rectangle(cup, (x0, top), (x1, bottom), 1, -1)
    cv2.ellipse(cup, (cx, bottom), ((x1 - x0) // 2, 12), 0, 0, 180, 1, -1, cv2.LINE_8)
    handle_vis, body_vis = _visible_masks([handle > 0, cup > 0])  # the body is drawn over the handle
    body_part = ScenePart(
        "body", "circle", cup > 0, body_vis,
        {"kind": "circle", "s1": (x0, top), "s2": (x1, top), "s3": (cx, top + 14), "axis": [(cx, top), (cx, bottom)]},
        {"radius": (x1 - x0) / 2, "length": bottom - top},
    )
    handle_part = ScenePart("handle", "circle", handle > 0, handle_vis, handle_strokes, truth)
    return Scene(img, [body_part, handle_part])


def table(size=(480, 420), top=(220, 16, 140), leg=(14, 120, 14), yaw=25.0, pitch=20.0, center=(240, 200)):
    """A table top on four legs, seen from above at an angle.

    truth["legs"] holds each leg's true center in the table's own frame
    (x right, y up, z toward the front), with the top's center at y = leg
    height / 2 + top thickness / 2 above the legs' centers.
    """
    TW, TH, TD = top
    LW, LH, LD = leg
    top_center = (0.0, LH / 2 + TH / 2, 0.0)
    legs = {
        f"leg_{'f' if sz > 0 else 'b'}{'l' if sx < 0 else 'r'}": (sx * (TW / 2 - LW), 0.0, sz * (TD / 2 - LD))
        for sz in (1, -1) for sx in (-1, 1)
    }
    boxes = [(top_center, top, (70, 130, 190))] + [(c, leg, (45, 85, 135)) for c in legs.values()]
    img, corners, full, visible = _render_boxes(size, boxes, euler_matrix(pitch, yaw, 0.0), center, last=(0,))
    parts = [ScenePart("top", "rect", full[0], visible[0], _box_strokes(corners[0], "top"), {"width": TW, "height": TH, "depth": TD})]
    for k, (name, c) in enumerate(legs.items(), start=1):
        parts.append(ScenePart(name, "rect", full[k], visible[k], _box_strokes(corners[k], "bottom"), {"center": c}))
    return Scene(img, parts, {"width": TW, "top_center": top_center, "legs": legs})


def sprite_rgba():
    """The can from `cylinder` as a sprite: BGRA with a transparent background."""
    img, strokes, truth = cylinder()
    fg = np.any(img != BACKGROUND, axis=2)
    rgba = np.zeros((*fg.shape, 4), np.uint8)
    rgba[fg, :3] = img[fg]
    rgba[..., 3] = fg * 255
    return Scene(rgba, [ScenePart("can", "circle", fg, fg, strokes, truth)])


def can_with_logo(size=(400, 420), x0=150, x1=250, top=100, bottom=330, b=15,
                  logo=(175, 180, 225, 230)):
    """The can from `cylinder` with a bright printed logo on its side.

    The logo is a region of the can, not a separate 3D part: proposing parts
    should leave the can as one piece and the logo as texture.
    """
    img, strokes, truth = cylinder(size, x0, x1, top, bottom, b)
    lx0, ly0, lx1, ly1 = logo
    img[ly0:ly1, lx0:lx1] = (40, 220, 240)
    can = np.any(img != BACKGROUND, axis=2)
    logo_mask = np.zeros(can.shape, bool)
    logo_mask[ly0:ly1, lx0:lx1] = True
    can_part = ScenePart("can", "circle", can, can, strokes, truth)
    # the logo's strokes are unused; it is only here so a fake segmenter can
    # return it as a contained mask
    logo_part = ScenePart(
        "logo", "rect", logo_mask, logo_mask,
        {"kind": "rect", "s1": (lx0, ly0), "s2": (lx1, ly0), "s3": (lx1, ly1), "axis": [(0.5 * (lx0 + lx1), ly0), (0.5 * (lx0 + lx1), ly1)]},
        {"width": lx1 - lx0, "height": ly1 - ly0, "depth": 1},
    )
    return Scene(img, [can_part, logo_part])


SCENES = {
    "bottle_with_cap": bottle_with_cap,
    "crate": crate,
    "mug_parts": mug_parts,
    "table": table,
    "sprite_rgba": sprite_rgba,
}
# can_with_logo is a test fixture for proposals (logo = texture, not a layered
# part), so it is not in SCENES: its two masks overlap on purpose.
