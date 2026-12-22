"""A photo plus the parts modeled on it.

Parts are stored as the user's strokes and options, not as meshes, so a
project file stays small and every part can be rebuilt (e.g. after
changing the edge sensitivity).
"""

import base64
import copy
import json
import uuid
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .atlas import build_atlas
from .depth import should_flip
from .edges import EdgeMap, load_image_alpha
from .gameready import LOD_LEVELS, lod_args, part_colliders
from .geometry import normalize, rotation_between
from .multiview import MULTIVIEW_KINDS, PLATE_THICKNESS, MultiView
from .files import write_text_safely
from .mesh import part_mesh, transform_vertices
from .attachments import place_attachments
from .sweep import SweepOptions, build_primitive
from .texture import filled_texture

PROJECT_VERSION = 2
UNDO_LIMIT = 50


def new_part_id():
    return uuid.uuid4().hex[:8]


def mask_to_text(mask):
    """Mask as a base64 PNG, small enough to keep inside the project file."""
    return base64.b64encode(cv2.imencode(".png", mask.astype(np.uint8) * 255)[1].tobytes()).decode("ascii")


def mask_from_text(text):
    mask = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("the saved object selection is damaged")
    return mask > 127


@dataclass
class PartSpec:
    kind: str  # "circle", "rect", "free", or "plate" / "lathe" (see outline.py)
    s1: list
    s2: list
    s3: list
    axis: list = field(default_factory=list)  # axis stroke, image pixels
    straight_axis: bool = False
    radius_mode: str = "free"
    flip_depth: bool = False
    flat_curves: bool = True
    section: list = field(default_factory=list)  # free-form cross-section (control points) or outline (image pixels)
    # parts measured from several photos (kind "mv_...", see multiview.py)
    outlines: dict = field(default_factory=dict)  # view -> outline, pixels of that photo (any part can have them)
    base: dict = field(default_factory=dict)  # "mv_sweep": the photo, tool and points of the base, see shapes.py
    sweep: dict = field(default_factory=dict)  # and the photo and the two ends of the drag
    region: str = ""  # where the part was found in the photo (mask_to_text), its sides follow this outline
    corners: list = field(default_factory=list)  # ids of common points, in order around a flat part
    thickness: float = PLATE_THICKNESS  # of a flat part, as a fraction of its size
    # 3D edits made after modeling, applied around the part's own center
    translate: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotate: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # degrees
    scale: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    # hollow parts (e.g. the inside of a cup)
    hollow: bool = False
    wall: float = 0.15  # wall and floor thickness, as a fraction of the radius
    open_end: str = "start"  # "start": the end where the profile was drawn; or "end"
    # identity, kept in the project file so a part stays the same part
    id: str = field(default_factory=new_part_id)
    source: str = "manual"  # "manual" (drawn) or "proposed" (suggested by the app)
    color: int = -1  # palette index, fixed when the part is added
    mask: str = ""  # the part's image region (mask_to_text), "" for drawn parts
    parent: str = ""  # id of the part it is attached to
    locked: bool = False
    depth_offset: float = 0.0  # extra depth after attachment, from a side-view drag
    pin_start: bool = False  # the axis start stays put while the other end is dragged
    pin_end: bool = False
    end_depth: list = field(default_factory=lambda: [0.0, 0.0])  # extra depth at each axis end
    hold_ends: bool = False
    # one attachment per endpoint: free, proposed, review, or attached
    attach_start: dict = field(default_factory=dict)
    attach_end: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        """Ignores keys this version does not know, e.g. from a newer file."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def hollow_args(self):
        return (self.wall, self.open_end) if self.hollow else None

    def reset_edits(self):
        self.translate, self.rotate, self.scale = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    def options(self):
        return SweepOptions(
            section=self.section,
            straight_axis=self.straight_axis,
            radius_mode=self.radius_mode,
            flip_depth=self.flip_depth,
            flat_curves=self.flat_curves,
            hold_ends=self.hold_ends,
        )

    def to_dict(self):
        d = asdict(self)
        d["section"] = [[float(x), float(y)] for x, y in d["section"]]
        for key in ("s1", "s2", "s3"):
            d[key] = [float(x) for x in d[key]]
        d["axis"] = [[float(x), float(y)] for x, y in d["axis"]]
        for key in ("translate", "rotate", "scale", "end_depth"):
            d[key] = [float(x) for x in d[key]]
        d["outlines"] = {v: [[float(x), float(y)] for x, y in p] for v, p in self.outlines.items()}
        if self.kind not in MULTIVIEW_KINDS:  # projects with one photo stay readable for versions without multi-view
            for key in ("corners", "thickness"):
                del d[key]
            if not d["outlines"]:
                del d["outlines"]
        if self.kind != "mv_sweep":
            del d["base"], d["sweep"]
        if not self.region:
            del d["region"]
        return d


class Model:
    def __init__(self):
        self.multiview = MultiView()
        self._atlas = None
        self.image = None
        self.image_path = None
        self.edge_map = None
        self.mask = None
        self._guided = {}  # region of a part -> (edge map, the same with that region), see edges_for
        self.fill_texture = True
        self.back_texture = "repeat"  # see mesh.back_to_front
        self.sensitivity = 1.0
        self.alpha = None  # the image's own transparency, if it has one
        self.specs = []
        self.results = []
        self.failed = []  # ids of parts the last rebuild could not rebuild
        self.history = []  # part lists before each undoable action

    @property
    def image_size(self):
        h, w = self.image.shape[:2]
        return w, h

    def load_image(self, path, sensitivity=None):
        self.image, self.alpha = load_image_alpha(path)
        self.image_path = str(Path(path).resolve())
        self.specs, self.results, self.history = [], [], []
        self.mask = None
        self.multiview = MultiView()
        self.set_sensitivity(self.sensitivity if sensitivity is None else sensitivity)

    def set_sensitivity(self, sensitivity):
        self.sensitivity = float(sensitivity)
        self.edge_map = EdgeMap(self.image, sensitivity=self.sensitivity, mask=self.mask)
        self.rebuild()

    def set_mask(self, mask):
        """Use an accepted object selection (or None) for edge snapping."""
        if mask is not None and mask.shape != self.image.shape[:2]:
            raise ValueError("the object selection does not fit this photo")
        self.mask = mask
        self.set_sensitivity(self.sensitivity)

    def edges_for(self, spec):
        """The edges this part snaps to: its own outline first, if that was found."""
        if not spec.region or self.edge_map is None:
            return self.edge_map
        source, guided = self._guided.pop(spec.region, (None, None))
        if source is not self.edge_map:  # new, or the sensitivity has changed
            mask, guided = mask_from_text(spec.region), self.edge_map
            if mask.shape == self.image.shape[:2]:
                inside = mask if self.mask is None else mask & self.mask  # nothing outside what the user selected
                if inside.sum() > 0.5 * mask.sum():
                    guided = self.edge_map.with_mask(inside)
        self._guided[spec.region] = self.edge_map, guided
        while len(self._guided) > 4:  # the ones used last; each is as large as the photo
            del self._guided[next(iter(self._guided))]
        return guided

    def build(self, spec):
        if spec.kind in MULTIVIEW_KINDS:
            return self.multiview.build(spec)
        result = build_primitive(spec.kind, spec.s1, spec.s2, spec.s3, spec.axis, self.edges_for(spec), spec.options())
        return self.multiview.refine(result, spec.outlines)

    def add_part(self, spec, record=True):
        """Build and attach a new part. record=False when the caller has
        already saved an undo step, e.g. for several parts added at once."""
        result = self.build(spec)
        self._attach(spec, result, {s.id: r for s, r in zip(self.specs, self.results)}, self.results)
        if record:
            self.checkpoint()
        if spec.color < 0:
            spec.color = self.next_color()
        self.specs.append(spec)
        self.results.append(result)
        return result

    def next_color(self):
        return max((s.color for s in self.specs), default=-1) + 1

    def index_of(self, part_id):
        return next((i for i, s in enumerate(self.specs) if s.id == part_id), None)

    def update_part(self, part_id, spec):
        """Replace a part's spec. Returns None, or the reason it could not
        be built; then the part keeps its previous spec and shape."""
        i = self.index_of(part_id)
        if i is None:
            return "no such part"
        if self.specs[i].locked:
            return "this part is locked"
        try:
            self.build(spec)
        except ValueError as err:
            return str(err)
        self.checkpoint()
        spec.id = part_id
        spec.locked = self.specs[i].locked
        self.specs = self.specs[:i] + [spec] + self.specs[i + 1:]
        self.rebuild([part_id])
        return None

    # --- undo --------------------------------------------------------------

    def checkpoint(self):
        """Remember the part list before an action, so undo can restore it.

        Actions that change a part replace its spec instead of editing it,
        so the stored list still holds the old specs. 3D edits made in the
        3D view change the spec itself and are not undone.
        """
        self.history.append((list(self.specs), list(self.results)))
        del self.history[:-UNDO_LIMIT]

    def can_undo(self):
        return bool(self.history)

    def undo(self):
        if not self.history:
            return False
        self.specs, self.results = (list(x) for x in self.history.pop())
        self.rebuild()
        return True

    def depth_suggestions(self, nearness):
        """Indices of the parts that the depth map says lean the other way.

        A flip that leaves the finished model the same (e.g. a single upright
        cylinder, which is stood upright either way) is not suggested.
        """
        flips = []
        for i, spec in enumerate(self.specs):
            alt_spec = replace(spec, flip_depth=not spec.flip_depth)
            try:
                flipped = self.build(alt_spec)
            except ValueError:
                continue
            if should_flip(self.build(spec), flipped, nearness) and self._flip_changes_model(i, alt_spec):
                flips.append(i)
        return flips

    def _flip_changes_model(self, i, alt_spec, tolerance=0.02):
        other = copy.copy(self)
        other.specs = self.specs[:i] + [alt_spec] + self.specs[i + 1:]
        other.rebuild()
        if len(other.results) != len(self.results):
            return True
        now, alt = self.part_mesh(i).vertices, other.part_mesh(i).vertices
        now, alt = now - now.mean(axis=0), alt - alt.mean(axis=0)
        gap = max(cKDTree(alt).query(now)[0].max(), cKDTree(now).query(alt)[0].max())
        return gap > tolerance * np.ptp(now, axis=0).max()

    def flip_parts(self, indices):
        self.checkpoint()
        self.specs = [replace(s, flip_depth=not s.flip_depth) if i in indices else s for i, s in enumerate(self.specs)]
        self.rebuild()

    def remove_last(self):
        if self.specs:
            self.checkpoint()
            self.specs, self.results = self.specs[:-1], self.results[:-1]

    def clear(self):
        if self.specs:
            self.checkpoint()
        self.specs, self.results = [], []

    def rebuild(self, changed_ids=None):
        """Rebuild parts, e.g. after the edges changed.

        changed_ids: rebuild only those parts and the parts attached to
        them. None rebuilds every unlocked part. A locked part keeps its
        previous shape. A part that cannot be built any more keeps its
        previous shape and is listed in `failed`. Only a part that never
        had a shape (e.g. from a damaged project file) is dropped.
        """
        previous = {s.id: r for s, r in zip(self.specs, self.results)}
        need = None if changed_ids is None else self._with_dependants(changed_ids)
        built, self.failed = {}, []
        for spec in self._parent_first():
            keep = spec.id in previous and (
                spec.locked or (need is not None and spec.id not in need)
            )
            if keep:
                built[spec.id] = previous[spec.id]
                continue
            try:
                result = self.build(spec)
            except ValueError:
                self.failed.append(spec.id)
                result = previous.get(spec.id)
                if result is None:
                    continue
            else:
                earlier = [built[s.id] for s in self.specs if s.id in built]
                self._attach(spec, result, built, earlier)
            built[spec.id] = result
        self.specs = [s for s in self.specs if s.id in built]
        self.results = [built[s.id] for s in self.specs]

    def _attach(self, spec, result, built, earlier):
        parent = built.get(spec.parent) if spec.parent else None
        attach_depth(result, earlier, parent=parent)
        place_attachments(result, spec, built, hollow=spec.hollow, wall=spec.wall)
        if spec.depth_offset:
            result.centers[:, 2] += float(spec.depth_offset)
        apply_end_depth(result, spec.end_depth)

    def _with_dependants(self, changed_ids):
        need = set(changed_ids)
        grew = True
        while grew:
            grew = False
            for spec in self.specs:
                if spec.id in need:
                    continue
                if any(target in need for target in self._targets(spec)):
                    need.add(spec.id)
                    grew = True
        return need

    def _targets(self, spec):
        found = []
        if spec.parent:
            found.append(spec.parent)
        for att in (spec.attach_start, spec.attach_end):
            target = (att or {}).get("target") or ""
            if target and (att or {}).get("state") in ("attached", "proposed", "review"):
                found.append(target)
        return found

    def _parent_first(self):
        remaining = list(self.specs)
        ordered, placed = [], set()
        ids = {s.id for s in self.specs}
        while remaining:
            ready = [
                s for s in remaining
                if all(target in placed or target not in ids for target in self._targets(s))
            ]
            if not ready:
                ready = list(remaining)
            for spec in ready:
                ordered.append(spec)
                placed.add(spec.id)
                remaining.remove(spec)
        return ordered

    def atlas(self):
        """Texture made from several photos, or None with just one (see atlas.py)."""
        # Results are replaced whenever strokes, marks or photos change; 3D edits keep them.
        key = (list(map(id, self.results)), dict(self.multiview.photos), self.fill_texture)
        if self._atlas is None or self._atlas[0] != key:
            self._atlas = (key, build_atlas(self), list(self.results))  # kept, so that no id is used again
        return self._atlas[1]

    def texture_image(self):
        atlas = self.atlas()
        return self.front_texture() if atlas is None else atlas.image

    def front_texture(self):
        """The photo as used for the texture: background near the parts
        repainted, unless the user keeps the original (FR21)."""
        if not self.fill_texture:
            return self.image
        return filled_texture(self.image, self.results, self.mask)

    def part_name(self, i):
        names = {"circle": "cylinder", "rect": "cuboid", "free": "freeform"}
        measured = {"mv_round": "round", "mv_box": "box", "mv_plate": "plate", "mv_sweep": "sweep"}
        name = {"plate": "plate", "lathe": "round", **measured}.get(self.specs[i].kind) or names[self.results[i].kind]
        return f"part_{i}_{name}"

    def part_title(self, i):
        """Name of a part for people; part_name is the one in exported files."""
        names = {"circle": "Cylinder", "rect": "Cuboid", "free": "Free-form", "plate": "Flat outline", "lathe": "Round outline",
                 "mv_round": "Round body", "mv_box": "Box body", "mv_plate": "Flat part", "mv_sweep": "Swept base"}
        return f"{i + 1}. {names[self.specs[i].kind]}"

    def set_section(self, i, section):
        """Give a free-form part another cross-section. Raises ValueError,
        and changes nothing, when the part cannot be built with it."""
        spec = replace(self.specs[i], section=[list(p) for p in section])
        self.build(spec)
        self.specs = self.specs[:i] + [spec] + self.specs[i + 1:]
        self.rebuild()

    def level_rotation(self):
        """Rotation that stands the object upright (see `upright_rotation`)."""
        if any(r.measured for r in self.results):
            return np.eye(3)  # level photos, and every part is measured in the same space
        return upright_rotation(self.results)

    def place(self, points, i):
        """Points of part i (camera space) -> model space: stood upright, then
        the part's own 3D edits applied around its center."""
        return self._place(points, i, self.level_rotation())

    def part_mesh(self, i, lod=0):
        """Mesh of part i at detail level lod (0 = full, see gameready.LOD_LEVELS)."""
        r = self.results[i]
        extra = lod_args(r, LOD_LEVELS[lod]) if lod else {}
        rot = self.level_rotation()
        atlas = self.atlas()
        if atlas is not None:
            return atlas.part_mesh(
                r, self.part_name(i), self.specs[i].kind, place=lambda v: self._place(v, i, rot),
                hollow=self.specs[i].hollow_args(), back=self.back_texture, **extra,
            )
        return part_mesh(
            r, self.part_name(i), self.image_size, place=lambda v: self._place(v, i, rot),
            hollow=self.specs[i].hollow_args(), back=self.back_texture, **extra,
        )

    def _place(self, points, i, rot):
        s, r = self.specs[i], self.results[i]
        return transform_vertices(points @ rot.T, s.translate, s.rotate, s.scale, pivot=rot @ r.pivot())

    def part_meshes(self, lod=0):
        return [self.part_mesh(i, lod) for i in range(len(self.results))]

    def triangle_count(self, lod=0):
        return sum(len(m.faces) for m in self.part_meshes(lod))

    def colliders(self):
        rot = self.level_rotation()
        out = []
        for i, r in enumerate(self.results):
            out += part_colliders(
                r, self.part_name(i), place=lambda v, i=i: self._place(v, i, rot), hollow=self.specs[i].hollow_args()
            )
        return out

    def save(self, path):
        path = Path(path)

        def reference(photo):
            try:
                return str(Path(photo).relative_to(path.parent.resolve()))
            except ValueError:
                return str(photo)

        image_ref = reference(self.image_path)
        data = {
            "version": PROJECT_VERSION,
            "image": image_ref,
            "sensitivity": self.sensitivity,
            "fill_texture": self.fill_texture,
            "back_texture": self.back_texture,
            "parts": [s.to_dict() for s in self.specs],
        }
        if self.mask is not None:
            data["mask"] = mask_to_text(self.mask)
        if self.multiview:
            data["multiview"] = self.multiview.to_dict(reference)
        write_text_safely(path, json.dumps(data, indent=2))

    def load(self, path):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        image = Path(data["image"])
        if not image.is_absolute():
            image = path.parent / image
        self.load_image(image, data.get("sensitivity", 1.0))
        if data.get("multiview"):
            self.multiview = MultiView.from_dict(data["multiview"], path.parent)
        self.fill_texture = bool(data.get("fill_texture", True))
        self.back_texture = data.get("back_texture", "repeat")
        if data.get("mask"):
            self.set_mask(mask_from_text(data["mask"]))
        # Version 1 files have no ids or colors; parts get new ones in order.
        self.specs = [PartSpec.from_dict(p) for p in data["parts"]]
        for i, spec in enumerate(self.specs):
            if spec.color < 0:
                spec.color = i
        self.rebuild()


def apply_end_depth(result, end_depth):
    """Add a depth offset that changes from one axis end to the other.

    Dragging one end in the side view moves that end. A pinned other end
    keeps the depth it already has.
    """
    if end_depth is None or len(end_depth) < 2:
        return
    start, end = float(end_depth[0]), float(end_depth[1])
    if start == 0.0 and end == 0.0:
        return
    centers = result.centers
    lengths = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(lengths)])
    if distance[-1] < 1e-6:
        centers[:, 2] += start
        return
    t = distance / distance[-1]
    centers[:, 2] += (1.0 - t) * start + t * end


def attach_depth(result, others, parent=None):
    """Move a new part in depth so the ends that touch earlier parts sit on
    their axes, e.g. a mug handle on the mug's body.

    A small stand-in for the paper's inter-part optimization (section 5):
    with a single photo, each part's depth is otherwise only known up to an
    offset, so touching parts would float in front of or behind each other.
    """
    pool = [parent] if parent is not None else list(others)
    if not pool:
        return
    contacts = {}  # end index -> (distance, other part, slice index on it)
    own_r = result.radii()
    for end in () if result.measured else (0, len(result.centers) - 1):
        p = result.centers[end, :2]
        for j, other in enumerate(pool):
            d = np.linalg.norm(other.centers[:, :2] - p, axis=1)
            k = int(np.argmin(d))
            if d[k] <= 1.1 * other.radii()[k] + 2.0 * own_r[end] + 5.0 and (end not in contacts or d[k] < contacts[end][0]):
                contacts[end] = (d[k], j, k)
    if not contacts:
        return

    def target(end):
        _, j, k = contacts[end]
        return pool[j].centers[k, 2]

    c = result.centers
    first, last = 0, len(c) - 1
    span = c[last, :2] - c[first, :2]
    if len(contacts) == 2 and span @ span > 1.0 and _spans_two_spots(result, pool, contacts[first], contacts[last]):
        # Both ends touch, at different places: tilt the part's plane
        # (depth linear in image position) so each end lands on its own spot.
        a = target(first) - c[first, 2]
        g = ((target(last) - c[last, 2]) - a) * span / (span @ span)
        c[:, 2] += a + (c[:, :2] - c[first, :2]) @ g
        _refit_frames(result)
    else:
        # One contact, or a short part whose two ends sit at the same spot
        # (a cap or a neck on a bottle): keep the drawn tilt and move the
        # part so its closest end meets the other part.
        end = min(contacts, key=lambda e: contacts[e][0])
        result.centers[:, 2] += target(end) - c[end, 2]


def _spans_two_spots(result, others, contact_a, contact_b, min_gap=0.3):
    """True for a part like a mug handle: its ends touch clearly different
    places (on two parts, or far apart along one part's axis) and its middle
    lies outside the part it touches."""
    _, ja, ka = contact_a
    _, jb, kb = contact_b
    if ja != jb:
        return True
    other = others[ja]
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(other.centers[:, :2], axis=0), axis=1))])
    own_length = float(np.linalg.norm(np.diff(result.centers[:, :2], axis=0), axis=1).sum())
    if abs(along[ka] - along[kb]) < min_gap * own_length:
        return False
    mid = result.centers[len(result.centers) // 2, :2]
    d = np.linalg.norm(other.centers[:, :2] - mid, axis=1)
    k = int(np.argmin(d))
    return bool(d[k] > other.radii()[k])


def _refit_frames(result):
    """Slice orientations that follow the (changed) 3D axis again."""
    axes = normalize(np.gradient(result.centers, axis=0))
    u = result.us[0] - (result.us[0] @ axes[0]) * axes[0]
    us = [normalize(u)]
    for i in range(1, len(axes)):
        u = rotation_between(axes[i - 1], axes[i]) @ us[-1]
        us.append(normalize(u - (u @ axes[i]) * axes[i]))
    result.axes, result.us = axes, np.array(us)


def upright_rotation(results, max_lean_deg=30.0):
    """Rotation about the X axis that makes the main part's axis vertical.

    The photo is usually taken from a bit above, so an upright cup shows
    its top as an ellipse; read literally, that makes the cup lean back.
    When the biggest part runs roughly up-down in the photo, the whole
    model is turned so that part stands straight (like correcting the
    camera's elevation). Otherwise nothing changes.
    """
    results = [r for r in results if not r.profile.corners]  # plates already face the camera
    if not results:
        return np.eye(3)
    main = max(results, key=lambda r: r.length() * float(np.median(r.radii())))
    a = main.centers[-1] - main.centers[0]
    if np.linalg.norm(a) < 1e-9:
        return np.eye(3)
    a = a if a[1] < 0 else -a  # point it down
    a = a / np.linalg.norm(a)
    if abs(a[0]) > np.sin(np.radians(max_lean_deg)):
        return np.eye(3)
    yz = np.array([0.0, a[1], a[2]])
    return rotation_between(yz, [0.0, -1.0, 0.0])


def ring_outline_points(result, every=4):
    """Indices of slices to draw as outlines over the photo."""
    n = len(result.centers)
    idx = list(range(0, n, every))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return np.array(idx)
