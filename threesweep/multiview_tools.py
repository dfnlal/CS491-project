"""Two tools of the "Multiple photos" window: sweeping a base drawn on any
photo, and correcting the outline of a part in any photo.

A tool gets the mouse of all four photos (see PhotoPane) while it is chosen.
Positions are pixels of the photo; `pane.zoom` turns them into screen pixels.
"""

import copy

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPen, QPolygonF
from PyQt6.QtWidgets import QButtonGroup, QCheckBox, QComboBox, QGridLayout, QGroupBox, QPushButton, QRadioButton

from .adjust import drawn_line, editable_outline, fit_part, place_photos, with_outline, without_corrections
from .basesweep import build_base_sweep, sweep_from_points
from .geometry import normalize, perp
from .model import PartSpec
from .multiview import change
from .refine import follow_edges, part_pixels
from .shapes import base_outline, ellipse_outline, freehand_points, guess_shape

GRAB = 9  # screen pixels around a point that can be dragged
LINE_GRAB = 7  # and around a line
CLICK = 4  # a shorter drag was a click
BLUE, WHITE, YELLOW = "#448aff", "#ffffff", "#ffca28"


def pen(color, width=1.5, style=Qt.PenStyle.SolidLine):
    p = QPen(QColor(color), width, style)
    p.setCosmetic(True)
    return p


def polygon(points):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


def nearest_side(p, points):
    """(distance to the closest side of a closed polygon, its index, the place on it)."""
    a, b = np.asarray(points, dtype=float), np.roll(points, -1, axis=0)
    t = np.clip(((p - a) * (b - a)).sum(axis=1) / np.maximum(((b - a) ** 2).sum(axis=1), 1e-9), 0, 1)
    at = a + t[:, None] * (b - a)
    d = np.linalg.norm(at - p, axis=1)
    i = int(np.argmin(d))
    return float(d[i]), i, at[i]


class Tool:
    def __init__(self, window):
        self.win, self.model = window, window.model

    def say(self, text):
        self.win.status.setText(text)

    def repaint(self):
        for pane in self.win.panes.values():
            pane.update()

    def double(self, pane, p):
        self.press(pane, p)


class SweepTool(Tool):
    """Base first (circle, corners, freehand or automatic), then one drag."""

    KINDS = ("circle", "corners", "freehand", "auto")
    STEPS = {
        "circle": "Click the two ends of the circle's diameter, then a third point anywhere on its edge.",
        "corners": "Click the corners of the base in order, 3 or more. Enter, or a click on the first corner, closes it.",
        "freehand": "Hold the mouse button down and draw around the base.",
        "auto": "Click in the middle of the shape. If the wrong one is found, use Smaller or Larger, or click elsewhere.",
    }
    SWEEP_STEP = ("The base is ready; its white points can be dragged. Now sweep it: in a photo from another side, drag from "
                  "one end of the part to the other. If the base is the part's top, drag down along the part. "
                  "Enter takes both ends from common points on the part. Esc starts over.")

    def __init__(self, window):
        super().__init__(window)
        self.box = QGroupBox("Base")
        grid = QGridLayout(self.box)
        self.kinds = QButtonGroup(self.box)
        for i, text in enumerate(("3-point circle", "Corners (3+)", "Freehand", "Automatic")):
            button = QRadioButton(text)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.kinds.addButton(button, i)
            grid.addWidget(button, i // 2, i % 2)
        self.kinds.button(0).setChecked(True)
        self.kinds.idClicked.connect(lambda _: (self.reset(), self.win.show_hint()))
        self.smaller, self.larger = QPushButton("Smaller"), QPushButton("Larger")
        self.smaller.clicked.connect(lambda: self.other_guess(-1))
        self.larger.clicked.connect(lambda: self.other_guess(1))
        grid.addWidget(self.smaller, 2, 0)
        grid.addWidget(self.larger, 2, 1)
        self.follow = QCheckBox("Follow the edges along the sweep")
        self.follow.setToolTip("On: the part gets thinner and thicker as in the photo it is swept in.\n"
                               "Off: it keeps the size of its base.")
        grid.addWidget(self.follow, 3, 0, 1, 2)
        for widget in (self.smaller, self.larger, self.follow):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset()

    def kind(self):
        return self.KINDS[self.kinds.checkedId()]

    def hint(self):
        return self.SWEEP_STEP if self.base else self.STEPS[self.kind()]

    def reset(self):
        self.view, self.points, self.base = None, [], None  # base: finished, waiting for the sweep
        self.hover = self.drag = self.moving = self.preview = None
        self.guesses, self.drawing = [], False
        self.smaller.setVisible(self.kind() == "auto")
        self.larger.setVisible(self.kind() == "auto")
        self.update_guess_buttons()

    def update_guess_buttons(self):
        sizes = [g is self.base for g in self.guesses]
        at = sizes.index(True) if any(sizes) else None
        self.smaller.setEnabled(at is not None and at > 0)
        self.larger.setEnabled(at is not None and at < len(sizes) - 1)

    def finish_base(self, points, tool=None):
        base = {"view": self.view, "tool": tool or self.kind(), "points": [[float(x), float(y)] for x, y in points]}
        try:
            base_outline(base)
        except ValueError as err:
            self.say(str(err))
            self.points = self.points[:2] if self.kind() == "circle" else self.points
            return
        self.base, self.points, self.hover = base, [], None
        self.say("")
        self.win.show_hint()

    def guess(self, pane, p):
        image = self.win.photo(pane.view)
        found = guess_shape(image, p) if image is not None else []
        if not found:
            self.say("No shape with a clear edge was found there. Draw the base with one of the other three.")
            return
        self.view, best = pane.view, found[0]
        found = [g for g in found if g["tool"] != "freehand" or len(g["points"]) < 40 or g is best]
        self.guesses = [{"view": pane.view, **g} for g in sorted(found, key=lambda g: cv2.contourArea(
            base_outline(g)[0].astype(np.float32)))]
        self.base = next(g for g in self.guesses if g["points"] == best["points"])
        self.say("")
        self.update_guess_buttons()
        self.win.show_hint()

    def other_guess(self, step):
        at = next((i for i, g in enumerate(self.guesses) if g is self.base), None)
        if at is not None and 0 <= at + step < len(self.guesses):
            self.base = self.guesses[at + step]
        self.update_guess_buttons()
        self.repaint()

    # --- mouse -----------------------------------------------------------

    def press(self, pane, p):
        if self.base:
            if pane.view == self.view:
                d = np.linalg.norm(np.array(self.base["points"]) - p, axis=1) * pane.zoom
                if d.min() <= GRAB:
                    self.moving = int(np.argmin(d))
                    return
            self.drag = (pane.view, p, p)
            return
        if self.points and pane.view != self.view:
            self.say(f"The base was begun in the {self.view} photo. Finish it there, or press Esc.")
            return
        self.view = pane.view
        kind = self.kind()
        if kind == "auto":
            self.guess(pane, p)
        elif kind == "freehand":
            self.points, self.drawing = [p], True
        elif kind == "corners" and len(self.points) >= 3 and np.linalg.norm(self.points[0] - p) * pane.zoom <= GRAB:
            self.finish_base(self.points)
        else:
            self.points.append(p)
            self.say("")
            if kind == "circle" and len(self.points) == 3:
                self.finish_base(self.points)
        self.repaint()

    def move(self, pane, p):
        self.hover = (pane.view, p)
        if self.drawing and pane.view == self.view:
            if np.linalg.norm(self.points[-1] - p) * pane.zoom >= 2:
                self.points.append(p)
        elif self.moving is not None:
            self.base["points"][self.moving] = [float(p[0]), float(p[1])]
        elif self.drag:
            self.drag = (*self.drag[:2], p)
            try:
                self.preview = build_base_sweep(self.win.alignment, self.base, self.sweep())
                self.say("")
            except ValueError as err:
                self.preview = None
                self.say(str(err))
        elif not self.points:
            return
        self.repaint()

    def release(self, pane, p):
        if self.drawing:
            self.drawing = False
            try:
                self.finish_base(freehand_points(self.points), "freehand")
            except ValueError as err:
                self.say(str(err))
            self.points = []
        elif self.moving is not None:
            self.moving = None
        elif self.drag:
            view, start, _ = self.drag
            self.drag = (view, start, p)
            sweep, self.drag, self.preview = self.sweep(), None, None
            if np.linalg.norm(p - start) * pane.zoom > CLICK:
                self.create(sweep)
            elif self.kind() == "auto":
                self.guess(pane, p)
        self.repaint()

    def sweep(self):
        view, start, end = self.drag
        return {"view": view, "line": [[float(x) for x in start], [float(x) for x in end]]}

    def enter(self):
        if not self.base:
            if self.kind() == "corners":
                self.finish_base(self.points)
            return
        sweep = sweep_from_points(self.win.alignment, self.base)
        if sweep is None:
            self.say("There are no two common points on this part at different depths. Drag in another photo instead.")
        else:
            self.create(sweep)

    def backspace(self):
        if self.points:
            self.points.pop()
        else:
            self.escape()

    def escape(self):
        self.reset()
        self.say("")
        self.win.show_hint()

    def create(self, sweep):
        nowhere = [0.0, 0.0]
        spec = PartSpec("mv_sweep", nowhere, list(nowhere), list(nowhere), base=copy.deepcopy(self.base), sweep=sweep)
        try:
            result = self.model.build(spec)
            if self.follow.isChecked():
                edges = self.win.edge_map(sweep["view"])
                outline = None
                if edges is not None:
                    outline = follow_edges(self.win.alignment, result, sweep["view"], edges, line=sweep["line"])
                if outline is not None:
                    spec = with_outline(spec, sweep["view"], outline)
            self.model.add_part(spec)
        except ValueError as err:  # the base stays, for another try
            self.say(str(err))
            return
        self.reset()
        self.say("")
        self.win.show_hint()
        self.win.part_added()

    # --- drawing ---------------------------------------------------------

    def draw(self, pane, painter):
        if self.preview is not None:
            painter.setPen(pen(YELLOW, 1.5))
            rings = part_pixels(self.win.alignment, pane.view, self.preview.rings(), self.preview, True) \
                if pane.view in self.win.alignment.cameras else []
            for ring in rings[:: max(len(rings) // 8, 1)]:
                painter.drawPolygon(polygon(ring))
        if self.drag and pane.view == self.drag[0]:
            painter.setPen(pen(YELLOW, 3.0))
            painter.drawLine(QPointF(*map(float, self.drag[1])), QPointF(*map(float, self.drag[2])))
        if pane.view != self.view:
            return
        if self.base:
            try:
                outline = base_outline(self.base)[0]
            except ValueError:
                outline = np.array(self.base["points"])
            painter.setPen(pen(BLUE, 2.5))
            painter.setBrush(QColor(68, 138, 255, 60))
            painter.drawPolygon(polygon(outline))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(pen(WHITE, 7.0))
            painter.drawPoints(polygon(self.base["points"]))
            return
        points = list(self.points)
        if self.hover and self.hover[0] == self.view and points and not self.drawing:
            points.append(self.hover[1])
        painter.setPen(pen(BLUE, 2.0))
        if self.kind() == "circle" and len(points) == 3:
            try:
                painter.drawPolygon(polygon(ellipse_outline(points)))
            except ValueError:
                pass
            points = points[:2]
        painter.drawPolyline(polygon(points))
        painter.setPen(pen(WHITE, 6.0))
        if not self.drawing:
            painter.drawPoints(polygon(self.points))


class AdjustTool(Tool):
    """Drag the lines of a part until they lie on the object, in any photo."""

    HINT = ("Choose a part (click it in a photo). \"Fit\" looks for its edges in the other photos. By hand: drag a white "
            "point, or a line between two points to move that whole side. A double click on a line adds a point, "
            "Delete removes the last one you touched. Ctrl+Z undoes.")

    def __init__(self, window):
        super().__init__(window)
        self.box = QGroupBox("Part")
        grid = QGridLayout(self.box)
        self.parts = QComboBox()
        self.parts.activated.connect(lambda _: self.select(self.parts.currentIndex()))
        fit, fit_all = QPushButton("Fit this part"), QPushButton("Fit all parts")
        fit.setToolTip("Finds the part's outline in the other photos and gives the part that depth.")
        fit.clicked.connect(lambda: self.fit([self.part]))
        fit_all.clicked.connect(lambda: self.fit(range(len(self.model.specs))))
        clear, undo = QPushButton("Clear fit"), QPushButton("Undo")
        clear.setToolTip("Removes the outlines that were found or corrected for this part.")
        clear.clicked.connect(self.clear)
        undo.clicked.connect(self.undo)
        grid.addWidget(self.parts, 0, 0, 1, 2)
        for i, button in enumerate((fit, fit_all, clear, undo)):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            grid.addWidget(button, 1 + i // 2, i % 2)
        self.parts.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.part, self.history = None, []
        self.reset()

    def hint(self):
        return self.HINT

    def reset(self):
        self.grabbed = self.active = None  # active: (photo, point) touched last

    def forget(self):
        """Another photo or project was opened."""
        self.part, self.history = None, []
        self.reset()

    def refresh(self):
        n = len(self.model.specs)
        if self.part is None or self.part >= n:
            self.part = n - 1 if n else None
            self.reset()
        self.parts.clear()
        self.parts.addItems([self.model.part_name(i) for i in range(n)])
        self.parts.setCurrentIndex(-1 if self.part is None else self.part)

    def select(self, i):
        self.part = i if 0 <= i < len(self.model.specs) else None
        self.reset()
        self.parts.setCurrentIndex(-1 if self.part is None else self.part)
        self.repaint()

    def outline(self, view, i=None):
        i = self.part if i is None else i
        if i is None:
            return None
        if i == self.part and self.grabbed and self.grabbed["view"] == view:
            return self.grabbed["points"]
        return editable_outline(self.win.alignment, self.model.specs[i], self.model.results[i], view)

    # --- changes ---------------------------------------------------------

    def apply(self, specs):
        """Replace parts ({index: spec}); all of them can be built, or nothing changes."""
        try:
            for spec in specs.values():
                self.model.build(spec)
        except ValueError as err:
            self.say(str(err))
            self.win.refresh()
            return False
        self.history = [*self.history[-49:], self.state()]
        self.model.specs = [specs.get(i, s) for i, s in enumerate(self.model.specs)]
        self.model.rebuild()
        self.say("")
        self.win.parts_edited()
        return True

    def state(self):
        return list(self.model.specs), dict(self.model.multiview.beside)

    def undo(self):
        if self.history and len(self.history[-1][0]) == len(self.model.specs):
            self.model.specs, self.model.multiview.beside = self.history.pop()
            self.model.rebuild()
            self.reset()
            self.win.parts_edited()
        else:  # a part was added or removed since
            self.history = []
            self.say("There is no correction to undo.")

    def fit(self, indices):
        indices = [i for i in indices if i is not None]
        edges = {v: e for v in self.win.alignment.cameras if (e := self.win.edge_map(v)) is not None}
        if len(edges) < 2:
            self.say("No other photo is aligned yet. Add one and mark 2 points in it that are also marked in this one, "
                     "such as the top and the bottom.")
            return
        before, history = self.state(), self.history
        beside = place_photos(self.win.alignment, self.model.specs, self.model.results, edges) if indices else {}
        if beside:
            try:
                change(self.model, lambda mv: mv.beside.update(beside))
            except ValueError:
                beside = {}  # some part would be lost; the photo stays where it was
            else:
                self.win.parts_edited()
                self.history = [*history[-49:], before]
        specs, nothing = {}, []
        for i in indices:
            spec, found, unclear = fit_part(self.win.alignment, self.model.specs[i], self.model.results[i], edges)
            if found:
                specs[i] = spec
            if unclear:
                nothing.append(f"{self.model.part_name(i)} ({', '.join(unclear)})")
        if specs and not self.apply(specs):
            return
        if specs:
            self.history = [*history[-49:], before]  # one step to undo, with the photo's place
        if nothing:
            self.say("No clear edges for " + "; ".join(nothing) + ". Drag the lines there by hand if they are off.")

    def clear(self):
        if self.part is not None:
            self.reset()
            self.apply({self.part: without_corrections(self.model.specs[self.part])})

    # --- mouse -----------------------------------------------------------

    def press(self, pane, p):
        points = self.outline(pane.view)
        if points is not None:
            d = np.linalg.norm(points - p, axis=1) * pane.zoom
            if d.min() <= GRAB:
                self.grab(pane.view, "point", int(np.argmin(d)), p, points)
                return
            line = drawn_line(self.model.specs[self.part], pane.view, points)
            distance, side, _ = nearest_side(p, line)
            if distance * pane.zoom <= LINE_GRAB:
                self.grab(pane.view, "side" if len(line) == len(points) else "all", side, p, points)
                return
        self.pick(pane, p)

    def grab(self, view, what, index, p, points):
        self.grabbed = {"view": view, "what": what, "index": index, "from": p, "before": points, "points": points.copy()}
        self.active = (view, index) if what == "point" else None
        self.repaint()

    def pick(self, pane, p):
        """Choose the smallest part under the mouse."""
        under = []
        for i, spec in enumerate(self.model.specs):
            points = self.outline(pane.view, i)
            if points is not None:
                line = drawn_line(spec, pane.view, points).astype(np.float32)
                if cv2.pointPolygonTest(line, (float(p[0]), float(p[1])), True) * pane.zoom >= -LINE_GRAB:
                    under.append((cv2.contourArea(line), i))
        if under:
            self.select(min(under)[1])
            if self.model.specs[self.part].kind == "mv_plate":
                self.say("This part hangs on common points. Drag those in step 1 to change it.")

    def double(self, pane, p):
        points = self.outline(pane.view)
        if points is None or len(drawn_line(self.model.specs[self.part], pane.view, points)) != len(points):
            return
        distance, side, at = nearest_side(p, points)
        if distance * pane.zoom <= LINE_GRAB and np.linalg.norm(points - p, axis=1).min() * pane.zoom > GRAB:
            self.grab(pane.view, "point", side + 1, at, np.insert(points, side + 1, at, axis=0))
            self.grabbed["added"] = True
        else:
            self.press(pane, p)

    def move(self, pane, p):
        g = self.grabbed
        if not g or pane.view != g["view"]:
            return
        delta, points = p - g["from"], g["before"].copy()
        if g["what"] == "all":
            points += delta
        elif g["what"] == "point":
            points[g["index"]] += delta
        else:  # a side keeps its direction
            i, j = g["index"], (g["index"] + 1) % len(points)
            n = perp(normalize(points[j] - points[i]))
            points[[i, j]] += (delta @ n) * n
        g["points"] = points
        self.repaint()

    def release(self, pane, p):
        self.move(pane, p)
        g, self.grabbed = self.grabbed, None
        if g and (g.get("added") or np.linalg.norm(p - g["from"]) * pane.zoom > 1):
            self.apply({self.part: with_outline(self.model.specs[self.part], g["view"], g["points"])})
        self.repaint()

    def enter(self):
        pass

    def escape(self):
        self.reset()
        self.say("")
        self.repaint()

    def backspace(self):
        if self.active is None:
            return
        view, index = self.active
        points = self.outline(view)
        self.reset()
        if points is None or index >= len(points) or len(points) <= 3:
            self.say("An outline keeps at least 3 points.")
            return
        self.apply({self.part: with_outline(self.model.specs[self.part], view, np.delete(points, index, axis=0))})

    # --- drawing ---------------------------------------------------------

    def draw(self, pane, painter):
        points = self.outline(pane.view)
        if points is None:
            return
        try:
            line = drawn_line(self.model.specs[self.part], pane.view, points)
        except ValueError:
            line = points
        painter.setPen(pen("#000000", 4.5))
        painter.drawPolygon(polygon(line))
        painter.setPen(pen(BLUE, 2.5))
        painter.drawPolygon(polygon(line))
        painter.setPen(pen(WHITE, 7.0))
        painter.drawPoints(polygon(points))
        if self.active and self.active[0] == pane.view and self.active[1] < len(points):
            painter.setPen(pen(YELLOW, 9.0))
            painter.drawPoint(QPointF(*map(float, points[self.active[1]])))
