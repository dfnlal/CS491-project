"""Page for modeling from up to four photos (front, right, back, left).

The front photo is the one that was opened first. Parts made here are
added to the same model, so 3D view, saving and export are unchanged.
See multiview.py for how the photos are combined.
"""

from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QTransform
from PyQt6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .edges import EdgeMap, load_image
from .model import PartSpec, ring_outline_points
from .multiview import ACROSS, FRONTAL, MULTIVIEW_KINDS, PLATE_THICKNESS, SIDE, VIEWS, change
from .multiview_tools import AdjustTool, SweepTool
from .refine import part_pixels, placed
from .theme import BACK, ERROR, MUTED, SELECTED
from .widgets import Column, PinchZoom, Section, StepStrip, ToolRow, key_line, leave_keys_to_the_photo, note, segments

POINTS, SWEEP, ADJUST, BODY, PLATE = range(5)
STEPS = (  # icon, name, tooltip
    ("points", "Mark points", "The same spots in two or more photos. They put the photos in their place."),
    ("base", "Sweep a base", "Draw the base of a part in any photo, then drag along the part in another one."),
    ("fit", "Fit and correct", "Lay the outlines of the parts exactly on the object, by themselves or by hand."),
    ("body", "Two outlines", "A part from its outline in the front photo and in a side photo."),
    ("plate", "Flat part", "A thin part, such as a wing, from its corners. They must be common points."),
)
HINTS = {
    POINTS: "Click the same spot in two or more photos, then press Enter for the next point. Start with the top and the "
            "bottom. The dashed line shows how high the spot should be; drag a mark to correct it.",
    BODY: "Click around the part in the front (or back) photo and in one side photo, then press Enter. "
          "If common points mark its nearest and farthest edge, one outline is enough.",
    PLATE: "Click the corners of the flat part in order, then press Enter. The corners must be common points with a 3D position.",
}
STEP_BACK = (("Backspace", "one step back"), ("Esc", "start over"))
KEYS = {  # for the line at the bottom
    POINTS: (("Enter", "next point"), ("Backspace", "delete the point")),
    SWEEP: (("Enter", "close the base, or sweep between two common points"), *STEP_BACK),
    ADJUST: (("Double click", "add a point"), ("Backspace", "delete the point you touched")),
    BODY: (("Enter", "create the part"), *STEP_BACK),
    PLATE: (("Enter", "create the part"), *STEP_BACK),
}
OK_COLOR, BAD_COLOR, CURRENT_COLOR, WAITING_COLOR = "#69f0ae", "#ff5252", "#ffca28", "#90a4ae"
GUESSED_COLOR = "#ffa726"  # parts drawn in one photo with no common point on them
GRAB = 10  # screen pixels
OUTLINE_GRAB = 4  # smaller: a corner of an outline may really lie close to a common point


def _pen(color, width=1.5, style=Qt.PenStyle.SolidLine):
    p = QPen(QColor(color), width, style)
    p.setCosmetic(True)
    return p


def _polygon(points):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


class PhotoPane(PinchZoom, QWidget):
    """One of the four photos, with zoom and pan."""

    def __init__(self, window, view):
        super().__init__()
        self.win, self.view = window, view
        self.setMouseTracking(True)
        self.setAcceptDrops(view != "front")
        self.setMinimumSize(150, 130)
        self.photo = None
        self.message = ""
        self.fitted = self.close = True
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self._pan_from = None
        self.dragging = None  # id of the point whose mark is being moved
        self.drag_at = None

    def set_photo(self, image_bgr, message=""):
        self.message = message
        self.photo = None
        if image_bgr is not None:
            rgb = np.ascontiguousarray(image_bgr[..., ::-1])
            h, w = rgb.shape[:2]
            self.photo = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.fit()

    def fit(self, close=True):
        """Show the object with some room around it once it is known where it is, or the whole photo."""
        self.fitted, self.close = True, close
        if self.photo is not None:
            lo, hi = np.zeros(2), np.array([self.photo.width(), self.photo.height()], float)
            spots = self.win.object_area(self.view) if close else None
            if spots is not None:
                a, b = np.clip(spots.min(axis=0), lo, hi), np.clip(spots.max(axis=0), lo, hi)
                room = 0.2 * float((b - a).max()) + 10
                near = np.maximum(a - room, lo), np.minimum(b + room, hi)
                if ((hi - lo) / (near[1] - near[0])).min() > 1.3:  # else the whole photo is close enough
                    lo, hi = near
            w, h = hi - lo
            self.zoom = 0.95 * min(self.width() / w, self.height() / h)
            self.pan = QPointF(*(np.array([self.width(), self.height()]) / 2 - 0.5 * (lo + hi) * self.zoom))
        self.update()

    def resizeEvent(self, event):
        if self.fitted:
            self.fit(self.close)

    def to_photo(self, pos):
        return np.array([(pos.x() - self.pan.x()) / self.zoom, (pos.y() - self.pan.y()) / self.zoom])

    def nearest_mark(self, p, reach=GRAB):
        """Common point whose mark in this photo is under the mouse, or None."""
        best = None
        for pid, marks in self.win.multiview.points.items():
            if self.view in marks:
                d = np.linalg.norm(p - marks[self.view]) * self.zoom
                if d <= reach and (best is None or d < best[0]):
                    best = (d, pid)
        return best and best[1]

    # --- input -----------------------------------------------------------

    def zoom_at(self, p, factor):
        at = self.to_photo(p)
        self.zoom = float(np.clip(self.zoom * factor, 0.05, 40))
        self.pan = QPointF(p.x() - at[0] * self.zoom, p.y() - at[1] * self.zoom)
        self.fitted = False
        self.update()

    def wheelEvent(self, event):
        self.zoom_at(event.position(), 1.15 ** (event.angleDelta().y() / 120))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        if self.win.main.confirm_image_rights():
            self.win.set_photo(self.view, event.mimeData().urls()[0].toLocalFile())

    def mousePressEvent(self, event):
        self.win.setFocus()
        if self.photo is None:
            if event.button() == Qt.MouseButton.LeftButton:
                self.win.choose_photo(self.view)
            return
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or self.win.main.keys.space:
            self._pan_from = event.position()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        p = self.to_photo(event.position())
        if self.win.tool() is not None:
            self.win.tool().press(self, p)
            return
        inside = 0 <= p[0] <= self.photo.width() and 0 <= p[1] <= self.photo.height()
        pid = self.nearest_mark(p, OUTLINE_GRAB if self.win.mode() == BODY else GRAB)
        if pid is not None and self.win.mode() == POINTS:
            # Dragging moves the mark; a click without moving is decided on release.
            self.dragging, self.drag_at, self._pressed = pid, None, event.position()
        elif inside:
            self.win.clicked(self.view, p, pid)

    def mouseDoubleClickEvent(self, event):
        if self.photo is not None and self.win.tool() is not None and event.button() == Qt.MouseButton.LeftButton:
            self.win.tool().double(self, self.to_photo(event.position()))
        else:
            self.mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan_from is not None:
            self.pan += event.position() - self._pan_from
            self._pan_from = event.position()
            self.fitted = False
            self.update()
        elif self.photo is not None and self.win.tool() is not None:
            self.win.tool().move(self, self.to_photo(event.position()))
        elif self.dragging is not None:
            if self.drag_at is not None or (event.position() - self._pressed).manhattanLength() > 3:
                self.drag_at = self.to_photo(event.position())
                self.update()

    def mouseReleaseEvent(self, event):
        if self._pan_from is not None:
            self._pan_from = None
        elif self.photo is not None and self.win.tool() is not None:
            self.win.tool().release(self, self.to_photo(event.position()))
        elif self.dragging is not None:
            pid, at = self.dragging, self.drag_at
            self.dragging = self.drag_at = None
            if at is not None:
                at = np.clip(at, 0, [self.photo.width(), self.photo.height()])
                self.win.current = pid
                self.win.set_mark(pid, self.view, at)
            else:
                self.win.clicked_mark(self.view, self.to_photo(event.position()), pid)
            self.update()

    # --- drawing ---------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BACK))
        if self.photo is None:
            painter.setPen(QColor(MUTED))
            painter.drawText(self.rect().adjusted(12, 12, -12, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setTransform(QTransform(self.zoom, 0, 0, self.zoom, self.pan.x(), self.pan.y()))
        painter.drawImage(0, 0, self.photo)
        self.draw_parts(painter)
        if self.win.mode() == POINTS:
            self.draw_guide(painter)
        outline = self.win.outlines.get(self.view)
        if outline and self.win.mode() == BODY:
            painter.setPen(_pen("#448aff", 2.0))
            (painter.drawPolygon if len(outline) > 2 else painter.drawPolyline)(_polygon(outline))
            painter.setPen(_pen("#ffffff", 6.0))
            painter.drawPoints(_polygon(outline))
        camera = self.win.alignment.cameras.get(self.view)
        if self.win.mode() == PLATE and self.win.corners and camera:
            corners = _polygon([self.win.alignment.project(self.view, self.win.alignment.points[i]) for i in self.win.corners])
            painter.setPen(_pen("#448aff", 2.5))
            (painter.drawPolygon if len(self.win.corners) > 2 else painter.drawPolyline)(corners)
        self.draw_marks(painter)
        if self.win.tool() is not None:
            self.win.tool().draw(self, painter)

    def draw_parts(self, painter):
        camera = self.win.alignment.cameras.get(self.view)
        if camera is None:
            return
        for i, (spec, result, known) in enumerate(zip(self.win.model.specs, self.win.model.results, self.win.known)):
            color = QColor(SELECTED if i == self.win.main.selected else "#4fc3f7" if known else GUESSED_COLOR)
            if self.win.mode() == ADJUST:
                color.setAlpha(70)  # the chosen part is drawn by the tool
            rings = part_pixels(self.win.alignment, self.view, result.rings(), result, spec.kind in MULTIVIEW_KINDS)
            painter.setPen(_pen(color, 1.0))
            for k in ring_outline_points(result):
                painter.drawPolygon(_polygon(rings[k]))

    def draw_guide(self, painter):
        """Where the current point should be in this photo, as far as the others tell."""
        pid = self.win.current
        alignment = self.win.alignment
        camera = alignment.cameras.get(self.view)
        if camera is None or self.view in self.win.multiview.points.get(pid, {}) or pid not in alignment.points:
            return
        where = alignment.points[pid]
        if not np.isfinite(where[1]):
            return
        x, y = self.win.alignment.project(self.view, where)
        w, h = self.photo.width(), self.photo.height()
        painter.setPen(_pen(CURRENT_COLOR, 1.5, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(0, y), QPointF(w, y))
        if np.isfinite(where[ACROSS[self.view][0]]):
            painter.drawLine(QPointF(x, 0), QPointF(x, h))

    def draw_marks(self, painter):
        font = painter.font()
        small = self.win.tool() is not None  # they would cover what is being drawn
        for pid, marks in self.win.multiview.points.items():
            at = self.drag_at if pid == self.dragging and self.drag_at is not None else marks.get(self.view)
            if at is None:
                continue
            at = QPointF(*map(float, at))
            if pid == self.win.current and self.win.mode() == POINTS:
                painter.setPen(_pen("#000000", 13.0))
                painter.drawPoint(at)
            painter.setPen(_pen(self.win.point_color(pid), 4.0 if small else 9.0))
            painter.drawPoint(at)
            if small:
                continue
            painter.save()
            screen = painter.transform().map(at)
            painter.resetTransform()
            font.setBold(True)
            painter.setFont(font)
            label = screen + QPointF(8, -6)
            painter.setPen(QColor("#000000"))
            painter.drawText(label + QPointF(1, 1), str(pid))
            painter.setPen(QColor(self.win.point_color(pid)))
            painter.drawText(label, str(pid))
            painter.restore()


class MultiViewWindow(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main, self.model = main, main.model
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.images, self.edge_maps = {}, {}  # of the side photos, read when needed
        self.shown = {}  # view -> path (front: the image itself) now in the pane
        self.current = None
        self.outlines = {}
        self.clicks = []  # views in the order the outline corners were clicked
        self.corners = []
        self.known = []  # whether the depth of each part is known
        self.alignment = self.multiview.align()

        grid = QGridLayout()
        self.panes, self.labels, self.buttons = {}, {}, {}
        for i, view in enumerate(VIEWS):
            self.panes[view] = PhotoPane(self, view)
            self.labels[view] = QLabel()
            self.labels[view].setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.labels[view].setFixedHeight(28)
            self.buttons[view] = QPushButton("Add photo...")
            self.buttons[view].setObjectName("link")
            self.buttons[view].clicked.connect(lambda _, v=view: self.choose_photo(v))
            self.buttons[view].setVisible(view != "front")
            head = QHBoxLayout()
            head.addWidget(self.labels[view], 1)
            head.addWidget(self.buttons[view])
            cell = QVBoxLayout()
            cell.setSpacing(4)
            cell.addLayout(head)
            cell.addWidget(self.panes[view], 1)
            grid.addLayout(cell, i // 2, i % 2)
        for k in (0, 1):
            grid.setRowStretch(k, 1)
            grid.setColumnStretch(k, 1)

        self.strip = StepStrip()
        self.hint = self.strip.text
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addWidget(self.strip)
        grid.setContentsMargins(8, 4, 8, 8)
        grid.setSpacing(8)
        page.addLayout(grid, 1)

        steps, others = Section("Steps"), Section("Only with common points", folded=True)
        self.modes = QButtonGroup(self)
        for i, (name, text, tip) in enumerate(STEPS):
            button = ToolRow(name, text, str(i + 1), tip)
            self.modes.addButton(button, i)
            (steps if i <= ADJUST else others).addWidget(button)
        steps.box.setSpacing(1)
        others.box.setSpacing(1)
        self.modes.button(POINTS).setChecked(True)
        self.modes.idClicked.connect(lambda _: self.mode_changed())

        self.point_box = Section("Common points")
        self.point_list = QListWidget()
        self.point_list.setMinimumHeight(150)
        self.point_list.itemClicked.connect(lambda item: self.list_clicked(item.data(Qt.ItemDataRole.UserRole)))
        self.point_box.addWidget(self.point_list, 1)
        self.next_button = QPushButton("Next point  (Enter)")
        self.next_button.clicked.connect(self.next_point)
        self.delete_button = QPushButton("Delete point  (Backspace)")
        self.delete_button.clicked.connect(self.delete_point)
        self.point_box.addWidget(self.next_button)
        self.point_box.addWidget(self.delete_button)

        self.body_box = Section("Cross-section, from above")
        self.section_box = segments(("Round", "Rectangular"))
        self.body_box.addWidget(self.section_box)

        self.plate_box = Section("Flat part")
        self.corner_label = note()
        self.plate_box.addWidget(self.corner_label)
        self.thickness = QDoubleSpinBox()
        self.thickness.setRange(0.5, 100.0)
        self.thickness.setDecimals(1)
        self.thickness.setSuffix(" % of its size")
        self.thickness.setValue(100 * PLATE_THICKNESS)
        self.plate_box.row(QLabel("Thickness"), self.thickness)

        self.tools = {SWEEP: SweepTool(self), ADJUST: AdjustTool(self)}
        self.create_box = Section("New part")
        self.create_button = QPushButton("Create part  (Enter)")
        self.create_button.clicked.connect(self.create_part)
        self.create_box.addWidget(self.create_button)

        self.status = note()
        self.status.setStyleSheet(f"color: {ERROR};")
        self.guessed = note()
        self.guessed.setStyleSheet(f"color: {GUESSED_COLOR};")
        self.messages = Section("Note")
        self.messages.addWidget(self.status)
        self.messages.addWidget(self.guessed)
        self.panel = Column([steps, others, *(t.box for t in self.tools.values()), self.body_box, self.plate_box,
                             self.create_box, self.messages], 250, "left")
        self.panel.add(self.point_box, 1)
        self.panel.box.addStretch(0)
        leave_keys_to_the_photo(self.panel)
        for button in self.buttons.values():
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_changed()
        self.refresh()

    @property
    def multiview(self):
        return self.model.multiview

    def mode(self):
        return self.modes.checkedId()

    def tool(self):
        """The tool that has the mouse, for the modes that work that way."""
        return self.tools.get(self.mode())

    def show_hint(self):
        mode = self.mode()
        if mode == SWEEP:
            self.strip.show_steps((("circle1", "Draw the base"), ("circle3", "Sweep it")), int(self.tool().base is not None),
                                  self.tool().hint())
        else:
            self.strip.show_steps([STEPS[mode][:2]], 0, self.tool().hint() if self.tool() else HINTS[mode])
        if self.main.page() is self:
            self.main.key_hints.setText(key_line(*KEYS[mode], ("Space + drag", "move a photo")))

    def mode_changed(self):
        mode = self.mode()
        for m, tool in self.tools.items():
            tool.box.setVisible(mode == m)
            tool.reset()
        self.point_box.setVisible(mode in (POINTS, PLATE))
        self.body_box.setVisible(mode == BODY)
        self.plate_box.setVisible(mode == PLATE)
        self.create_box.setVisible(mode in (BODY, PLATE))
        self.next_button.setVisible(mode == POINTS)
        self.delete_button.setVisible(mode == POINTS)
        if mode == ADJUST and self.main.selected is None and self.model.specs:
            self.main.select_part(len(self.model.specs) - 1)
        self.show_hint()
        self.say("")
        self.refresh()

    # --- photos ----------------------------------------------------------

    def choose_photo(self, view):
        if not self.main.confirm_image_rights():
            return
        folder = str(Path(self.model.image_path).parent)
        path, _ = QFileDialog.getOpenFileName(
            self, f"Photo from the {view}", folder, "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if path:
            self.set_photo(view, path)

    def set_photo(self, view, path):
        path = str(Path(path).resolve())
        try:
            load_image(path)
        except (OSError, ValueError, cv2.error) as err:
            reason = "the file is empty or is not an image" if isinstance(err, cv2.error) else err
            self.say(f"Could not open photo: {reason}")
            return
        if self.multiview.photos.get(view) == path:
            return
        if any(view in (*spec.outlines, spec.base.get("view"), spec.sweep.get("view")) for spec in self.model.specs):
            self.say(f"The {view} photo was not replaced: a part was drawn or corrected in it.")
            return

        def edit(multiview):  # marks belong to the pixels of the old photo
            multiview.photos[view] = path
            for marks in multiview.points.values():
                marks.pop(view, None)
            multiview.points = {i: m for i, m in multiview.points.items() if m}
            multiview.beside = {v: b for v, b in multiview.beside.items() if view not in (v, b[1])}

        if self.change(edit):
            self.outlines.pop(view, None)
            self.clicks = [v for v in self.clicks if v != view]

    def load_panes(self):
        for view, pane in self.panes.items():
            source = self.model.image_path if view == "front" else self.multiview.photos.get(view)
            if source == self.shown.get(view, ""):
                continue
            self.shown[view] = source
            if view == "front":
                pane.set_photo(self.model.image)
            elif source is None:
                pane.set_photo(None, f"Click to add the {view} photo, or drop it here.\n\nOne side photo is enough for the shape.")
            else:
                try:
                    pane.set_photo(load_image(source))
                except (OSError, ValueError, cv2.error):
                    pane.set_photo(None, f"The photo could not be read:\n{source}\n\nParts made from it are kept.")
            self.buttons[view].setText("Add photo..." if source is None else "Replace...")

    def photo(self, view):
        """The photo of a side, or None."""
        source = self.model.image_path if view == "front" else self.multiview.photos.get(view)
        if view == "front" or source is None:
            return self.model.image if view == "front" else None
        if source not in self.images:
            try:
                self.images[source] = load_image(source)
            except (OSError, ValueError, cv2.error):
                return None
        return self.images[source]

    def edge_map(self, view):
        if view == "front":
            return self.model.edge_map
        image = self.photo(view)
        if image is None:
            return None
        key = (self.multiview.photos[view], self.model.sensitivity)
        if key not in self.edge_maps:
            self.edge_maps[key] = EdgeMap(image, sensitivity=self.model.sensitivity)
        return self.edge_maps[key]

    # --- state -----------------------------------------------------------

    def refresh(self):
        """Show the model as it is now; it can change in the main window too."""
        if self.model.image is None:
            return
        if self.shown.get("front") not in (None, self.model.image_path):  # another photo or project
            self.outlines, self.clicks = {}, []
            self.images, self.edge_maps = {}, {}
            self.tools[SWEEP].reset()
            self.tools[ADJUST].reset()
        self.load_panes()
        self.alignment = self.multiview.align()
        if self.current not in self.multiview.points:
            self.current = None
        self.corners = [i for i in self.corners if self.alignment.solved(i)]
        for view in VIEWS:
            state, color, why = "", MUTED, ""
            if view == "front":
                state = "the photo you opened"
            elif view in self.alignment.missing:
                state, color = self.alignment.missing[view], GUESSED_COLOR
            elif view in self.alignment.cameras:
                state, color = "aligned", OK_COLOR
                if view in self.alignment.assumed:
                    other = self.alignment.assumed[view]
                    found = self.multiview.beside.get(view, [None, None])[1] == other
                    state += ", placed by the parts" if found else ", centered"
                    why = (f"No point is marked both here and in the {other} photo. " +
                           ("The edges of the parts tell how far to the side it is." if found else
                            f"It is centered on the {other} photo until \"Fit all parts\" finds its place."))
            elif self.multiview.photos.get(view):
                state, color = "mark 2 points here that are also marked in another photo", GUESSED_COLOR
            text = f'<b>{view.capitalize()}</b>&nbsp; <span style="color:{color}">{state}</span>'
            self.labels[view].setToolTip(why or state)
            self.labels[view].setText(text)
        self.point_list.clear()
        for pid, marks in self.multiview.points.items():
            item = QListWidgetItem(f"{pid}: {self.describe(pid, marks)}")
            item.setData(Qt.ItemDataRole.UserRole, pid)
            item.setForeground(QColor(BAD_COLOR if self.alignment.suspicious(pid) else MUTED)
                               if self.alignment.suspicious(pid) or not self.alignment.solved(pid) else self.palette().text())
            self.point_list.addItem(item)
            if pid == self.current:
                self.point_list.setCurrentItem(item)
        self.delete_button.setEnabled(self.current is not None)
        self.tools[ADJUST].refresh()
        if self.model.specs and self.mode() == ADJUST and self.main.selected is None:
            self.main.select_part(len(self.model.specs) - 1)
        self.known = placed(self.model.results)
        guessed = [self.model.part_title(i) for i, known in enumerate(self.known) if not known]
        self.guessed.setVisible(bool(guessed))
        self.guessed.setText(f"Depth is guessed (orange): {', '.join(guessed)}. Mark a common point on each, or use "
                             "\"Fit all parts\" in step 3.")
        self.show_messages()
        self.corner_label.setText("Corners: " + (" - ".join(map(str, self.corners)) or "none yet"))
        for pane in self.panes.values():
            pane.update()

    def object_area(self, view):
        """Pixels of a photo around which the object is, or None if it is not known yet."""
        spots = [m[view] for m in self.multiview.points.values() if view in m]
        if view in self.alignment.cameras:
            for spec, result in zip(self.model.specs, self.model.results):
                spots += [*part_pixels(self.alignment, view, result.rings(), result, spec.kind in MULTIVIEW_KINDS).reshape(-1, 2)]
        spots = np.array(spots, dtype=float).reshape(-1, 2)
        return spots if len(spots) > 1 and np.ptp(spots, axis=0).max() > 40 else None

    def describe(self, pid, marks):
        if self.alignment.suspicious(pid):
            return f"marks disagree by {self.alignment.errors[pid]:.0f} px"
        if self.alignment.solved(pid):
            return f"3D point, {len(marks)} photos"
        if not set(marks) & set(FRONTAL):
            return "also needs front or back"
        if not set(marks) & set(SIDE):
            return "also needs a side photo"
        return "photos not aligned yet"

    def point_color(self, pid):
        if self.alignment.suspicious(pid):
            return BAD_COLOR
        if pid == self.current and self.mode() == POINTS:
            return CURRENT_COLOR
        return OK_COLOR if self.alignment.solved(pid) else WAITING_COLOR

    def change(self, edit):
        """Change marks; the model keeps its parts or nothing changes."""
        try:
            change(self.model, edit)
        except ValueError as err:
            self.say(str(err))
            self.refresh()
            return False
        self.say("")
        self.main.parts_changed()
        self.refresh()
        return True

    # --- common points ---------------------------------------------------

    def clicked(self, view, p, pid):
        mode = self.mode()
        if mode == POINTS:
            marks = self.multiview.points.get(self.current)
            if marks is None or view in marks:  # this photo is done for the current point: start another
                self.current = max(self.multiview.points, default=0) + 1
            self.set_mark(self.current, view, p)
        elif mode == BODY:
            if pid is not None:  # on a common point: use its exact place
                p = self.multiview.points[pid][view]
            self.outlines.setdefault(view, []).append([float(p[0]), float(p[1])])
            self.clicks.append(view)
            self.say("")
            self.refresh()
        elif pid is not None:
            self.add_corner(pid)

    def clicked_mark(self, view, p, pid):
        """A click on a mark selects it only when the current point already has its
        mark here. Otherwise it places one: two points can lie behind each other."""
        if view in self.multiview.points.get(self.current, {}):
            self.select_point(pid)
        else:
            self.clicked(view, p, pid)

    def set_mark(self, pid, view, p):
        self.change(lambda mv: mv.points.setdefault(pid, {}).update({view: [float(p[0]), float(p[1])]}))

    def select_point(self, pid):
        self.current = pid
        self.refresh()

    def list_clicked(self, pid):
        if self.mode() == PLATE:
            self.add_corner(pid)
        else:
            self.select_point(pid)

    def next_point(self):
        self.current = None
        self.refresh()

    def delete_point(self):
        if self.current is None:
            return
        if any(self.current in spec.corners for spec in self.model.specs):
            self.say(f"Point {self.current} is a corner of a flat part, so it was not deleted.")
            return
        self.change(lambda mv: mv.points.pop(self.current, None))

    # --- parts -----------------------------------------------------------

    def show_messages(self):
        self.status.setVisible(bool(self.status.text()))
        self.messages.setVisible(bool(self.status.text()) or not self.guessed.isHidden())

    def say(self, text):
        self.status.setText(text)
        self.show_messages()

    def part_added(self):
        self.main.select_part(len(self.model.specs) - 1)
        self.main.parts_changed()
        self.refresh()

    def parts_edited(self):
        self.main.parts_changed()
        self.refresh()

    def add_corner(self, pid):
        if not self.alignment.solved(pid):
            self.say(f"Point {pid} has no 3D position: {self.describe(pid, self.multiview.points[pid])}.")
            return
        if pid not in self.corners:
            self.corners.append(pid)
        self.say("")
        self.refresh()

    def create_part(self):
        nowhere = [0.0, 0.0]
        strokes = {"s1": nowhere, "s2": list(nowhere), "s3": list(nowhere)}
        if self.mode() == BODY:
            kind = ("mv_round", "mv_box")[self.section_box.currentIndex()]
            spec = PartSpec(kind, **strokes, outlines={v: list(p) for v, p in self.outlines.items() if p})
        else:
            spec = PartSpec("mv_plate", **strokes, corners=list(self.corners), thickness=self.thickness.value() / 100)
        try:
            self.model.add_part(spec)
        except ValueError as err:  # keep the clicks, so that they can be corrected
            self.say(str(err))
            return
        self.outlines, self.clicks, self.corners = {}, [], []
        self.say("")
        self.main.parts_changed()
        self.refresh()

    def keyPressEvent(self, event):
        key, mode, tool = event.key(), self.mode(), self.tool()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if tool is not None:
                tool.enter()
                self.refresh()
            else:
                self.next_point() if mode == POINTS else self.create_part()
        elif key == Qt.Key.Key_Delete and self.step_back():
            pass
        elif not self.main.keys.press(event):
            super().keyPressEvent(event)

    # --- keys, see shortcuts.py --------------------------------------------

    def drawing(self):
        tool = self.tool()
        return tool.busy() if tool is not None else bool(self.clicks or self.corners)

    def step_back(self):
        mode, drawing = self.mode(), self.drawing()
        if self.tool() is not None:
            taken = self.tool().backspace()
            self.refresh()
            return "drawing" if drawing else "other" if taken else ""
        if mode == POINTS:
            if self.current is None and self.multiview.points:
                self.current = max(self.multiview.points)
            self.delete_point()
            return "other"
        if not drawing:
            return ""
        if mode == BODY:
            self.outlines[self.clicks.pop()].pop()
        else:
            self.corners.pop()
        self.refresh()
        return "drawing"

    def cancel(self):
        drawing = self.drawing()
        if self.tool() is not None:
            self.tool().escape()
        self.outlines, self.clicks, self.corners = {}, [], []
        self.refresh()
        return drawing

    def pick_tool(self, i):
        if i > PLATE:
            return False
        self.modes.button(i).click()
        return True

    def zoom_by(self, factor):
        for pane in self.panes.values():
            pane.zoom_at(QPointF(pane.width() / 2, pane.height() / 2), factor)

    def fit(self):
        """The object in every photo; a second time: the whole photos."""
        close = not all(pane.fitted and pane.close for pane in self.panes.values())
        for pane in self.panes.values():
            pane.fit(close)

    def part_selected(self):
        """Another part was chosen in the main window."""
        self.tools[ADJUST].reset()
        for pane in self.panes.values():
            pane.update()
