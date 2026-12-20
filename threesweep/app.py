"""Modeling window: draw the three sweeps over a photo (PyQt6).

Drawing one part:
  1. Press and drag across the part: the first profile line (S1 -> S2).
     Cylinder: the full width of the round end. Cuboid: one edge of its base.
  2. Move the mouse and click: the second profile line (S3).
     Cylinder: how open the ellipse is. Cuboid: the base's second edge.
  3. Press and drag along the part: the axis. The part snaps to the
     photo's outlines while you drag; releasing the mouse keeps it.
"Select object" finds an object's outline from a click (AI). The outline
guides the snapping only after it is accepted.
Esc cancels. Right or middle drag pans, the wheel zooms.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRunnable, QSettings, Qt, QThreadPool, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen, QPolygonF, QTransform
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSlider,
    QToolBar,
    QWidget,
)

from .files import parts_in_file, work_state
from .freeform import placed_outline
from .outline import OUTLINE_KINDS
from .section_editor import edit_section
from .union import MergeError, merge_parts
from .export import export_frame, export_model, save_scene
from .gameready import LOD_LEVELS
from .geometry import project
from .model import Model, PartSpec, ring_outline_points
from .primitives import ellipse_outline
from .depth import DepthAnything
from .segmentation import MobileSam, SegmenterUnavailable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PART_COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#4db6ac", "#f06292"]

IDLE, PROFILE, MINOR, READY, SWEEP = range(5)
HINTS = {
    IDLE: "Step 1/3 - press and drag across the part (cylinder: its width at one end; cuboid: one base edge; free-form: its width).",
    PROFILE: "Step 1/3 - release to finish the first profile line.",
    MINOR: "Step 2/3 - move the mouse to shape the profile, then click.",
    READY: "Step 3/3 - press and drag along the part's axis.",
    SWEEP: "Step 3/3 - keep dragging along the axis, release to keep the part.",
}
IMAGE_RIGHTS_NOTICE = (
    "Only use photos and sketches that you have the right to use.\n\n"
    "Models made from an image may copy its design and its colors. If someone else "
    "took the photo or owns the design, you may need their permission, especially "
    "before you publish or sell the model.\n\n"
    "You are responsible for the images you open in this program."
)



def app_settings():
    return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "AssetForge", "3-Sweep")


OUTLINE_HINT = (
    "Outline - click around the part, corner by corner. Enter, or a click on the first point, closes it. "
    "Backspace removes a point, Esc cancels."
)
SELECT_HINT = "Select object - click the object. Shift+click a part that does not belong to it. Enter accepts, Esc rejects."


class SegmentSignals(QObject):
    done = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)


class BackgroundJob(QRunnable):
    """One AI model call, run outside the UI thread."""

    def __init__(self, job_id, fn, *args):
        super().__init__()
        self.signals = SegmentSignals()
        self.job_id, self.fn, self.args = job_id, fn, args

    def run(self):
        try:
            mask = self.fn(*self.args)
        except Exception as err:
            self.signals.failed.emit(self.job_id, str(err))
        else:
            self.signals.done.emit(self.job_id, mask)


def mask_overlay(mask, color, fill_alpha):
    """Tinted object with a solid outline, for drawing over the photo."""
    m, kernel = mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (*color, fill_alpha)
    rgba[cv2.dilate(m, kernel) > cv2.erode(m, kernel)] = (*color, 255)
    return to_qimage(rgba)


def to_qimage(rgb_or_rgba):
    arr = np.ascontiguousarray(rgb_or_rgba)
    h, w, c = arr.shape
    fmt = QImage.Format.Format_RGB888 if c == 3 else QImage.Format.Format_RGBA8888
    return QImage(arr.data, w, h, c * w, fmt).copy()


def polygon(points):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


def pen(color, width=1.5, style=Qt.PenStyle.SolidLine):
    p = QPen(QColor(color), width, style)
    p.setCosmetic(True)  # width in screen pixels, whatever the zoom
    return p


class Canvas(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.model = window.model
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(400, 300)
        self.photo = None
        self.edge_overlay = None
        self.show_edges = False
        self.selecting = False
        self.clicks = []
        self.suggestion_overlay = None
        self.mask_overlay = None
        self.highlight = set()
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._pan_from = None
        self.reset_stroke()

    # --- view ------------------------------------------------------------

    def set_image(self, image_bgr):
        self.photo = to_qimage(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        self.refresh_edges()
        self.reset_stroke()
        self.fit_view()

    def refresh_edges(self):
        if self.model.edge_map is not None:
            self.edge_overlay = to_qimage(self.model.edge_map.overlay_rgba())
        self.mask_overlay = None if self.model.mask is None else mask_overlay(self.model.mask, (105, 240, 174), 0)
        self.update()

    def fit_view(self):
        if self.photo is None:
            return
        w, h = self.photo.width(), self.photo.height()
        self.zoom = 0.95 * min(self.width() / w, self.height() / h)
        self.pan = QPointF((self.width() - w * self.zoom) / 2, (self.height() - h * self.zoom) / 2)
        self.update()

    def to_image(self, pos):
        return np.array([(pos.x() - self.pan.x()) / self.zoom, (pos.y() - self.pan.y()) / self.zoom])

    def wheelEvent(self, event):
        factor = 1.15 ** (event.angleDelta().y() / 120)
        p = event.position()
        img = self.to_image(p)
        self.zoom = float(np.clip(self.zoom * factor, 0.05, 40))
        self.pan = QPointF(p.x() - img[0] * self.zoom, p.y() - img[1] * self.zoom)
        self.update()

    # --- strokes ---------------------------------------------------------

    def reset_stroke(self):
        self.state = IDLE
        self.s1 = self.s2 = self.s3 = None
        self.axis = []
        self.outline = []  # points clicked so far, for parts made from their outline
        self.hover = None
        self.preview = None
        self.win.show_hint(SELECT_HINT if self.selecting else HINTS[IDLE])
        self.update()

    def current_spec(self):
        return PartSpec(
            kind=self.win.kind(),
            s1=list(self.s1),
            s2=list(self.s2),
            s3=list(self.s3),
            axis=[list(p) for p in self.axis],
            **self.win.part_options(),
        )

    def set_state(self, state):
        self.state = state
        self.win.show_hint(HINTS[state])

    def mousePressEvent(self, event):
        if self.photo is None:
            return
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_from = event.position()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        p = self.to_image(event.position())
        if self.win.kind() in OUTLINE_KINDS and not self.selecting:
            self.add_outline_point(p)
            self.update()
            return
        if self.selecting:
            self.win.add_click(p, not event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            return
        if self.state == IDLE:
            self.s1, self.s2 = p, p.copy()
            self.set_state(PROFILE)
        elif self.state == MINOR:
            self.s3 = p
            self.set_state(READY)
        elif self.state == READY:
            self.axis = [p]
            self.set_state(SWEEP)
        self.update()

    def mouseMoveEvent(self, event):
        if self._pan_from is not None:
            self.pan += event.position() - self._pan_from
            self._pan_from = event.position()
            self.update()
            return
        if self.photo is None:
            return
        p = self.to_image(event.position())
        self.hover = p
        if self.state == PROFILE:
            self.s2 = p
        elif self.state == MINOR:
            self.s3 = p
        elif self.state == SWEEP and np.linalg.norm(p - self.axis[-1]) >= 2.0:
            self.axis.append(p)
            self.update_preview()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_from = None
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.state == PROFILE:
            if np.linalg.norm(self.s2 - self.s1) < 4:
                self.reset_stroke()
            else:
                self.s3 = self.s2.copy()
                self.set_state(MINOR)
        elif self.state == SWEEP:
            self.finish_part()
        self.update()

    def add_outline_point(self, p):
        if len(self.outline) >= 3 and np.linalg.norm(p - self.outline[0]) * self.zoom < 10:
            self.finish_outline()
        elif not self.outline or np.linalg.norm(p - self.outline[-1]) * self.zoom >= 3:
            self.outline.append(p)

    def finish_outline(self):
        points = [[float(x), float(y)] for x, y in self.outline]
        first = points[0]
        spec = PartSpec(kind=self.win.kind(), s1=list(first), s2=list(first), s3=list(first), section=points)
        try:
            self.model.add_part(spec)
        except ValueError as err:  # keep the points, so that the last ones can be corrected
            self.win.statusBar().showMessage(f"Part not added: {err} Backspace removes the last point.", 8000)
            return
        self.reset_stroke()
        self.win.parts_changed()

    def draw_outline(self, painter):
        points = self.outline + ([self.hover] if self.hover is not None else [])
        painter.setPen(pen("#448aff", 2.0))
        painter.drawPolyline(polygon(points))
        painter.setPen(pen("#ff5252", 7.0))
        painter.drawPoints(polygon(self.outline))
        painter.setPen(pen("#69f0ae", 11.0))  # a click here closes the outline
        painter.drawPoint(QPointF(*self.outline[0]))

    def keyPressEvent(self, event):
        if self.selecting and event.key() == Qt.Key.Key_Escape:
            self.win.reject_selection()
        elif self.selecting and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.win.accept_selection()
        elif event.key() == Qt.Key.Key_Escape:
            self.reset_stroke()
        elif self.outline and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_outline()
        elif self.outline and event.key() == Qt.Key.Key_Backspace:
            self.outline.pop()
            self.update()
        else:
            super().keyPressEvent(event)

    def update_preview(self):
        try:
            self.preview = self.model.build(self.current_spec())
        except ValueError:
            self.preview = None

    def finish_part(self):
        try:
            self.model.add_part(self.current_spec())
        except ValueError as err:
            self.win.statusBar().showMessage(f"Part not added: {err}", 5000)
        self.reset_stroke()
        self.win.parts_changed()

    # --- drawing ---------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#2b2b2b"))
        if self.photo is None:
            painter.setPen(QColor("#bbbbbb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a photo to start (File > Open photo)")
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setTransform(QTransform(self.zoom, 0, 0, self.zoom, self.pan.x(), self.pan.y()))
        painter.drawImage(0, 0, self.photo)
        if self.show_edges and self.edge_overlay is not None:
            painter.drawImage(0, 0, self.edge_overlay)
        if self.mask_overlay is not None:
            painter.drawImage(0, 0, self.mask_overlay)
        if self.suggestion_overlay is not None:
            painter.drawImage(0, 0, self.suggestion_overlay)
        for x, y, label in self.clicks:
            painter.setPen(pen("#69f0ae" if label else "#ff5252", 9.0))
            painter.drawPoint(QPointF(x, y))

        for i, result in enumerate(self.model.results):
            color = "#ffca28" if i in self.highlight else PART_COLORS[i % len(PART_COLORS)]
            self.draw_result(painter, result, color)
        if self.preview is not None:
            self.draw_result(painter, self.preview, "#ffffff", show_hits=True)
        self.draw_strokes(painter)

    def draw_result(self, painter, result, color, show_hits=False):
        rings = project(result.rings())
        idx = ring_outline_points(result)
        painter.setPen(pen(color, 1.0))
        for i in idx[1:-1]:
            painter.drawPolygon(polygon(rings[i]))
        painter.setPen(pen(color, 2.0))
        painter.drawPolygon(polygon(rings[0]))
        painter.drawPolygon(polygon(rings[-1]))
        # silhouette: the outermost ring points on each side of the axis
        centers = project(result.centers)
        left, right = [], []
        for i in range(len(rings)):
            d = centers[min(i + 1, len(centers) - 1)] - centers[max(i - 1, 0)]
            n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
            side = (rings[i] - centers[i]) @ n
            left.append(rings[i][np.argmin(side)])
            right.append(rings[i][np.argmax(side)])
        painter.drawPolyline(polygon(left))
        painter.drawPolyline(polygon(right))
        painter.setPen(pen(color, 1.0, Qt.PenStyle.DashLine))
        painter.drawPolyline(polygon(centers))
        if show_hits and len(result.hits):
            painter.setPen(pen("#ff4081", 4.0))
            painter.drawPoints(polygon(result.hits))

    def draw_strokes(self, painter):
        if self.outline:
            self.draw_outline(painter)
        if self.state == IDLE:
            return
        kind = self.win.kind()
        painter.setPen(pen("#ff5252", 2.0))
        painter.drawLine(QPointF(*self.s1), QPointF(*self.s2))
        if self.state in (MINOR, READY, SWEEP) and self.s3 is not None:
            painter.setPen(pen("#69f0ae", 2.0))
            if kind != "rect":
                c = 0.5 * (self.s1 + self.s2)
                painter.drawLine(QPointF(*c), QPointF(*self.s3))
                painter.setPen(pen("#448aff", 2.0))
                outline = (
                    ellipse_outline(self.s1, self.s2, self.s3) if kind == "circle"
                    else placed_outline(self.s1, self.s2, self.s3, self.win.section)
                )
                painter.drawPolyline(polygon(outline))
            else:
                painter.drawLine(QPointF(*self.s2), QPointF(*self.s3))
                s4 = self.s1 + (self.s3 - self.s2)
                painter.setPen(pen("#448aff", 1.5, Qt.PenStyle.DashLine))
                painter.drawPolyline(polygon([self.s3, s4, self.s1]))
        if self.state == SWEEP and len(self.axis) > 1:
            painter.setPen(pen("#448aff", 2.0))
            painter.drawPolyline(polygon(self.axis))


class ExportDialog(QDialog):
    """Detail level and collider choices before saving."""

    def __init__(self, parent, model):
        super().__init__(parent)
        self.setWindowTitle("Export model")
        layout = QFormLayout(self)
        self.detail = QComboBox()
        for i, level in enumerate(LOD_LEVELS):
            self.detail.addItem(f"{level.label} ({level.name}) - {model.triangle_count(i):,} triangles")
        self.detail.addItem("All levels, one file each (_LOD0, _LOD1, _LOD2)")
        layout.addRow("Detail:", self.detail)
        self.colliders = QCheckBox("Add physics colliders")
        self.colliders.setChecked(True)
        layout.addRow(self.colliders)
        self.merge = QCheckBox("Merge parts into one closed mesh")
        self.merge.setToolTip("For engines and tools that need a single object. Surfaces inside the model are removed.")
        layout.addRow(self.merge)
        merge_note = QLabel("Part-level editing is kept in the project file, not in the merged file.")
        merge_note.setStyleSheet("color: #888;")
        layout.addRow(merge_note)
        note = QLabel(
            "Godot builds the collision shapes automatically on import.\n"
            "For other engines, the collider shapes are saved to *_colliders.json\n"
            "(.obj files get only the json)."
        )
        note.setStyleSheet("color: #888;")
        layout.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def values(self):
        i = self.detail.currentIndex()
        levels = list(range(len(LOD_LEVELS))) if i == len(LOD_LEVELS) else [i]
        return levels, self.colliders.isChecked(), self.merge.isChecked()


class MainWindow(QMainWindow):
    def __init__(self, image_path=None):
        super().__init__()
        self.setWindowTitle("3-Sweep")
        self.model = Model()
        self.section = []  # cross-section for new free-form parts
        self.saved_state = None  # what the project file on disk holds, see files.work_state
        self.segmenter = None
        self.suggestion = None
        self.depth_model = None
        self.depth_suggestion = None
        self.job_id = 0
        self.jobs = {}
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.hint_label = QLabel()
        self.statusBar().addWidget(self.hint_label, 1)
        self.canvas = Canvas(self)
        self.setCentralWidget(self.canvas)
        self._build_menus()
        self._build_toolbar()
        self.resize(1300, 860)
        self.viewer_procs = []
        self.view3d = None
        self.multiview_window = None
        if image_path and Path(image_path).suffix.lower() == ".json":
            self.load_project(image_path)
        elif image_path:
            self.load_image(image_path)

    # --- UI setup --------------------------------------------------------

    def _action(self, menu, text, slot, shortcut=None):
        act = QAction(text, self)
        act.triggered.connect(slot)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        menu.addAction(act)
        return act

    def _build_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        self._action(file_menu, "Open photo...", self.open_image, "Ctrl+O")
        self._action(file_menu, "Open project...", self.open_project, "Ctrl+Shift+O")
        self._action(file_menu, "Save project...", self.save_project, "Ctrl+S")
        file_menu.addSeparator()
        self._action(file_menu, "Export model (.glb / .obj)...", self.export_model, "Ctrl+E")
        edit_menu = self.menuBar().addMenu("&Edit")
        self._action(edit_menu, "Undo last part", self.undo_part, "Ctrl+Z")
        self._action(edit_menu, "Delete all parts", self.clear_parts)
        view_menu = self.menuBar().addMenu("&View")
        self._action(view_menu, "Fit photo to window", lambda: self.canvas.fit_view(), "F")
        self._action(view_menu, "Show 3D", self.show_3d, "Ctrl+3")
        self._action(view_menu, "Show 3D in Polyscope", self.show_3d_polyscope)
        view_menu.addSeparator()
        self.fill_act = QAction("Fill background in texture", self)
        self.fill_act.setCheckable(True)
        self.fill_act.setChecked(True)
        self.fill_act.setToolTip(
            "Repaints the background around the parts with the object's own colors\n"
            "before it is used as texture. Turn off to keep the original photo."
        )
        self.fill_act.toggled.connect(self.toggle_fill)
        view_menu.addAction(self.fill_act)
        self.mirror_act = QAction("Mirror texture on the back", self)
        self.mirror_act.setCheckable(True)
        self.mirror_act.setToolTip(
            "The back of a part is not in the photo, so it copies the front.\n"
            "Off: the front is repeated, so text reads the right way round.\n"
            "On: the front is mirrored, which hides the seam at the sides."
        )
        self.mirror_act.toggled.connect(self.toggle_mirror)
        view_menu.addAction(self.mirror_act)
        view_menu.addSeparator()
        self._action(view_menu, "Multiple photos (front, side, back)...", self.show_multiview, "Ctrl+4")

    def _build_toolbar(self):
        tb = QToolBar("Tools")
        tb.setMovable(False)
        self.addToolBar(tb)

        tb.addWidget(QLabel(" Primitive: "))
        self.kind_box = QComboBox()
        self.kind_box.addItems(["Cylinder", "Cuboid", "Free-form", "Outline: flat", "Outline: round"])
        self.kind_box.currentIndexChanged.connect(self.kind_changed)
        tb.addWidget(self.kind_box)
        self.section_act = QAction("Edit cross-section...", self)
        self.section_act.setToolTip("Draws the closed curve that new free-form parts use as their cross-section.")
        self.section_act.triggered.connect(self.edit_section)
        self.section_act.setVisible(False)
        tb.addAction(self.section_act)

        self.straight_box = QCheckBox("Straight axis")
        tb.addWidget(self.straight_box)

        tb.addWidget(QLabel("  Size along axis: "))
        self.radius_box = QComboBox()
        self.radius_box.addItems(["Free", "Constant", "Linear"])
        tb.addWidget(self.radius_box)

        self.flat_box = QCheckBox("Flat curves")
        self.flat_box.setChecked(True)
        self.flat_box.setToolTip(
            "Curved cylinders (e.g. a mug handle) lie parallel to the photo.\n"
            "Turn off when a curved part really bends toward or away from the camera."
        )
        tb.addWidget(self.flat_box)

        self.flip_box = QCheckBox("Flip depth")
        self.flip_box.setToolTip("Use when the part comes out tilted the wrong way (toward the camera instead of away).")
        tb.addWidget(self.flip_box)
        tb.addSeparator()

        self.edges_box = QCheckBox("Show edges")
        self.edges_box.toggled.connect(self.toggle_edges)
        tb.addWidget(self.edges_box)
        tb.addWidget(QLabel(" Edge sensitivity: "))
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(3, 30)
        self.sens_slider.setValue(10)
        self.sens_slider.setFixedWidth(120)
        self.sens_slider.sliderReleased.connect(self.sensitivity_changed)
        tb.addWidget(self.sens_slider)
        tb.addSeparator()

        for text, slot in (("Undo part", self.undo_part), ("Show 3D", self.show_3d), ("Export", self.export_model)):
            act = QAction(text, self)
            act.triggered.connect(slot)
            tb.addAction(act)

        self.addToolBarBreak()
        tb = QToolBar("Object selection")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.multiview_act = QAction("Multiple photos...", self)
        self.multiview_act.setToolTip("Adds photos from the sides and the back, for a measured depth instead of a guessed one.")
        self.multiview_act.triggered.connect(self.show_multiview)
        tb.addAction(self.multiview_act)
        tb.addSeparator()
        self.select_act = QAction("Select object (AI)", self)
        self.select_act.setCheckable(True)
        self.select_act.setToolTip(
            "Click an object to find its outline. Parts then snap to that outline.\n"
            "Runs on this computer; the photo is not sent anywhere."
        )
        self.select_act.toggled.connect(self.toggle_selecting)
        self.accept_act = QAction("Accept", self)
        self.accept_act.triggered.connect(self.accept_suggestion)
        self.reject_act = QAction("Reject", self)
        self.reject_act.triggered.connect(self.reject_suggestion)
        self.clear_mask_act = QAction("Clear selection", self)
        self.clear_mask_act.triggered.connect(self.clear_selection)
        self.depth_act = QAction("Suggest depth (AI)", self)
        self.depth_act.setToolTip(
            "Checks whether each tilted part leans toward the camera or away from it.\n"
            "Runs on this computer; the photo is not sent anywhere."
        )
        self.depth_act.triggered.connect(self.suggest_depth)
        tb.addActions([self.select_act, self.depth_act, self.accept_act, self.reject_act, self.clear_mask_act])
        self.select_status = QLabel()
        tb.addWidget(self.select_status)
        self.update_selection_actions()

    # --- object selection (AI suggestion) --------------------------------

    def update_selection_actions(self):
        self.accept_act.setEnabled(self.suggestion is not None or bool(self.depth_suggestion))
        self.reject_act.setEnabled(bool(self.canvas.clicks) or bool(self.depth_suggestion))
        self.clear_mask_act.setEnabled(self.model.mask is not None)

    def toggle_selecting(self, on):
        if on and not (self.require_image() and self.load_segmenter()):
            self.select_act.setChecked(False)
            return
        self.canvas.selecting = on
        self.drop_suggestion()
        self.canvas.reset_stroke()
        self.canvas.setFocus()

    def load_segmenter(self):
        if self.segmenter is None:
            try:
                self.segmenter = MobileSam()
            except SegmenterUnavailable as err:
                QMessageBox.information(self, "Select object", str(err))
            except Exception as err:
                QMessageBox.warning(self, "Select object", f"Could not load the model: {err}")
        return self.segmenter is not None

    def add_click(self, p, on_object):
        h, w = self.model.image.shape[:2]
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            return
        if not on_object and not self.canvas.clicks:
            self.select_status.setText(" Click the object first.")
            return
        self.canvas.clicks.append((float(p[0]), float(p[1]), int(on_object)))
        self.suggestion = None
        self.canvas.suggestion_overlay = None
        self.job_id += 1
        job = BackgroundJob(
            self.job_id, self.segmenter.segment, self.model.image,
            [c[:2] for c in self.canvas.clicks], [c[2] for c in self.canvas.clicks],
        )
        job.signals.done.connect(self.suggestion_ready)
        job.signals.failed.connect(self.suggestion_failed)
        self.jobs[self.job_id] = job.signals  # keep alive until it reports back
        self.select_status.setText(" Finding the outline...")
        self.update_selection_actions()
        self.canvas.update()
        self.pool.start(job)

    def suggestion_ready(self, job_id, mask):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id:  # rejected, or a newer click is on its way
            return
        if not mask.any():
            self.suggestion_failed(job_id, "nothing found there")
            return
        self.suggestion = mask
        self.canvas.suggestion_overlay = mask_overlay(mask, (255, 202, 40), 70)
        self.select_status.setText(" AI suggestion - accept or reject it.")
        self.update_selection_actions()
        self.canvas.update()

    def suggestion_failed(self, job_id, message):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id:
            return
        self.drop_suggestion()
        self.select_status.setText(f" No outline: {message}")

    def drop_suggestion(self):
        self.depth_suggestion = None
        self.canvas.highlight = set()
        self.job_id += 1  # results still on their way are ignored
        self.suggestion = None
        self.canvas.clicks = []
        self.canvas.suggestion_overlay = None
        self.select_status.setText("")
        self.update_selection_actions()
        self.canvas.update()

    def accept_suggestion(self):
        if self.depth_suggestion:
            self.accept_depth()
        else:
            self.accept_selection()

    def reject_suggestion(self):
        if self.depth_suggestion:
            self.drop_depth_suggestion()
        else:
            self.reject_selection()

    def suggest_depth(self):
        if not self.require_image():
            return
        if not self.model.results:
            QMessageBox.information(self, "3-Sweep", "Model at least one part first.")
            return
        if self.depth_model is None:
            try:
                self.depth_model = DepthAnything()
            except SegmenterUnavailable as err:
                QMessageBox.information(self, "Suggest depth", str(err))
                return
            except Exception as err:
                QMessageBox.warning(self, "Suggest depth", f"Could not load the model: {err}")
                return
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.job_id += 1
        job = BackgroundJob(self.job_id, self.depth_model.nearness, self.model.image)
        job.signals.done.connect(self.depth_ready)
        job.signals.failed.connect(self.suggestion_failed)
        self.jobs[self.job_id] = job.signals
        self.select_status.setText(" Estimating depth...")
        self.pool.start(job)

    def depth_ready(self, job_id, nearness):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id:
            return
        flips = self.model.depth_suggestions(nearness)
        if not flips:
            self.select_status.setText(" Depth (AI): no change suggested.")
            return
        self.depth_suggestion = flips
        self.canvas.highlight = set(flips)
        names = ", ".join(str(i + 1) for i in flips)
        self.select_status.setText(f" AI suggestion: part {names} may lean the other way - accept or reject.")
        self.update_selection_actions()
        self.canvas.update()

    def accept_depth(self):
        flips = self.depth_suggestion
        self.model.flip_parts(flips)
        self.drop_depth_suggestion()
        self.parts_changed()
        self.select_status.setText(f" Depth flipped for {len(flips)} part(s).")

    def drop_depth_suggestion(self):
        self.depth_suggestion = None
        self.canvas.highlight = set()
        self.select_status.setText("")
        self.update_selection_actions()
        self.canvas.update()

    def accept_selection(self):
        if self.suggestion is None:
            return
        self.apply_mask(self.suggestion)
        self.select_act.setChecked(False)

    def reject_selection(self):
        self.drop_suggestion()

    def clear_selection(self):
        self.apply_mask(None)

    def apply_mask(self, mask):
        before = len(self.model.results)
        self.model.set_mask(mask)
        self.drop_suggestion()
        self.canvas.refresh_edges()
        self.parts_changed()
        lost = before - len(self.model.results)
        if lost:
            self.statusBar().showMessage(f"{lost} part(s) could not be rebuilt with the new outline.", 6000)

    # --- state for the canvas -------------------------------------------

    def kind(self):
        return ("circle", "rect", "free", "plate", "lathe")[self.kind_box.currentIndex()]

    def kind_changed(self, _index):
        free = self.kind() == "free"
        self.section_act.setVisible(free)
        self.canvas.reset_stroke()
        if free and not self.section:
            self.edit_section()

    def edit_section(self):
        section = edit_section(self, self.section)
        if section is not None:
            self.section = section
        elif not self.section:  # cancelled before there was any curve
            self.kind_box.setCurrentIndex(0)
        self.canvas.reset_stroke()

    def part_options(self):
        return {
            "straight_axis": self.straight_box.isChecked(),
            "radius_mode": ("free", "constant", "linear")[self.radius_box.currentIndex()],
            "flip_depth": self.flip_box.isChecked(),
            "flat_curves": self.flat_box.isChecked(),
            "section": [list(p) for p in self.section] if self.kind() == "free" else [],
        }

    def show_hint(self, text):
        if text == HINTS[IDLE] and hasattr(self, "kind_box") and self.kind() in OUTLINE_KINDS:
            text = OUTLINE_HINT
        self.hint_label.setText(text)

    def parts_changed(self):
        if self.depth_suggestion:
            self.drop_depth_suggestion()
        n = len(self.model.results)
        self.setWindowTitle(f"3-Sweep - {Path(self.model.image_path).name} - {n} part{'s' if n != 1 else ''}")
        self.canvas.update()
        if self.view3d is not None and self.view3d.isVisible():
            self.view3d.refresh()
        if self.multiview_window is not None and self.multiview_window.isVisible():
            self.multiview_window.refresh()

    # --- actions ---------------------------------------------------------

    def require_image(self):
        if self.model.image is None:
            QMessageBox.information(self, "3-Sweep", "Open a photo first.")
            return False
        return True

    def has_unsaved_parts(self):
        return bool(self.model.specs or self.model.multiview) and work_state(self.model) != self.saved_state

    def ask_unsaved(self, question):
        """"save", "discard" or "cancel"."""
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved parts")
        box.setIcon(QMessageBox.Icon.Warning)
        n = len(self.model.specs)
        box.setText(f"{n} part{'s are' if n != 1 else ' is'} not saved in a project file.")
        if not n:
            box.setText("The photos and points marked for multiple photos are not saved in a project file.")
        box.setInformativeText(question)
        save = box.addButton("Save project...", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(save)
        box.setEscapeButton(box.addButton(QMessageBox.StandardButton.Cancel))
        box.exec()
        return {save: "save", discard: "discard"}.get(box.clickedButton(), "cancel")

    def may_discard_parts(self, question):
        """NFR23: True when nothing would be lost, or the user agreed to lose it."""
        if not self.has_unsaved_parts():
            return True
        answer = self.ask_unsaved(question)
        return self.save_project() if answer == "save" else answer == "discard"

    def open_image(self):
        if not self.may_discard_parts("Save them before opening another photo?"):
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open photo", str(PROJECT_ROOT / "samples"), "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if path:
            self.load_image(path)

    def confirm_image_rights(self):
        """FR23: shown once, before the first image is opened."""
        settings = app_settings()
        if settings.value("image_rights_accepted", False, type=bool):
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Before you open an image")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(IMAGE_RIGHTS_NOTICE)
        ok = box.addButton("I understand", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not ok:
            return False
        settings.setValue("image_rights_accepted", True)
        return True

    def load_image(self, path):
        if not self.confirm_image_rights():
            return
        try:
            self.model.load_image(path, self.sens_slider.value() / 10)
        except (OSError, ValueError, cv2.error) as err:  # cv2.error: e.g. an empty file
            reason = "the file is empty or is not an image" if isinstance(err, cv2.error) else err
            QMessageBox.warning(self, "3-Sweep", f"Could not open photo: {reason}")
            return
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.canvas.set_image(self.model.image)
        self.parts_changed()

    def open_project(self):
        if not self.may_discard_parts("Save them before opening another project?"):
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", str(PROJECT_ROOT / "samples"), "3-Sweep project (*.json)"
        )
        if path:
            self.load_project(path)

    def load_project(self, path):
        if not self.confirm_image_rights():
            return
        # Read into a separate model first, so that a damaged file (which can
        # fail in any way, at any point) leaves the current work as it is.
        opened = Model()
        try:
            opened.load(path)
            opened.part_meshes()
            in_file = parts_in_file(path)
            lost = in_file - len(opened.results)
            if lost and not opened.results:
                raise ValueError("none of its parts could be read")
        except Exception as err:
            reason = str(err) if isinstance(err, (OSError, ValueError)) else f"unexpected content ({err})"
            QMessageBox.warning(self, "3-Sweep", f"Could not open project: {reason}")
            return
        vars(self.model).update(vars(opened))
        self.saved_state = work_state(self.model)
        if lost > 0:
            QMessageBox.warning(
                self, "3-Sweep",
                f"{lost} of the {in_file} parts in this project could not be read and are missing.\n\n"
                "The file itself is unchanged. Save under another name to keep it that way.",
            )
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.sens_slider.setValue(round(self.model.sensitivity * 10))
        self.fill_act.setChecked(self.model.fill_texture)
        self.mirror_act.setChecked(self.model.back_texture == "mirror")
        self.canvas.set_image(self.model.image)
        self.parts_changed()

    def save_project(self):
        """Returns True if the project is now on the disk."""
        if not self.require_image():
            return False
        default = str(Path(self.model.image_path).with_suffix(".json"))
        path, _ = QFileDialog.getSaveFileName(self, "Save project", default, "3-Sweep project (*.json)")
        if not path:
            return False
        try:
            self.model.save(path)
        except OSError as err:
            QMessageBox.warning(self, "3-Sweep", f"Could not save the project: {err}\n\nYour parts are still open.")
            return False
        self.saved_state = work_state(self.model)
        self.statusBar().showMessage(f"Saved {path}", 4000)
        return True

    def undo_part(self):
        self.model.remove_last()
        self.canvas.reset_stroke()
        if self.model.image is not None:
            self.parts_changed()

    def clear_parts(self):
        if not self.may_discard_parts("Save them before deleting all parts?"):
            return
        self.model.clear()
        self.canvas.reset_stroke()
        if self.model.image is not None:
            self.parts_changed()

    def toggle_mirror(self, on):
        self.model.back_texture = "mirror" if on else "repeat"
        self.parts_changed()

    def toggle_fill(self, on):
        self.model.fill_texture = on
        self.parts_changed()

    def toggle_edges(self, on):
        self.canvas.show_edges = on
        self.canvas.update()

    def sensitivity_changed(self):
        if self.model.image is None:
            return
        self.model.set_sensitivity(self.sens_slider.value() / 10)
        self.canvas.refresh_edges()
        self.parts_changed()

    def show_3d(self):
        if not self.require_image():
            return
        if not self.model.results:
            QMessageBox.information(self, "3-Sweep", "Model at least one part first.")
            return
        try:
            if self.view3d is None:
                from .view3d import View3D

                self.view3d = View3D(self.model, export_callback=self.export_model)
            self.view3d.refresh(reset_camera=not self.view3d.isVisible())
            self.view3d.show()
            self.view3d.raise_()
            self.view3d.activateWindow()
        except Exception as err:  # e.g. no OpenGL: fall back to the Polyscope window
            self.view3d = None
            self.statusBar().showMessage(f"Built-in 3D view failed ({err}); trying Polyscope.", 6000)
            self.show_3d_polyscope()

    def show_multiview(self):
        """Model from up to four photos; the open photo is the front."""
        if not self.require_image():
            return
        if self.multiview_window is None:
            from .multiview_window import MultiViewWindow

            self.multiview_window = MultiViewWindow(self)
        self.multiview_window.refresh()
        self.multiview_window.show()
        self.multiview_window.raise_()
        self.multiview_window.activateWindow()

    def show_3d_polyscope(self):
        """Polyscope viewer in a separate process (Polyscope runs its own main loop).

        Windows Smart App Control can block Polyscope's DLL; the built-in
        view above does not need it.
        """
        if not self.require_image() or not self.model.results:
            return
        folder = Path(tempfile.mkdtemp(prefix="threesweep_"))
        scene = folder / "scene.npz"
        try:
            save_scene(scene, self.model.part_meshes(), self.model.texture_image())
        except OSError as err:
            QMessageBox.warning(self, "3-Sweep", f"Could not open the Polyscope viewer: {err}")
            return
        out = Path(self.model.image_path).with_name(Path(self.model.image_path).stem + "_edited.glb")
        proc = subprocess.Popen(
            [sys.executable, "-m", "threesweep.viewer", str(scene), "--out", str(out)], cwd=str(PROJECT_ROOT)
        )
        self.viewer_procs.append(proc)
        self.statusBar().showMessage("Polyscope viewer opened in a new window. Its exports go next to the photo.", 6000)

    def export_model(self):
        if not self.require_image():
            return
        if not self.model.results:
            QMessageBox.information(self, "3-Sweep", "Model at least one part first.")
            return
        dialog = ExportDialog(self, self.model)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        levels, with_colliders, merge = dialog.values()
        default = str(Path(self.model.image_path).with_suffix(".glb"))
        path, _ = QFileDialog.getSaveFileName(
            self, "Export model", default, "glTF binary (*.glb);;Wavefront OBJ (*.obj)"
        )
        if not path:
            return
        path = Path(path)
        colliders = self.model.colliders() if with_colliders else None
        frame = export_frame(self.model.part_meshes(0))  # same placement for every LOD file
        written, pieces = [], 1
        texture = self.model.texture_image()
        try:
            for lod in levels:
                target = path if len(levels) == 1 else path.with_name(f"{path.stem}_{LOD_LEVELS[lod].name}{path.suffix}")
                meshes = self.model.part_meshes(lod)
                if merge:
                    merged = merge_parts(meshes, path.stem)
                    meshes, pieces = [merged.mesh], max(pieces, merged.pieces)
                written += export_model(target, meshes, texture, colliders, frame)
        except MergeError as err:
            QMessageBox.warning(self, "3-Sweep", str(err))
            return
        except (OSError, ValueError) as err:
            QMessageBox.warning(self, "3-Sweep", f"Export failed: {err}")
            return
        text = "Exported:\n" + "\n".join(str(p) for p in written)
        if pieces > 1:
            text += (
                f"\n\nThe merged mesh consists of {pieces} separate pieces, because some parts do not "
                "touch. Move them together in the 3D view if you need one connected piece."
            )
        QMessageBox.information(self, "3-Sweep", text)

    def closeEvent(self, event):
        if not self.may_discard_parts("Save them before closing?"):
            event.ignore()
            return
        self.job_id += 1
        self.pool.waitForDone(5000)
        for proc in self.viewer_procs:
            if proc.poll() is None:
                proc.terminate()
        if self.view3d is not None:
            self.view3d.close()
        if self.multiview_window is not None:
            self.multiview_window.close()
        super().closeEvent(event)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    app = QApplication(sys.argv[:1])
    window = MainWindow(argv[0] if argv else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
