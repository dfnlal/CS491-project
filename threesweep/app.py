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
A click without dragging chooses the part under it. Esc cancels. Right or
middle drag, or Space and drag, pans; the wheel zooms. All keys: shortcuts.py.
"""

import subprocess
import sys
import tempfile
from dataclasses import replace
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
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolBar,
    QWidget,
)

from .files import parts_in_file, work_state
from .freeform import placed_outline
from .history import History
from .outline import OUTLINE_KINDS
from .part_guide import PartGuide
from .picking import part_at
from .section_editor import edit_section
from .shortcuts import Keys, ShortcutsDialog, key_name
from .theme import BACK, FAINT, SELECTED, STROKES, TEXT, apply_theme, icon
from .union import MergeError, merge_parts
from .widgets import (
    Caption, Check, Column, PartsList, PinchZoom, Section, StartPage, StepStrip, hide_while_empty, key_line,
    leave_keys_to_the_photo, note, segments, tool_list,
)
from .workspace import BESIDE, FULL, HIDDEN, ONE, SEVERAL, Workspace
from .export import export_frame, export_model, save_scene
from .gameready import LOD_LEVELS
from .geometry import project
from .model import Model, PartSpec, ring_outline_points
from .primitives import ellipse_outline
from .depth import DepthAnything
from .segmentation import MobileSam, SegmenterUnavailable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DROPPED = (".json", ".png", ".jpg", ".jpeg", ".bmp", ".webp")  # files that can be dropped on the window
PART_COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#4db6ac", "#f06292"]

IDLE, PROFILE, MINOR, READY, SWEEP = range(5)
HINTS = {IDLE: 0, PROFILE: 0, MINOR: 1, READY: 2, SWEEP: 2}  # the step of the chosen shape, see STEPS
SHAPES = (  # kind, icon is the same, name, tooltip
    ("circle", "Cylinder", "Round parts: cups, bottles, handles, pipes."),
    ("rect", "Cuboid", "Parts with a rectangular base: boxes, boards, table legs."),
    ("free", "Free-form", "Parts with a cross-section that you draw yourself."),
    ("plate", "Flat outline", "Thin parts that face the camera, such as a fin: click around them."),
    ("lathe", "Round outline", "Turned parts seen from the side, such as a vase: click around them."),
)
ALONG = "Drag along the part, from this end to the other. Hold Shift to keep it straight."
AROUND = (("Corners", "Click around the part, corner by corner."), ("Close", "Go on, or close it: click the first point or press Enter."))
STEPS = {
    "circle": (("Width", "Drag across one end of the part, from edge to edge."),
               ("Depth", "Move the mouse until the ellipse lies on the round end, then click."), ("Length", ALONG)),
    "rect": (("First edge", "Drag along one edge of the base, from corner to corner."),
             ("Second edge", "Move the mouse to the next corner of the base, then click."), ("Length", ALONG)),
    "free": (("Width", "Drag across one end of the part, from edge to edge."),
             ("Depth", "Move the mouse until the curve lies on the end of the part, then click."), ("Length", ALONG)),
    "plate": AROUND,
    "lathe": AROUND,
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


def recent_files():
    """Photos and projects opened or saved lately, the last one first."""
    paths = app_settings().value("recent", []) or []
    return [p for p in ([paths] if isinstance(paths, str) else paths) if Path(p).is_file()]


def remember_file(path):
    path = str(Path(path).resolve())
    app_settings().setValue("recent", [path, *(p for p in recent_files() if p != path)][:6])


SELECT_HINT = "Click the object to find its outline. Shift+click what does not belong to it. Enter accepts, Esc rejects."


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


def leveled(start, p):
    """p moved so that the line from start is level, upright or diagonal (Shift)."""
    d = p - start
    angle = np.round(np.arctan2(d[1], d[0]) / (np.pi / 4)) * np.pi / 4
    along = np.array([np.cos(angle), np.sin(angle)])
    return start + (d @ along) * along


class Canvas(PinchZoom, QWidget):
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
        self.fitted = True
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
        self.fitted = True
        w, h = self.photo.width(), self.photo.height()
        self.zoom = 0.95 * min(self.width() / w, self.height() / h)
        self.pan = QPointF((self.width() - w * self.zoom) / 2, (self.height() - h * self.zoom) / 2)
        self.update()

    def to_image(self, pos):
        return np.array([(pos.x() - self.pan.x()) / self.zoom, (pos.y() - self.pan.y()) / self.zoom])

    def resizeEvent(self, event):
        if self.fitted:
            self.fit_view()

    def zoom_at(self, p, factor):
        img = self.to_image(p)
        self.zoom = float(np.clip(self.zoom * factor, 0.05, 40))
        self.pan = QPointF(p.x() - img[0] * self.zoom, p.y() - img[1] * self.zoom)
        self.fitted = False
        self.update()

    def zoom_by(self, factor):
        self.zoom_at(QPointF(self.width() / 2, self.height() / 2), factor)

    def wheelEvent(self, event):
        self.zoom_at(event.position(), 1.15 ** (event.angleDelta().y() / 120))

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
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or self.win.keys.space:
            self._pan_from = event.position()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.win.keys.set_shift(bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        p = self.to_image(event.position())
        if self.win.kind() in OUTLINE_KINDS and not self.selecting:
            self.add_outline_point(leveled(self.outline[-1], p) if self.win.keys.shift and self.outline else p)
            self.update()
            return
        if self.selecting:
            self.win.add_click(p, not event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            return
        if self.state == IDLE:
            self.win.guide.begin()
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
            self.fitted = False
            self.update()
            return
        if self.photo is None:
            return
        self.win.keys.set_shift(bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        shift = self.win.keys.shift
        p = self.to_image(event.position())
        self.hover = leveled(self.outline[-1], p) if shift and self.outline else p
        if self.state == PROFILE:
            self.s2 = leveled(self.s1, p) if shift else p
        elif self.state == MINOR:
            self.s3 = p
        elif self.state == SWEEP and np.linalg.norm(p - self.axis[-1]) >= 2.0:
            self.axis.append(p)
            self.win.guide.follow(self.current_spec())
            self.update_preview()
        self.update()

    def mouseReleaseEvent(self, event):
        if self._pan_from is not None:
            self._pan_from = None
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.state == SWEEP:
            self.win.guide.finish(self.current_spec())
        if self.state == PROFILE:
            if np.linalg.norm(self.s2 - self.s1) < 4:
                self.win.select_part(part_at(self.model.results, self.s1, 4 / self.zoom))
                self.reset_stroke()
            else:
                self.win.select_part(None)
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
            self.win.show_hint(int(len(self.outline) >= 3))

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
        painter.setPen(pen(STROKES[2], 2.0))
        painter.drawPolyline(polygon(points))
        painter.setPen(pen(STROKES[0], 7.0))
        painter.drawPoints(polygon(self.outline))
        painter.setPen(pen(STROKES[1], 11.0))  # a click here closes the outline
        painter.drawPoint(QPointF(*self.outline[0]))

    def drawing(self):
        """True while something is begun that is not a part yet."""
        return self.state != IDLE or bool(self.outline) or bool(self.selecting and self.clicks)

    def step_back(self):
        """Take back the last point or stroke, see Keys."""
        if not self.drawing():
            return "other" if self.selecting else ""
        if self.selecting:
            self.win.remove_click()
        elif self.outline:
            self.outline.pop()
            self.win.show_hint(int(len(self.outline) >= 3))
        elif self.state in (READY, SWEEP):
            self.axis, self.preview = [], None
            self.set_state(READY if self.state == SWEEP else MINOR)
        else:
            self.reset_stroke()
        self.update()
        return "drawing"

    def cancel(self):
        drawing = self.drawing() or self.selecting
        if self.selecting:
            self.win.select_act.setChecked(False)
        self.reset_stroke()
        return drawing

    def pick_tool(self, i):
        if 0 <= i < len(SHAPES):
            self.win.kind_box.setCurrentIndex(i)
        return 0 <= i < len(SHAPES)

    def keyPressEvent(self, event):
        if self.selecting and event.key() == Qt.Key.Key_Escape:
            self.win.reject_selection()
        elif self.selecting and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.win.accept_selection()
        elif event.key() == Qt.Key.Key_Escape:
            if not self.cancel():
                self.win.select_part(None)
        elif self.outline and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_outline()
        elif not self.win.keys.press(event):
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
        painter.fillRect(self.rect(), QColor(BACK))
        if self.photo is None:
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
        painter.setOpacity(1.0 if self.win.selected is None else 0.45)

        for i, result in enumerate(self.model.results):
            color = "#ffca28" if i in self.highlight else PART_COLORS[i % len(PART_COLORS)]
            self.draw_result(painter, result, color)
        painter.setOpacity(1.0)
        if self.preview is not None:
            self.draw_result(painter, self.preview, "#ffffff", show_hits=True)
        if self.win.selected is not None:
            self.draw_result(painter, self.model.results[self.win.selected], SELECTED)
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
        painter.setPen(pen(STROKES[0], 3.0))
        painter.drawLine(QPointF(*self.s1), QPointF(*self.s2))
        if self.state in (MINOR, READY, SWEEP) and self.s3 is not None:
            painter.setPen(pen(STROKES[1], 3.0))
            if kind != "rect":
                c = 0.5 * (self.s1 + self.s2)
                painter.drawLine(QPointF(*c), QPointF(*self.s3))
                painter.setPen(pen(STROKES[2], 2.0))
                outline = (
                    ellipse_outline(self.s1, self.s2, self.s3) if kind == "circle"
                    else placed_outline(self.s1, self.s2, self.s3, self.win.section)
                )
                painter.drawPolyline(polygon(outline))
            else:
                painter.drawLine(QPointF(*self.s2), QPointF(*self.s3))
                s4 = self.s1 + (self.s3 - self.s2)
                painter.setPen(pen(STROKES[2], 1.5, Qt.PenStyle.DashLine))
                painter.drawPolyline(polygon([self.s3, s4, self.s1]))
        if self.state == SWEEP and len(self.axis) > 1:
            painter.setPen(pen(STROKES[2], 3.0))
            painter.drawPolyline(polygon([self.axis[0], self.axis[-1]] if self.win.part_options()["straight_axis"] else self.axis))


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
        apply_theme(QApplication.instance())
        self.setWindowTitle("3-Sweep")
        self.model = Model()
        self.history = History(self.model, self.history_restored)  # from now on it answers model.undo()
        self.project_path = None  # file that Save writes to
        self.selected = None  # index of the part that the options belong to
        self.next_options = None  # the options for new parts, while a part is chosen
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
        self.guide = PartGuide(self)
        self.keys = Keys(self)
        self.strip = StepStrip()
        self.hint_label = self.strip.text
        self.key_hints = QLabel()
        self.canvas = Canvas(self)
        self.history.drawing = lambda: self.page().drawing() and self.page().cancel()
        self._build_menus()
        self._build_toolbar()
        self.resize(1300, 860)
        self.fill_screen()
        self.viewer_procs = []
        self.view3d = None
        self.multiview_window = None
        self.select_part(None)
        self.show_state()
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
        self.open_act = self._action(file_menu, "Open photo...", self.open_image, "Ctrl+O")
        self.open_project_act = self._action(file_menu, "Open project...", self.open_project, "Ctrl+Shift+O")
        self.recent_menu = file_menu.addMenu("Open recent")
        self.recent_menu.aboutToShow.connect(self.fill_recent_menu)
        file_menu.addSeparator()
        self.save_act = self._action(file_menu, "Save project", self.save_project, "Ctrl+S")
        self._action(file_menu, "Save project as...", self.save_project_as, "Ctrl+Shift+S")
        self._action(file_menu, "Export model (.glb / .obj)...", self.export_model, "Ctrl+E")
        edit_menu = self.menuBar().addMenu("&Edit")
        self._action(edit_menu, "Undo", self.undo_part, "Ctrl+Z")
        self._action(edit_menu, "Delete all parts", self.clear_parts)
        self.redo_act = self._action(edit_menu, "Redo", self.redo, "Ctrl+Shift+Z")
        chosen = self._action(edit_menu, "Delete chosen part", self.delete_selected)
        edit_menu.insertActions(edit_menu.actions()[1], [self.redo_act, chosen])  # right after Undo
        view_menu = self.menuBar().addMenu("&View")
        self._action(view_menu, "One photo", self.show_one_photo, "Ctrl+1")
        self._action(view_menu, "Several photos (front, sides, back)", self.show_multiview, "Ctrl+2")
        self._action(view_menu, "Show or hide 3D next to the photo", self.toggle_3d, "Ctrl+3")
        self._action(view_menu, "3D in the full width", self.toggle_full_3d, "Ctrl+4")
        self._action(view_menu, "Show 3D in Polyscope", self.show_3d_polyscope)
        view_menu.addSeparator()
        self._action(view_menu, "Fit photo to window", self.fit_photo, "F")
        self._action(self.menuBar().addMenu("&Help"), "Keyboard shortcuts", self.show_shortcuts, "F1")
        self.fill_act = QAction("Fill background in texture", self)
        self.fill_act.setCheckable(True)
        self.fill_act.setChecked(True)
        self.fill_act.setToolTip(
            "Repaints the background around the parts with the object's own colors\n"
            "before it is used as texture. Turn off to keep the original photo."
        )
        self.fill_act.toggled.connect(self.toggle_fill)
        self.mirror_act = QAction("Mirror texture on the back", self)
        self.mirror_act.setCheckable(True)
        self.mirror_act.setToolTip(
            "The back of a part is not in the photo, so it copies the front.\n"
            "Off: the front is repeated, so text reads the right way round.\n"
            "On: the front is mirrored, which hides the seam at the sides."
        )
        self.mirror_act.toggled.connect(self.toggle_mirror)

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("topbar")
        tb.setMovable(False)
        tb.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        for act, text, name in (
            (self.open_act, "Photo", "photo"), (self.open_project_act, "Project", "folder"), (self.save_act, "Save", "save"),
        ):
            act.setIconText(text)
            act.setIcon(icon(name))
            tb.addAction(act)
        tb.addSeparator()
        self.view_box = segments(("One photo", "Several photos"), (
            "Draw the parts on the photo.",
            "Add photos from the sides and the back: depth is measured instead of guessed,\nand every side gets its own texture.",
        ))
        self.view_box.setFixedWidth(250)
        self.view_box.currentIndexChanged.connect(lambda i: (self.show_one_photo, self.show_multiview)[i]())
        tb.addWidget(self.view_box)
        space = QWidget()
        space.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.edges_section = Section("Edges in the photo", folded=False)  # goes to the left side
        self.edges_box = Check("Show edges", "E", "The edges that the parts snap to.")
        self.edges_box.toggled.connect(self.toggle_edges)
        self.edges_section.addWidget(self.edges_box)
        self.guide_box = Check("Find the part's outline", tip="While you drag the axis, the part is looked for in the photo, and its sides follow\n"
                               "its outline instead of a pattern on it or things behind it.\n"
                               "Turn off if a part follows the wrong outline, and draw it again.")
        self.guide_box.setChecked(True)
        self.guide_box.toggled.connect(lambda on: setattr(self.guide, "on", on))
        self.edges_section.addWidget(self.guide_box)
        self.edges_section.addWidget(note("Sensitivity"))
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(3, 30)
        self.sens_slider.setValue(10)
        self.sens_slider.setToolTip("To the right, weaker edges count too.")
        self.sens_slider.sliderReleased.connect(self.sensitivity_changed)
        self.edges_section.addWidget(self.sens_slider)
        tb.addWidget(space)

        for text, slot in (("Undo", self.undo_part), ("Show 3D", self.show_3d), ("Export", self.export_model)):
            act = QAction(text, self)
            act.triggered.connect(slot)
            tb.addAction(act)

        self.undo_act, self.show3d_act, self.export_act = tb.actions()[-3:]
        self.redo_act.setIconText("Redo")
        tb.insertAction(self.show3d_act, self.redo_act)
        for act, name, key in ((self.undo_act, "undo", "Ctrl+Z"), (self.redo_act, "redo", "Ctrl+Shift+Z"),
                               (self.show3d_act, "cube", "Ctrl+3"), (self.export_act, "export", "Ctrl+E"),
                               (self.open_act, "photo", "Ctrl+O"), (self.save_act, "save", "Ctrl+S")):
            act.setIcon(icon(name, "#ffffff" if act is self.export_act else TEXT))
            act.setToolTip(f"{act.text().rstrip('.')} ({key_name(key)})")
        self.show3d_act.setCheckable(True)
        self.show3d_act.triggered.disconnect()
        self.show3d_act.triggered.connect(self.toggle_3d)
        tb.widgetForAction(self.export_act).setObjectName("primary")
        self._build_shapes()

        tb = self.ai_section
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
        hide_while_empty(self.select_status)
        self._build_workspace()
        self.update_selection_actions()

    def _build_shapes(self):
        """The left side: what is drawn next, and how."""
        shapes = Section("Shape")
        self.kind_box = tool_list([(kind, name, str(i + 1), tip) for i, (kind, name, tip) in enumerate(SHAPES)])
        self.kind_box.currentIndexChanged.connect(self.kind_changed)
        shapes.addWidget(self.kind_box)
        self.section_act = QAction("Edit cross-section...", self)
        self.section_act.setToolTip("Draws the closed curve that new free-form parts use as their cross-section.")
        self.section_act.triggered.connect(self.edit_section)
        self.section_act.setVisible(False)
        shapes.addAction(self.section_act, "curve")

        self.options = Section("Options")
        self.straight_box = Check("Straight axis", "Shift", "The axis is a straight line from where the drag begins to where it\n"
                                  "ends. Hold Shift while dragging to switch it on for one part.")
        self.options.addWidget(self.straight_box)
        self.options.addWidget(Caption("Size along the axis", "S"))
        self.radius_box = segments(("Free", "Constant", "Linear"), (
            "The size follows the edges in the photo.",
            "The same size from one end to the other. Helps where the edges are weak.",
            "Grows or shrinks evenly from one end to the other.",
        ))
        self.options.addWidget(self.radius_box)
        self.flat_box = Check(
            "Flat curves", "C", "Curved cylinders (e.g. a mug handle) lie parallel to the photo.\n"
            "Turn off when a curved part really bends toward or away from the camera.")
        self.flat_box.setChecked(True)
        self.options.addWidget(self.flat_box)
        self.flip_box = Check(
            "Flip depth", "X", "Use when the part comes out tilted the wrong way (toward the camera instead of away).")
        self.options.addWidget(self.flip_box)
        for box in (self.straight_box, self.flat_box, self.flip_box):
            box.toggled.connect(self.options_changed)
        self.radius_box.currentIndexChanged.connect(self.options_changed)

        self.ai_section = Section("Helpers", folded=False)
        self.tools = Column([shapes, self.options, self.ai_section, self.edges_section], 250, "left")
        self.tools.box.addStretch(1)

    def _build_workspace(self):
        """Puts the photo, the panels and the line of hints together."""
        self.strip.add_action(self.accept_act, "check")
        self.strip.add_action(self.reject_act, "close")
        self.parts_panel = PartsList()
        self.parts_panel.chosen.connect(self.select_part)
        self.parts_panel.delete.connect(self.delete_selected)
        self.ask_3d = Section("Edit in 3D")
        self.ask_3d.addWidget(note("Move, resize or hollow the parts, and see the collision shapes."))
        show = QPushButton(icon("cube"), " Show 3D")
        show.clicked.connect(self.show_3d)
        self.ask_3d.addWidget(show)
        texture = Section("Texture", folded=True)
        for act in (self.fill_act, self.mirror_act):
            box = Check(act.text(), tip=act.toolTip())
            box.setChecked(act.isChecked())
            box.toggled.connect(act.setChecked)
            act.toggled.connect(box.setChecked)
            texture.addWidget(box)
        self.right = Column([self.parts_panel, self.ask_3d, texture], 250, "right")
        self.right.box.addStretch(1)
        self.start = StartPage(self.open_image, self.open_project, self.open_path, recent_files)
        self.workspace = Workspace(self.strip, self.start, self.canvas, self.tools, self.right)
        self.setCentralWidget(self.workspace)
        for panel in (self.tools, self.right, self.view_box, self.strip):
            leave_keys_to_the_photo(panel)
        shortcuts = QPushButton(icon("keyboard", FAINT), " Shortcuts")
        shortcuts.setObjectName("link")
        shortcuts.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        shortcuts.clicked.connect(self.show_shortcuts)
        self.key_hints.setObjectName("note")
        self.statusBar().addPermanentWidget(self.key_hints)
        self.statusBar().addPermanentWidget(shortcuts)
        self.setAcceptDrops(True)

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
        if not self.canvas.clicks:
            self.select_act.setChecked(False)
        self.drop_suggestion()

    def remove_click(self):
        """Take back the last click, and look for the outline again without it."""
        clicks = self.canvas.clicks[:-1]
        self.drop_suggestion()
        if clicks:
            self.canvas.clicks = clicks[:-1]
            self.add_click(clicks[-1][:2], bool(clicks[-1][2]))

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
        self.select_part(None)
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

    def shown_options(self):
        return {
            "straight_axis": self.straight_box.isChecked(),
            "radius_mode": ("free", "constant", "linear")[self.radius_box.currentIndex()],
            "flip_depth": self.flip_box.isChecked(),
            "flat_curves": self.flat_box.isChecked(),
        }

    def part_options(self):
        """Options of the part that is being drawn."""
        return {
            **self.shown_options(),
            "straight_axis": self.straight_box.isChecked() or self.keys.shift,
            "section": [list(p) for p in self.section] if self.kind() == "free" else [],
            "region": self.guide.region,
        }

    def show_hint(self, hint):
        """hint: a step of the chosen shape, or a text."""
        if isinstance(hint, str):
            self.strip.show_text(hint)
            keys = (("Enter", "accept"), ("Esc", "reject"), ("Backspace", "take back the last click"))
        else:
            kind = self.kind() if hasattr(self, "kind_box") else "circle"
            steps = STEPS[kind]
            self.strip.show_steps([(f"{kind}{i + 1}", name) for i, (name, _) in enumerate(steps)], hint, steps[hint][1])
            if hasattr(self, "canvas") and self.canvas.drawing():
                keys = (("Backspace", "one step back"), ("Esc", "cancel"), ("Shift", "straight"))
                keys += (("Enter", "close it"),) if kind in OUTLINE_KINDS else (("S", "size along the axis"),)
            else:  # clicks on the photo are corners for the outlines
                keys = () if kind in OUTLINE_KINDS else (("Click", "choose a part"),)
                keys += (("Space + drag", "move the photo"), ("Backspace", "remove the last part (hold: all parts)"))
        self.key_hints.setText(key_line(*keys))

    def parts_changed(self):
        if self.depth_suggestion:
            self.drop_depth_suggestion()
        self.history.note()
        self.show_state()
        self.canvas.update()
        if self.view3d is not None and self.view3d.isVisible():
            self.view3d.refresh()
        if self.multiview_window is not None and self.multiview_window.isVisible():
            self.multiview_window.refresh()

    def show_state(self):
        """Window title, list of parts and buttons, as the model is now."""
        n = len(self.model.results)
        self.undo_act.setEnabled(self.history.can_undo())
        self.redo_act.setEnabled(self.history.can_redo())
        self.save_act.setEnabled(self.model.image is not None)
        self.export_act.setEnabled(n > 0)
        self.show3d_act.setEnabled(n > 0)
        self.view_box.setEnabled(self.model.image is not None)
        self.key_hints.setVisible(self.model.image is not None)
        if self.model.image is None:
            return
        if self.selected is not None and self.selected >= n:
            self.select_part(None)
        name = Path(self.project_path or self.model.image_path).name
        self.setWindowTitle(f"3-Sweep - {name}[*] - {n} part{'s' if n != 1 else ''}")
        self.setWindowModified(self.has_unsaved_parts())
        self.parts_panel.show_parts(self.part_titles(), [PART_COLORS[i % len(PART_COLORS)] for i in range(n)], self.selected)
        self.ask_3d.setVisible(n > 0 and self.workspace.solid_mode == HIDDEN)

    def part_titles(self):
        return [self.model.part_title(i) for i in range(len(self.model.results))]

    def history_restored(self):
        """After undo or redo: show what the model holds again."""
        self.statusBar().clearMessage()  # e.g. "Deleted ..."
        self.drop_suggestion()
        self.sens_slider.setValue(round(self.model.sensitivity * 10))
        self.fill_act.setChecked(self.model.fill_texture)
        self.mirror_act.setChecked(self.model.back_texture == "mirror")
        if self.selected is not None and self.selected >= len(self.model.specs):
            self.selected = None
        self.load_options()
        self.canvas.refresh_edges()

    # --- the chosen part --------------------------------------------------

    def select_part(self, i):
        """The options, the Delete key and the 3D editor work on this part; None: on new parts."""
        if i is not None and not 0 <= i < len(self.model.specs):
            i = None
        if i is not None and self.selected is None:
            self.next_options = self.shown_options()
        self.selected = i
        self.load_options()
        self.parts_panel.show_parts(
            self.part_titles(), [PART_COLORS[k % len(PART_COLORS)] for k in range(len(self.model.results))], i)
        if self.view3d is not None:
            self.view3d.select_part(i)
        if self.multiview_window is not None:
            self.multiview_window.part_selected()
        self.canvas.update()

    def select_next(self, step):
        n = len(self.model.specs)
        if n:
            self.select_part((n - 1 if step < 0 else 0) if self.selected is None else (self.selected + step) % n)

    def load_options(self):
        """Show the options of the chosen part, or those for new parts. Only parts made with three strokes have any."""
        spec = None if self.selected is None else self.model.specs[self.selected]
        self.options.setVisible((self.kind() if spec is None else spec.kind) in ("circle", "rect", "free"))
        if spec is None and self.next_options is None:
            self.options.set_title("Options for the next part")
            return
        values = self.next_options if spec is None else vars(spec)
        boxes = ((self.straight_box, "straight_axis"), (self.flat_box, "flat_curves"), (self.flip_box, "flip_depth"))
        for box, name in boxes:
            box.blockSignals(True)
            box.setChecked(values[name])
            box.blockSignals(False)
        self.radius_box.blockSignals(True)
        self.radius_box.setCurrentIndex(("free", "constant", "linear").index(values["radius_mode"]))
        self.radius_box.blockSignals(False)
        if spec is None:
            self.next_options = None
            self.options.set_title("Options for the next part")
        else:
            self.options.set_title(f"Options of {self.model.part_title(self.selected)}", target=True)

    def options_changed(self, *_):
        """An option was clicked: it changes the chosen part, if there is one."""
        if self.selected is None:
            if self.canvas.state == SWEEP:
                self.canvas.update_preview()
            self.canvas.update()
            return
        spec = replace(self.model.specs[self.selected], **self.shown_options())
        try:
            self.model.build(spec)
        except ValueError as err:
            self.statusBar().showMessage(f"Not changed: {err}", 6000)
            self.load_options()
            return
        self.model.specs = [spec if i == self.selected else s for i, s in enumerate(self.model.specs)]
        self.model.rebuild()
        self.parts_changed()

    def option_key(self, letter):
        """Letters that work like a click on an option."""
        if self.page() is not self.canvas:
            return False
        if letter == "E":
            self.edges_box.click()
        elif self.options.isHidden():
            return False
        elif letter == "S":
            self.radius_box.setCurrentIndex((self.radius_box.currentIndex() + 1) % self.radius_box.count())
        elif letter in ("X", "C"):
            (self.flip_box if letter == "X" else self.flat_box).click()
        return letter in ("S", "X", "C", "E")

    def shift_changed(self, on):
        self.straight_box.set_held(on and self.selected is None)
        if self.canvas.state == SWEEP:
            self.canvas.update_preview()
        self.canvas.update()

    def part_edited(self, what):
        """A number or a slider of the 3D editor changed the chosen part."""
        self.history.note((self.selected, what))
        self.show_state()

    def delete_selected(self):
        if self.selected is None:
            self.statusBar().showMessage("Choose a part first: click it in the photo or in the list.", 4000)
            return 0
        return self.delete_part(self.selected)

    def delete_last(self):
        """The chosen part, or the one drawn last. Returns how many were deleted."""
        if not self.model.specs:
            return 0
        return self.delete_part(len(self.model.specs) - 1 if self.selected is None else self.selected)

    def delete_part(self, i):
        title = self.model.part_title(i)
        self.select_part(None)
        self.model.specs = self.model.specs[:i] + self.model.specs[i + 1:]
        self.model.results = self.model.results[:i] + self.model.results[i + 1:]
        self.model.rebuild()
        self.parts_changed()
        self.statusBar().showMessage(f"Deleted {title}. {key_name('Ctrl+Z')} brings it back.", 6000)
        return 1

    def delete_all(self, removed=0):
        """removed: parts that the same key press has already deleted."""
        n = len(self.model.specs) + removed
        self.clear_parts()
        self.history.join(removed)
        self.statusBar().showMessage(f"Deleted {n} part{'s' if n != 1 else ''}. {key_name('Ctrl+Z')} brings "
                                     f"{'them' if n != 1 else 'it'} back.", 8000)

    # --- what is shown ----------------------------------------------------

    def page(self):
        """The widget with the photo or photos; it takes the keys, see Keys."""
        several = hasattr(self, "workspace") and self.workspace.page() == SEVERAL
        return self.multiview_window if several else self.canvas

    def focus_page(self):
        """Send the keys to the photo again."""
        if self.page().isVisible():
            self.page().setFocus()
        elif QApplication.focusWidget() is not None:
            QApplication.focusWidget().clearFocus()  # then they go to this window

    def show_one_photo(self):
        self.workspace.show_page(ONE)
        self.view_box.setCurrentIndex(0)
        self.canvas.reset_stroke()
        self.focus_page()

    def fit_photo(self):
        if self.page() is self.canvas:
            self.canvas.fit_view()
        else:
            self.multiview_window.fit()

    def toggle_3d(self):
        if self.workspace.solid_mode == HIDDEN:
            self.show_3d()
        else:
            self.show_solid(HIDDEN)
        self.show3d_act.setChecked(self.workspace.solid_mode != HIDDEN)

    def toggle_full_3d(self):
        full = self.workspace.solid_mode == FULL
        if not full:
            self.show_3d()
        if self.view3d is not None and self.workspace.solid_mode != HIDDEN:
            self.show_solid(BESIDE if full else FULL)

    def show_solid(self, mode):
        self.workspace.show_solid(mode)
        self.show3d_act.setChecked(mode != HIDDEN)
        self.view3d.panel.setVisible(mode != HIDDEN)
        self.view3d.show_mode(mode)
        self.show_state()
        self.focus_page()

    def show_move_cursor(self, on):
        for widget in (self.canvas, *(self.multiview_window.panes.values() if self.multiview_window else ())):
            widget.setCursor(Qt.CursorShape.OpenHandCursor) if on else widget.unsetCursor()

    def show_shortcuts(self):
        ShortcutsDialog(self).exec()

    def fill_screen(self):
        """As large as the screen allows, up to a size that is still comfortable."""
        area = self.screen().availableGeometry()
        self.resize(min(round(0.94 * area.width()), 1680), min(round(0.92 * area.height()), 1050))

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

    def open_path(self, path):
        """A recent file, or one dropped on the window."""
        project = Path(path).suffix.lower() == ".json"
        if self.may_discard_parts(f"Save them before opening another {'project' if project else 'photo'}?"):
            (self.load_project if project else self.load_image)(str(path))

    def fill_recent_menu(self):
        self.recent_menu.clear()
        for path in recent_files():
            self.recent_menu.addAction(Path(path).name, lambda p=path: self.open_path(p))
        if self.recent_menu.isEmpty():
            self.recent_menu.addAction("Nothing yet").setEnabled(False)

    def dragEnterEvent(self, event):
        if any(Path(u.toLocalFile()).suffix.lower() in DROPPED for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = next(u.toLocalFile() for u in event.mimeData().urls() if Path(u.toLocalFile()).suffix.lower() in DROPPED)
        event.acceptProposedAction()
        self.open_path(path)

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
        self.project_path = None
        remember_file(path)
        self.photo_opened()

    def photo_opened(self):
        """Another photo or project is in the model."""
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.select_part(None)
        self.history.reset()
        self.workspace.photo_opened(True)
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
        self.project_path = None if lost > 0 else str(path)
        remember_file(path)
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.sens_slider.setValue(round(self.model.sensitivity * 10))
        self.fill_act.setChecked(self.model.fill_texture)
        self.mirror_act.setChecked(self.model.back_texture == "mirror")
        self.photo_opened()

    def save_project_as(self):
        return self.save_project(ask=True)

    def save_project(self, _checked=False, ask=False):
        """Returns True if the project is now on the disk. Asks for a name the first time only."""
        if not self.require_image():
            return False
        path = self.project_path
        if ask or not path:
            default = path or str(Path(self.model.image_path).with_suffix(".json"))
            path, _ = QFileDialog.getSaveFileName(self, "Save project", default, "3-Sweep project (*.json)")
        if not path:
            return False
        try:
            self.model.save(path)
        except OSError as err:
            QMessageBox.warning(self, "3-Sweep", f"Could not save the project: {err}\n\nYour parts are still open.")
            return False
        self.saved_state = work_state(self.model)
        self.project_path = str(path)
        remember_file(path)
        self.show_state()
        self.statusBar().showMessage(f"Saved {Path(path).name}", 4000)
        return True

    def undo_part(self):
        if not self.model.undo():
            self.statusBar().showMessage("Nothing to undo.", 3000)
        self.canvas.reset_stroke()
        if self.model.image is not None:
            self.parts_changed()

    def redo(self):
        if not self.history.redo():
            self.statusBar().showMessage("Nothing to redo.", 3000)
        elif self.model.image is not None:
            self.parts_changed()

    def clear_parts(self):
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

                self.view3d = View3D(self.model, self)
                self.right.add(self.view3d.panel, at=2)
                self.workspace.set_solid(self.view3d)
            hidden = self.workspace.solid_mode == HIDDEN
            self.view3d.refresh()
            self.show_solid(BESIDE if hidden else self.workspace.solid_mode)
            if hidden:
                self.view3d.reset_camera_soon()
        except Exception as err:  # e.g. no OpenGL: fall back to the Polyscope window
            if self.view3d is not None:
                self.view3d.panel.deleteLater()
            self.view3d = None
            self.workspace.set_solid(None)
            self.show_state()
            self.statusBar().showMessage(f"Built-in 3D view failed ({err}); trying Polyscope.", 6000)
            self.show_3d_polyscope()

    def show_multiview(self):
        """Model from up to four photos; the open photo is the front."""
        if not self.require_image():
            return
        if self.multiview_window is None:
            from .multiview_window import MultiViewWindow

            self.multiview_window = MultiViewWindow(self)
            self.workspace.add_several(self.multiview_window, self.multiview_window.panel)
        self.canvas.cancel()
        self.workspace.show_page(SEVERAL)
        self.view_box.setCurrentIndex(1)
        self.multiview_window.refresh()
        self.multiview_window.show_hint()
        self.focus_page()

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
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if not self.keys.press(event):
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if not self.keys.release(event):
            super().keyReleaseEvent(event)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    app = QApplication(sys.argv[:1])
    window = MainWindow(argv[0] if argv else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
