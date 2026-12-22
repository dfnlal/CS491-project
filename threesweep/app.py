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
from PyQt6.QtGui import QAction, QBrush, QColor, QImage, QKeySequence, QPainter, QPen, QPolygonF, QTransform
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
from .export import export_frame, export_model, lod_group_parts, save_scene
from .attachments import occluded_samples, remember_surface
from .draft import (
    Draft, ProposedPart, axis_handles, end_is_join, label_point, paint_mask,
    refresh_contacts, reshape_axis, split_mask,
)
from .draft_panel import DraftPanel
from .draftview import DraftView
from .edges import EdgeMap
from .fitting import fit_part
from .foreground import resolve_foreground
from .gameready import LOD_LEVELS
from .geometry import project
from .model import Model, PartSpec, mask_to_text, new_part_id, ring_outline_points
from .proposals import propose_parts
from .segmentation import MobileSam, SegmenterUnavailable
from .primitives import ellipse_outline
from .depth import DepthAnything

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DROPPED = (".json", ".png", ".jpg", ".jpeg", ".bmp", ".webp")  # files that can be dropped on the window
PART_COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#4db6ac", "#f06292"]


def part_color(index):
    return PART_COLORS[max(index, 0) % len(PART_COLORS)]


def _hex_rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# What Enter and Esc apply to. none: drawing. The others are suggestions.
MODE_NONE, MODE_SELECT, MODE_DEPTH, MODE_DRAFT = range(4)
DRAFT_HINT = "Draft - select a part in the list, then edit that part. Enter accepts all, Esc discards."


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
        self.draft_overlay = None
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
        if self.win.mode == MODE_DRAFT:
            self.win.show_hint(DRAFT_HINT)
        else:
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
        if self.win.mode == MODE_DRAFT and self.state == IDLE:
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if self.win.draft_press(p, shift=shift):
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
        elif self.win.mode == MODE_DRAFT and self.state == IDLE:
            self.win.draft_move(p)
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
        elif self.win.mode == MODE_DRAFT:
            self.win.draft_release()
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
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.win.mode != MODE_NONE:
            self.win.accept_suggestion()
        elif event.key() == Qt.Key.Key_Escape and self.win.mode != MODE_NONE:
            self.win.reject_suggestion()
        elif event.key() == Qt.Key.Key_Escape:
            if not self.cancel():
                self.win.select_part(None)
        elif self.outline and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_outline()
        elif not self.win.keys.press(event):
            super().keyPressEvent(event)

    def _draft_at(self, p):
        draft = self.win.draft
        if draft is None or self.photo is None:
            return None
        x, y = int(round(p[0])), int(round(p[1]))
        h, w = self.photo.height(), self.photo.width()
        if not (0 <= x < w and 0 <= y < h):
            return None
        for i, part in reversed(list(enumerate(draft.parts))):
            if part.mask[y, x]:
                return i
        return None

    def update_preview(self):
        try:
            self.preview = self.model.build(self.current_spec())
        except ValueError:
            self.preview = None

    def finish_part(self):
        if self.win.mode == MODE_DRAFT and self.win.finish_draft_strokes(self.current_spec()):
            self.reset_stroke()
            return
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
        if self.draft_overlay is not None:
            painter.drawImage(0, 0, self.draft_overlay)
        self._draw_draft(painter)
        for x, y, label in self.clicks:
            painter.setPen(pen("#69f0ae" if label else "#ff5252", 9.0))
            painter.drawPoint(QPointF(x, y))
        painter.setOpacity(1.0 if self.win.selected is None else 0.45)

        for i, (spec, result) in enumerate(zip(self.model.specs, self.model.results)):
            color = "#ffca28" if i in self.highlight else part_color(spec.color)
            self.draw_result(painter, result, color)
        painter.setOpacity(1.0)
        if self.preview is not None:
            self.draw_result(painter, self.preview, "#ffffff", show_hits=True)
        if self.win.selected is not None:
            self.draw_result(painter, self.model.results[self.win.selected], SELECTED)
        self.draw_strokes(painter)

    def draw_result(self, painter, result, color, show_hits=False, occluders=None):
        rings = project(result.rings())
        idx = ring_outline_points(result)
        painter.setPen(pen(color, 1.0))
        for i in idx[1:-1]:
            painter.drawPolygon(polygon(rings[i]))
        painter.setPen(pen(color, 2.0))
        solid = result.rings()
        if occluders:
            for ring3, ring2 in ((solid[0], rings[0]), (solid[-1], rings[-1])):
                self._draw_contact_ring(painter, ring2, occluded_samples(ring3, occluders), color)
        else:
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

    def _draw_contact_ring(self, painter, ring, hidden, color):
        """Solid where the end is in front of its target. Hidden sections stay as a thin guide."""
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            if hidden[i] and hidden[j]:
                painter.setPen(pen("#90a4ae", 1.0, Qt.PenStyle.DotLine))
            else:
                painter.setPen(pen(color, 2.0))
            painter.drawLine(QPointF(*ring[i]), QPointF(*ring[j]))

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

    def rebuild_draft_overlay(self):
        """Tinted regions for the current draft. Numbers and sweeps are drawn on top."""
        draft = self.win.draft
        if draft is None or self.photo is None:
            self.draft_overlay = None
            self.update()
            return
        h, w = self.photo.height(), self.photo.width()
        rgba = np.zeros((h, w, 4), np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        for part in draft.parts:
            color = (158, 158, 158) if part.status == "excluded" else _hex_rgb(part_color(part.color))
            rgba[part.mask] = (*color, 50 if part.status == "excluded" else 80)
            edge = (cv2.dilate(part.mask.astype(np.uint8), kernel) > 0) & ~part.mask
            rgba[edge] = (*color, 230)
        self.draft_overlay = to_qimage(rgba)
        self.update()

    def _draw_draft(self, painter):
        draft = self.win.draft
        if draft is None:
            return
        hi = self.win.draft_highlight
        for i, part in enumerate(draft.parts):
            result = draft.shown.get(part.id)
            if result is not None:
                color = "#9e9e9e" if part.status == "excluded" else part_color(part.color)
                occluders = []
                for name in ("attach_start", "attach_end"):
                    att = getattr(part, name) or {}
                    other = draft.shown.get(att.get("target", ""))
                    if other is not None and att.get("state") in ("attached", "proposed", "review"):
                        occluders.append(other)
                self.draw_result(painter, result, "#ffffff" if i == hi else color, occluders=occluders)
            alt = draft.alternative(part)
            if alt is not None and alt.result is not None:
                self.draw_result(painter, alt.result, "#b0bec5")
        self._draw_handles(painter, draft, hi)
        painter.save()
        painter.resetTransform()
        for i, part in enumerate(draft.parts):
            x, y = part.anchor
            pos = QPointF(x * self.zoom + self.pan.x(), y * self.zoom + self.pan.y())
            painter.setPen(QColor("#111111"))
            painter.drawText(pos + QPointF(1, 1), str(i + 1))
            painter.setPen(QColor("#ffffff"))
            painter.drawText(pos, str(i + 1))
        painter.restore()

    def _draw_handles(self, painter, draft, index):
        if index is None or not (0 <= index < len(draft.parts)):
            return
        part = draft.parts[index]
        cand = part.chosen_candidate
        if cand is None:
            return
        painter.setPen(pen("#ffffff", 2.0))
        painter.setBrush(QBrush(QColor("#ffffff")))
        radius = 5.0 / max(self.zoom, 0.2)
        for name, point in (("s1", cand.s1), ("s2", cand.s2), ("s3", cand.s3)):
            painter.drawEllipse(QPointF(*point), radius, radius)
        handles = list(axis_handles(cand))
        for i, point in enumerate(handles):
            pinned = (i == 0 and part.pin_start) or (i == len(handles) - 1 and part.pin_end)
            color = "#26c6da" if pinned else "#ffca28"
            painter.setPen(pen(color, 2.5 if pinned else 2.0))
            painter.setBrush(QBrush(QColor(color)))
            size = radius * (1.6 if pinned else 1.0)
            painter.drawEllipse(QPointF(*point), size, size)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        stroke = self.win._split_stroke
        if len(stroke) >= 2:
            painter.setPen(pen("#ff5252", 2.0))
            painter.drawPolyline(QPolygonF([QPointF(float(x), float(y)) for x, y in stroke]))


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
        self.detail.addItem("All levels in one file (Unity LOD Group)")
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
            "Unity does too, with the import script in the unity/Editor folder.\n"
            "The collider shapes are also saved to *_colliders.json."
        )
        note.setStyleSheet("color: #888;")
        layout.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def values(self):
        """(levels, with_colliders, one_file): the detail levels to write, and
        whether they all go into one file as a LOD group."""
        i = self.detail.currentIndex()
        levels = list(range(len(LOD_LEVELS))) if i >= len(LOD_LEVELS) else [i]
        return levels, self.colliders.isChecked(), i == len(LOD_LEVELS) + 1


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
        self.mode = MODE_NONE
        self.draft = None
        self.draft_highlight = None
        self.draft_tool = "select"
        self._drag_handle = None
        self._press_at = None
        self._drag_moved = False
        self._press_shift = False
        self._split_stroke = []
        self._brush_points = []
        self._part_edges = {}
        self._saved_edge_map = None
        self._fitting_id = None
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
        self.draft_panel = DraftPanel(self)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.draft_panel)
        self.draft_panel.hide()
        try:
            self.draft_view = DraftView(self)
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.draft_view)
            self.draft_view.hide()
        except Exception:
            self.draft_view = None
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
        self.suggest_act = QAction("Suggest parts (AI)", self)
        self.suggest_act.setToolTip(
            "Finds the parts of the object and shows each as a 3D sweep.\n"
            "Enter accepts them all, Esc discards the draft. Nothing is kept until you accept."
        )
        self.suggest_act.triggered.connect(self.suggest_parts)
        self.fit_act = QAction("Fit part to selection (AI)", self)
        self.fit_act.setToolTip(
            "Adds a part that matches the accepted selection, without drawing strokes.\n"
            "For a single straight object, round (a can, a bottle) or box-shaped (a crate)."
        )
        self.fit_act.triggered.connect(self.fit_selection)
        tb.addActions([
            self.select_act, self.suggest_act, self.fit_act, self.depth_act,
            self.accept_act, self.reject_act, self.clear_mask_act,
        ])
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
        drafting = self.mode == MODE_DRAFT
        self.accept_act.setEnabled(self.suggestion is not None or bool(self.depth_suggestion) or (drafting and self.draft is not None))
        self.reject_act.setEnabled(bool(self.canvas.clicks) or bool(self.depth_suggestion) or drafting)
        self.clear_mask_act.setEnabled(self.model.mask is not None)
        self.fit_act.setEnabled(self.model.mask is not None and not drafting)

    def toggle_selecting(self, on):
        if on and not (self.require_image() and self.load_segmenter()):
            self.select_act.setChecked(False)
            return
        if on:
            self.discard_draft()
            self.mode = MODE_SELECT
        elif self.mode == MODE_SELECT:
            self.mode = MODE_NONE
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
        if self.mode == MODE_DRAFT:
            self.accept_draft()
        elif self.depth_suggestion:
            self.accept_depth()
        else:
            self.accept_selection()

    def reject_suggestion(self):
        if self.mode == MODE_DRAFT:
            self.discard_draft()
        elif self.depth_suggestion:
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
        self.discard_draft()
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
        self.mode = MODE_DEPTH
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
        if self.mode == MODE_DEPTH:
            self.mode = MODE_NONE
        self.canvas.highlight = set()
        self.select_status.setText("")
        self.update_selection_actions()
        self.canvas.update()

    # --- draft (Suggest parts) ------------------------------------------

    def suggest_parts(self):
        """Propose parts, show them at once, then fit a sweep to each in turn."""
        if not self.require_image():
            return
        foreground = resolve_foreground(self.model.image, self.model.mask, self.model.alpha)
        if foreground is None:
            QMessageBox.information(
                self, "Suggest parts",
                "The background is not one plain color, so the object is unclear.\n\n"
                "Use Select object (AI), click the object, accept the outline, then Suggest parts again.",
            )
            return
        segmenter = self.segmenter
        if segmenter is None:
            try:
                segmenter = self.segmenter = MobileSam()
            except SegmenterUnavailable as err:
                self.statusBar().showMessage(str(err).replace("\n", " "), 8000)
            except Exception as err:
                self.statusBar().showMessage(f"Could not load the model: {err}", 8000)
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.discard_draft()
        self.mode = MODE_DRAFT
        self.job_id += 1
        self.canvas.reset_stroke()
        job = BackgroundJob(
            self.job_id, propose_parts, self.model.image, foreground.mask, segmenter, self.model.edge_map,
        )
        job.signals.done.connect(self.proposals_ready)
        job.signals.failed.connect(self.proposals_failed)
        self.jobs[self.job_id] = job.signals
        self.select_status.setText(" Finding parts...")
        self.update_selection_actions()
        self.pool.start(job)

    def proposals_ready(self, job_id, proposals):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id or self.mode != MODE_DRAFT:
            return
        self.draft = Draft.from_proposals(proposals, self.model)
        if self.draft.message:
            self.statusBar().showMessage(self.draft.message, 8000)
        self.draft_panel.show()
        if self.draft_view is not None:
            self.draft_view.show()
        self._draft_changed()
        self._fit_next(job_id)

    def proposals_failed(self, job_id, message):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id:
            return
        self.discard_draft()
        self.select_status.setText(f" No parts: {message}")

    def _fit_next(self, job_id):
        if job_id != self.job_id or self.draft is None:
            return
        part = next((p for p in self.draft.parts if not p.fitted), None)
        if part is None:
            self.draft.preview_results()
            self._draft_changed()
            n = len(self.draft.parts)
            self.select_status.setText(f" Draft: {n} part(s). Enter accepts, Esc discards.")
            return
        self._fitting_id = part.id
        done = sum(p.fitted for p in self.draft.parts) + 1
        self.select_status.setText(f" Fitting part {done} of {len(self.draft.parts)}...")
        others = [p.mask for p in self.draft.parts if p is not part]
        exclude = np.any(others, axis=0) if others else None
        job = BackgroundJob(job_id, fit_part, part.mask, self.model.edge_map, exclude, None, others)
        job.signals.done.connect(self.draft_fit_ready)
        job.signals.failed.connect(self.draft_fit_failed)
        self.jobs[job_id] = job.signals
        self.pool.start(job)

    def draft_fit_ready(self, job_id, fit):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id or self.draft is None:
            return
        part = self.draft.part(self._fitting_id)
        if part is not None and not part.fitted:
            part.candidates = fit.candidates
            part.fitted = True
            part.edited = False
            if part.status != "excluded" and not part.hold_status:
                part.status = fit.status if fit.candidates else "unresolved"
            self.draft.choose(part)
            self.draft.seat_joins(part, self.model.edge_map)
        self.draft.preview_results()
        self._draft_changed()
        self._fit_next(job_id)

    def draft_fit_failed(self, job_id, message):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id or self.draft is None:
            return
        part = self.draft.part(self._fitting_id)
        if part is not None:
            part.fitted = True
            if part.status != "excluded":
                part.status = "unresolved"
        self.select_status.setText(f" Fitting failed: {message}")
        self._draft_changed()
        self._fit_next(job_id)

    def _draft_changed(self):
        self.canvas.rebuild_draft_overlay()
        self.draft_panel.refresh()
        if self.draft_view is not None and self.draft_view.isVisible():
            try:
                self.draft_view.refresh()
            except Exception as err:
                self.statusBar().showMessage(f"Draft 3D view failed ({err}).", 6000)
        self.update_selection_actions()

    def highlight_draft(self, index, from_hover=False):
        if index == self.draft_highlight and from_hover:
            return
        self.draft_highlight = index
        self.draft_panel.set_current(-1 if index is None else index)
        self.canvas.update()
        if self.draft_view is not None:
            self.draft_view.set_highlight(index)

    def selected_draft_part(self):
        if self.draft is None or self.draft_highlight is None:
            return None
        if not (0 <= self.draft_highlight < len(self.draft.parts)):
            return None
        return self.draft.parts[self.draft_highlight]

    def set_draft_tool(self, tool):
        self.draft_tool = tool
        self.draft_panel.set_tool(tool)
        hints = {
            "split": "Split - draw a line across the selected part.",
            "brush_add": "Brush - paint to add to the selected part.",
            "brush_erase": "Brush - paint to erase the selected part.",
            "add_part": "Add part - click the missed part.",
        }
        if self.mode == MODE_DRAFT:
            self.show_hint(hints.get(tool, DRAFT_HINT))

    def part_edges(self, part):
        cached = self._part_edges.get(part.id)
        if cached is None:
            cached = EdgeMap(self.model.image, self.model.sensitivity, mask=part.mask)
            self._part_edges[part.id] = cached
        return cached

    def override_draft_part(self, part_id, kind, axis, size):
        part = self.draft.part(part_id) if self.draft else None
        if part is None:
            return
        self.draft.apply_override(part, self.model.edge_map, kind, axis, size)
        self.draft.preview_results()
        self._draft_changed()

    def draft_press(self, p, shift=False):
        """Handle a click in the draft. Returns True when the stroke tools should not start."""
        part = self.selected_draft_part()
        if self.draft_tool == "split" and part is not None:
            self._split_stroke = [p]
            return True
        if self.draft_tool in ("brush_add", "brush_erase") and part is not None:
            self._brush_points = [p]
            self._paint_now()
            return True
        if self.draft_tool == "add_part":
            self.add_draft_part_at(p)
            return True
        handle = self._handle_at(part, p) if part is not None and not part.locked else None
        if handle is not None:
            self._drag_handle = handle
            self._press_at = p
            self._drag_moved = False
            self._press_shift = shift
            return True
        if part is not None and part.status == "unresolved":
            index = self.canvas._draft_at(p)
            if index == self.draft_highlight:
                self._saved_edge_map = self.model.edge_map
                self.model.edge_map = self.part_edges(part)
                return False  # let the canvas start the three strokes
            return True
        # The list chooses the part. A click on the photo edits that part only,
        # so an overlapping neighbor cannot steal the join.
        if part is None:
            self.highlight_draft(self.canvas._draft_at(p))
        return True

    def draft_move(self, p):
        if self._drag_handle is not None:
            if not self._drag_moved and np.linalg.norm(p - self._press_at) < 4:
                return
            self._drag_moved = True
            self._move_handle(p)
            return
        if self._split_stroke:
            if np.linalg.norm(p - self._split_stroke[-1]) >= 2:
                self._split_stroke.append(p)
            return
        if self._brush_points:
            if np.linalg.norm(p - self._brush_points[-1]) >= 2:
                self._brush_points.append(p)
                self._paint_now()
            return

    def draft_release(self):
        if self._drag_handle is not None:
            part = self.selected_draft_part()
            if not self._drag_moved:
                self._toggle_pin(self._drag_handle, shift=getattr(self, "_press_shift", False))
            elif part is not None:
                self._sync_attachment_seam(part, self._drag_handle)
                remember_surface(self.draft, part)
                self.draft.preview_results()
            self._drag_handle = None
            self.draft.preview_results()
            self._draft_changed()
        elif len(self._split_stroke) >= 2:
            self.split_selected(self._split_stroke)
            self._split_stroke = []
        elif self._brush_points:
            self._finish_brush()
        self._brush_points = []

    def _handle_at(self, part, p):
        cand = None if part is None else part.chosen_candidate
        if cand is None:
            return None
        reach = 10.0 / max(self.canvas.zoom, 0.2)
        # Nearest handle wins. The profile stroke s3 sits close to the axis
        # start, and a click on the yellow end must pin that join.
        best, best_d = None, reach
        for name, point in (("s1", cand.s1), ("s2", cand.s2), ("s3", cand.s3)):
            dist = float(np.linalg.norm(np.asarray(point) - p))
            if dist <= best_d:
                best, best_d = name, dist
        for i, point in enumerate(axis_handles(cand)):
            dist = float(np.linalg.norm(point - p))
            if dist <= best_d:
                best, best_d = f"axis {i}", dist
        return best

    def _move_handle(self, p):
        part = self.selected_draft_part()
        cand = None if part is None else part.chosen_candidate
        if cand is None:
            return
        which = self._drag_handle
        if which in ("s1", "s2", "s3"):
            setattr(cand, which, (float(p[0]), float(p[1])))
        else:
            i = int(which.split()[1])
            handles = axis_handles(cand)
            if cand.straight_axis:
                ends = np.asarray([cand.axis[0], cand.axis[-1]], float)
                if i == 0:
                    ends[0] = p
                elif i == len(handles) - 1:
                    ends[-1] = p
                else:
                    ends += p - handles[i]
                cand.axis = [tuple(ends[0]), tuple(ends[-1])]
            else:
                axis = [np.asarray(q, float) for q in cand.axis]
                j = int(np.argmin([np.linalg.norm(q - handles[i]) for q in axis]))
                moved = reshape_axis(axis, j, p, part.pin_start, part.pin_end)
                if j == 0:
                    self._shift_profile(cand, moved[0] - axis[0])
                cand.axis = [tuple(q) for q in moved]
        if self.draft.rebuild(part, self.part_edges(part)):
            self.draft.preview_results()
            self.canvas.update()
            if self.draft_view is not None and self.draft_view.isVisible():
                self.draft_view.refresh()

    def _shift_profile(self, cand, delta):
        cand.s1 = tuple(np.asarray(cand.s1, float) + delta)
        cand.s2 = tuple(np.asarray(cand.s2, float) + delta)
        cand.s3 = tuple(np.asarray(cand.s3, float) + delta)

    def _toggle_pin(self, which, shift=False):
        part = self.selected_draft_part()
        if part is None or not which.startswith("axis"):
            return
        handles = list(axis_handles(part.chosen_candidate)) if part.chosen_candidate else []
        i = int(which.split()[1])
        if len(handles) == 0 or (i != 0 and i != len(handles) - 1):
            return
        end = 0 if i == 0 else 1
        name = "attach_start" if end == 0 else "attach_end"
        att = getattr(part, name) or {}
        if shift:
            setattr(part, name, {"state": "free"})
            if end == 0:
                part.pin_start = False
            else:
                part.pin_end = False
            self.statusBar().showMessage("This end is free.", 4000)
            return
        if att.get("state") == "review":
            att["state"] = "attached"
            if end == 0:
                part.pin_start = True
            else:
                part.pin_end = True
            parent = self.draft.part(att.get("target") or part.parent)
            if parent is not None:
                parent.locked = True
            self.statusBar().showMessage("Attached this join. The other part stays fixed.", 4000)
            return
        if att.get("state") not in ("attached", "proposed") and not end_is_join(part, end, self.draft):
            self.statusBar().showMessage("That end does not meet another part, so it cannot be pinned.", 4000)
            return
        if end == 0:
            part.pin_start = not part.pin_start
            pinned = part.pin_start
        else:
            part.pin_end = not part.pin_end
            pinned = part.pin_end
        parent = self.draft.part(att.get("target") or part.parent)
        if pinned and parent is not None:
            parent.locked = True
        word = "Pinned" if pinned else "Unpinned"
        self.statusBar().showMessage(f"{word} this join. The other part stays fixed.", 4000)

    def _sync_attachment_seam(self, part, which):
        if part.chosen_candidate is None or not which.startswith("axis"):
            return
        handles = list(axis_handles(part.chosen_candidate))
        i = int(which.split()[1])
        if not handles or (i != 0 and i != len(handles) - 1):
            return
        name = "attach_start" if i == 0 else "attach_end"
        att = getattr(part, name) or {}
        if att.get("state") not in ("attached", "review", "proposed"):
            return
        tip = part.chosen_candidate.axis[0 if i == 0 else -1]
        att["seam"] = [float(tip[0]), float(tip[1])]
        att["at"] = list(att["seam"])

    def nudge_draft_end_depth(self, part_id, end, delta):
        """Move one axis end in depth. The other end keeps its depth."""
        part = self.draft.part(part_id) if self.draft else None
        if part is None or part.locked:
            return
        depths = [float(v) for v in (part.end_depth or [0.0, 0.0])]
        while len(depths) < 2:
            depths.append(0.0)
        depths[0 if end == 0 else 1] += float(delta)
        part.end_depth = depths
        self.draft.preview_results()
        self._draft_changed()

    def toggle_draft_lock(self):
        part = self.selected_draft_part()
        if part is None:
            return
        part.locked = not part.locked
        self._draft_changed()

    def nudge_draft_depth(self, part_id, delta):
        """Move one draft part in depth. A locked part stays put."""
        part = self.draft.part(part_id) if self.draft else None
        if part is None or part.locked:
            return
        part.depth_offset += float(delta)
        self.draft.preview_results()
        self._draft_changed()

    def _paint_now(self):
        part = self.selected_draft_part()
        if part is None:
            return
        add = self.draft_tool == "brush_add"
        part.mask = paint_mask(part.mask, self._brush_points[-1:], 8, add)
        if add:
            added = part.mask
            for other in self.draft.parts:
                if other is not part:
                    other.mask = other.mask & ~added
        part.anchor = label_point(part.mask)
        self._part_edges.pop(part.id, None)
        self.canvas.rebuild_draft_overlay()

    def _finish_brush(self):
        part = self.selected_draft_part()
        if part is None or not part.mask.any():
            return
        refresh_contacts(self.draft, edge_map=self.model.edge_map)
        self.draft.fit(part, self.model.edge_map)
        self.draft.preview_results()
        self._draft_changed()

    def split_selected(self, stroke):
        part = self.selected_draft_part()
        if part is None:
            return
        pieces = split_mask(part.mask, stroke)
        if len(pieces) < 2:
            self.statusBar().showMessage("The line did not cut the part in two.", 4000)
            return
        part.mask = pieces[0]
        part.anchor = label_point(part.mask)
        self._part_edges.pop(part.id, None)
        extra = max((p.color for p in self.draft.parts), default=-1) + 1
        new = ProposedPart(
            id=new_part_id(), mask=pieces[1], color=extra, anchor=label_point(pieces[1]),
        )
        self.draft.parts.append(new)
        refresh_contacts(self.draft, edge_map=self.model.edge_map)
        self.draft.fit(part, self.model.edge_map)
        self.draft.fit(new, self.model.edge_map)
        self.draft.preview_results()
        self._draft_changed()
        self.statusBar().showMessage("Split into two parts.", 4000)

    def merge_draft_part(self):
        part = self.selected_draft_part()
        if self.draft is None or part is None or len(self.draft.parts) < 2:
            return
        others = [p for p in self.draft.parts if p is not part]
        touching = [p for p in others if p.id in part.contacts]
        other = max(touching or others, key=lambda p: int(p.mask.sum()))
        part.mask = part.mask | other.mask
        part.anchor = label_point(part.mask)
        self._part_edges.pop(part.id, None)
        self.draft.parts = [p for p in self.draft.parts if p is not other]
        refresh_contacts(self.draft, edge_map=self.model.edge_map)
        self.draft.fit(part, self.model.edge_map)
        self.draft.preview_results()
        self.draft_highlight = self.draft.index_of(part.id)
        self._draft_changed()

    def add_draft_part_at(self, p):
        if self.segmenter is None and not self.load_segmenter():
            return
        try:
            mask = self.segmenter.segment(self.model.image, [(float(p[0]), float(p[1]))], [1])
        except Exception as err:
            self.statusBar().showMessage(f"No part there: {err}", 5000)
            return
        if self.draft is None or not mask.any():
            return
        for other in self.draft.parts:
            mask = mask & ~other.mask
        if mask.sum() < 20:
            self.statusBar().showMessage("That click is already inside a part.", 4000)
            return
        color = max((part.color for part in self.draft.parts), default=-1) + 1
        part = ProposedPart(id=new_part_id(), mask=mask, color=color, anchor=label_point(mask))
        self.draft.parts.append(part)
        refresh_contacts(self.draft, edge_map=self.model.edge_map)
        self.draft.fit(part, self.model.edge_map)
        self.draft.preview_results()
        self.draft_highlight = self.draft.index_of(part.id)
        self._draft_changed()

    def finish_draft_strokes(self, spec):
        """True when the strokes belong to the selected unresolved part."""
        part = self.selected_draft_part()
        edges = self.model.edge_map
        if self._saved_edge_map is not None:
            self.model.edge_map = self._saved_edge_map
            self._saved_edge_map = None
        if part is None or part.status != "unresolved":
            return False
        if self.draft.set_manual(part, spec, edges):
            self.draft.preview_results()
            self._draft_changed()
            self.statusBar().showMessage("Drew the unresolved part.", 4000)
        else:
            self.statusBar().showMessage("Those strokes did not make a part.", 4000)
        return True

    def accept_draft(self):
        if self.draft is None:
            return
        if not any(p.fitted for p in self.draft.parts):
            self.statusBar().showMessage("Still fitting parts.", 3000)
            return
        if self.draft.blocks_accept():
            self.statusBar().showMessage(
                "An unresolved part is still in the draft. Draw its three strokes, or exclude it.", 6000,
            )
            return
        added = self.draft.accept(self.model)
        self.parts_changed()
        if not added:
            self.statusBar().showMessage("No part had a sweep to add. Exclude nothing, or draw the part by hand.", 6000)
            return
        if self.draft.parts:
            self.draft.preview_results()
            self._draft_changed()
        else:
            self.discard_draft()
        self.statusBar().showMessage(f"Added {len(added)} part(s).", 6000)

    def accept_draft_part(self):
        if self.draft is None:
            return
        row = self.draft_panel.list.currentRow()
        if row < 0 or row >= len(self.draft.parts):
            return
        part = self.draft.parts[row]
        if not part.fitted:
            self.statusBar().showMessage("That part is still being fitted.", 3000)
            return
        added = self.draft.accept(self.model, only_id=part.id)
        self.parts_changed()
        if not added:
            self.statusBar().showMessage("That part has no sweep to add.", 4000)
            return
        if self.draft.parts:
            self.draft.preview_results()
            self._draft_changed()
        else:
            self.discard_draft()

    def exclude_draft_part(self):
        if self.draft is None:
            return
        row = self.draft_panel.list.currentRow()
        if row < 0 or row >= len(self.draft.parts):
            return
        part = self.draft.parts[row]
        if part.status == "excluded":
            part.status = part.prev_status or ("ok" if part.candidates else "unresolved")
            part.prev_status = ""
        else:
            part.prev_status = part.status
            part.status = "excluded"
        from .attachments import invalidate_attachments
        if part.status == "excluded":
            invalidate_attachments(self.draft, part.id)
        refresh_contacts(self.draft, edge_map=self.model.edge_map)
        self.draft.preview_results()
        self._draft_changed()

    def discard_draft(self):
        """Drop the draft and ignore a suggestion that is still running."""
        active = self.mode == MODE_DRAFT or self.draft is not None
        if not active:
            return
        if self._saved_edge_map is not None:
            self.model.edge_map = self._saved_edge_map
            self._saved_edge_map = None
        self.draft_tool = "select"
        self._drag_handle = None
        if self.mode == MODE_DRAFT:
            self.mode = MODE_NONE
            self.job_id += 1
        self.draft = None
        self.draft_highlight = None
        self._fitting_id = None
        self.canvas.draft_overlay = None
        self.draft_panel.hide()
        if self.draft_view is not None:
            try:
                self.draft_view.refresh()
            except Exception:
                pass
            self.draft_view.hide()
        self.select_status.setText("")
        self.update_selection_actions()
        self.canvas.update()
        if self.model.image is not None:
            self.canvas.reset_stroke()

    def fit_selection(self):
        """Add a part fitted to the accepted selection (fitting.py)."""
        if not self.require_image() or self.model.mask is None:
            return
        self.select_act.setChecked(False)
        self.drop_suggestion()
        self.job_id += 1
        job = BackgroundJob(self.job_id, fit_part, self.model.mask, self.model.edge_map)
        job.signals.done.connect(self.fit_ready)
        job.signals.failed.connect(self.fit_failed)
        self.jobs[self.job_id] = job.signals
        self.select_status.setText(" Fitting a part to the selection...")
        self.pool.start(job)

    def fit_ready(self, job_id, fit):
        self.jobs.pop(job_id, None)
        if job_id != self.job_id:
            return
        self.select_status.setText("")
        if fit.status == "unresolved":
            self.statusBar().showMessage("No round or box shape fits the selection. Draw this part by hand.", 8000)
            return
        best = fit.best
        spec = PartSpec(**best.spec_fields(), source="proposed", mask=mask_to_text(self.model.mask))
        try:
            self.model.add_part(spec)
        except ValueError as err:
            self.statusBar().showMessage(f"Part not added: {err}", 5000)
            return
        self.parts_changed()
        note = " Another shape fits almost as well; check it in Show 3D." if fit.status == "review" else ""
        self.statusBar().showMessage(
            f"Added a part: {best.label()} (covers {best.metrics['iou']:.0%} of the selection).{note}", 10000
        )

    def fit_failed(self, job_id, message):
        self.jobs.pop(job_id, None)
        if job_id == self.job_id:
            self.select_status.setText(f" Fitting failed: {message}")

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
        self.model.set_mask(mask)
        self.drop_suggestion()
        self.canvas.refresh_edges()
        self.parts_changed()
        if self.model.failed:
            self.statusBar().showMessage(
                f"{len(self.model.failed)} part(s) could not be rebuilt with the new outline and keep their previous shape.",
                6000,
            )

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
        self.discard_draft()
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
        self.discard_draft()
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
        levels, with_colliders, one_file = dialog.values()
        merge = dialog.merge.isChecked()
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
            by_level = []
            for lod in levels:
                meshes = self.model.part_meshes(lod)
                if merge:
                    # In one file the levels are named like the app's parts, so the Unity
                    # import script also recognizes a merged model without colliders.
                    merged = merge_parts(meshes, "part_0_merged" if one_file else path.stem)
                    meshes, pieces = [merged.mesh], max(pieces, merged.pieces)
                by_level.append(meshes)
            if one_file:
                written += export_model(path, lod_group_parts(by_level), texture, colliders, frame)
            else:
                for lod, meshes in zip(levels, by_level):
                    name = path.name if len(levels) == 1 else f"{path.stem}_{LOD_LEVELS[lod].name}{path.suffix}"
                    written += export_model(path.with_name(name), meshes, texture, colliders, frame)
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
