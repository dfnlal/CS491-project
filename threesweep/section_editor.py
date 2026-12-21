"""Editor for free-form cross-sections (FR17, use case UC14).

Drag the squares to shape the closed curve. Double-click the curve to add
a point, right-click a point to delete it. With "Mirror" on, the right
half follows the left one, for symmetric sections.

Coordinates are -1..1 in the drawing area, x to the right and y down.
"""

import numpy as np
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QPushButton, QVBoxLayout, QWidget

from .freeform import section_outline

# A rounded shape with a slight waist: clearly not a circle, easy to change.
DEFAULT_SECTION = [
    [0.0, -0.45], [-0.55, -0.62], [-0.85, 0.0], [-0.55, 0.62],
    [0.0, 0.45], [0.55, 0.62], [0.85, 0.0], [0.55, -0.62],
]
LIMIT = 0.95
GRAB = 9.0  # pixels


def mirrored(half):
    """Full section from its left half, whose first and last points lie on the mirror line."""
    return half + [[-x, y] for x, y in reversed(half[1:-1])]


def left_half(points):
    """Left half of a section, with a point where it crosses the mirror line at
    each end, or None when the section does not cross it exactly twice."""
    try:
        outline = section_outline(points, 400)
    except ValueError:
        return None
    ahead = np.roll(outline, -1, axis=0)
    cross = np.nonzero((outline[:, 0] < 0) != (ahead[:, 0] < 0))[0]
    if len(cross) != 2:
        return None
    a, b = outline[cross], ahead[cross]
    ys = sorted(float(y) for y in a[:, 1] - a[:, 0] * (b - a)[:, 1] / (b - a)[:, 0])
    n = len(points)
    left = [i for i in range(n) if points[i][0] < -0.02]
    if not left:
        return None
    start = next((i for i in left if (i - 1) % n not in left), left[0])
    chain = [list(points[(start + s) % n]) for s in range(n) if (start + s) % n in left]
    if chain[0][1] > chain[-1][1]:
        chain.reverse()
    half = [[0.0, ys[0]]] + chain + [[0.0, ys[1]]]
    try:
        section_outline(mirrored(half))
    except ValueError:
        return None
    return half


class SectionCanvas(QWidget):
    changed = pyqtSignal()

    def __init__(self, points):
        super().__init__()
        self.setFixedSize(420, 420)
        self.setMouseTracking(True)
        self.points = [list(map(float, p)) for p in points]
        self.half = None  # the left half while mirroring
        self.dragged = None

    # --- points ----------------------------------------------------------

    def set_mirror(self, on):
        """Turn mirroring on or off. Returns False if the section cannot be mirrored."""
        self.half = left_half(self.points) if on else None
        if self.half is not None:
            self.points = mirrored(self.half)
        self.update()
        self.changed.emit()
        return not on or self.half is not None

    def error(self):
        try:
            section_outline(self.points)
        except ValueError as err:
            return str(err)
        return None

    def _in_half(self, i):
        """(index in the left half, sign of x) for point i of the full section."""
        n = len(self.half)
        return (i, 1.0) if i < n else (2 * n - 2 - i, -1.0)

    def move_point(self, i, p):
        x, y = (float(np.clip(c, -LIMIT, LIMIT)) for c in p)
        if self.half is None:
            self.points[i] = [x, y]
        else:
            k, sign = self._in_half(i)
            on_line = k in (0, len(self.half) - 1)
            self.half[k] = [0.0 if on_line else min(sign * x, -0.03), y]
            self.points = mirrored(self.half)
        self.update()
        self.changed.emit()

    def add_point(self, p):
        """Insert a point between the two neighbors whose stretch of the curve is nearest."""
        p = [float(np.clip(c, -LIMIT, LIMIT)) for c in p]
        if self.half is not None:
            p[0] = min(-abs(p[0]), -0.03)
        pts = self.points if self.half is None else self.half
        a = np.array(pts)
        b = np.roll(a, -1, axis=0) if self.half is None else a[1:]
        a = a[: len(b)]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        i = int(np.argmin(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))
        pts.insert(i + 1, p)
        if self.half is not None:
            self.points = mirrored(self.half)
        self.update()
        self.changed.emit()

    def delete_point(self, i):
        if self.half is not None:
            k, _ = self._in_half(i)
            if k in (0, len(self.half) - 1) or len(self.half) <= 3:
                return
            del self.half[k]
            self.points = mirrored(self.half)
        elif len(self.points) > 3:
            del self.points[i]
        self.update()
        self.changed.emit()

    # --- mouse -----------------------------------------------------------

    def to_screen(self, p):
        half = self.width() / 2
        return QPointF(half + p[0] * half, half + p[1] * half)

    def from_screen(self, pos):
        half = self.width() / 2
        return np.array([pos.x() / half - 1.0, pos.y() / half - 1.0])

    def point_at(self, pos):
        gaps = [np.hypot(q.x() - pos.x(), q.y() - pos.y()) for q in map(self.to_screen, self.points)]
        i = int(np.argmin(gaps))
        return i if gaps[i] <= GRAB else None

    def mousePressEvent(self, event):
        i = self.point_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragged = i
        elif event.button() == Qt.MouseButton.RightButton and i is not None:
            self.dragged = None
            self.delete_point(i)

    def mouseMoveEvent(self, event):
        if self.dragged is not None:
            self.move_point(self.dragged, self.from_screen(event.position()))

    def mouseReleaseEvent(self, event):
        self.dragged = None

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.point_at(event.position()) is None:
            self.add_point(self.from_screen(event.position()))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f5f5f3"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.half is not None:
            painter.setPen(QPen(QColor("#555555"), 1.5, Qt.PenStyle.DashLine))
            painter.drawLine(self.to_screen((0, -1)), self.to_screen((0, 1)))
        try:
            outline = section_outline(self.points, 200)
            painter.setPen(QPen(QColor("#1b5fb4"), 2.5))
            painter.setBrush(QColor(27, 95, 180, 30))
        except ValueError:  # show the points' order, in red, so the problem can be fixed
            outline = self.points
            painter.setPen(QPen(QColor("#d32f2f"), 1.5, Qt.PenStyle.DashLine))
        painter.drawPolygon(QPolygonF([self.to_screen(p) for p in outline]))
        painter.setPen(QPen(QColor("#1b5fb4"), 2))
        painter.setBrush(QColor("#ffffff"))
        for p in self.points:
            q = self.to_screen(p)
            painter.drawRect(int(q.x()) - 5, int(q.y()) - 5, 10, 10)


class SectionEditor(QDialog):
    def __init__(self, parent=None, section=None):
        super().__init__(parent)
        self.setWindowTitle("Draw cross-section")
        layout = QVBoxLayout(self)
        self.canvas = SectionCanvas(section or DEFAULT_SECTION)
        layout.addWidget(self.canvas)
        self.mirror_box = QCheckBox("Mirror across the dashed line")
        layout.addWidget(self.mirror_box)
        hint = QLabel(
            "Drag a square to change the curve. Double-click the curve to add a point,\n"
            "right-click a point to delete it. Draw the end of the part as you see it in the\n"
            "photo; the first two strokes set its width and tilt."
        )
        hint.setStyleSheet("color: #888;")
        layout.addWidget(hint)
        self.message = QLabel()
        self.message.setStyleSheet("color: #d32f2f;")
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.buttons()[0].setAutoDefault(False)  # so that Enter belongs to the other one
        self.use_button = QPushButton("Use as profile")
        buttons.addButton(self.use_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.use_button.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.mirror_box.toggled.connect(self.toggle_mirror)
        self.canvas.changed.connect(self.check)
        # Start mirrored only when that leaves the section as it is.
        half = left_half(self.canvas.points)
        if half is not None and _same_points(mirrored(half), self.canvas.points):
            self.mirror_box.setChecked(True)
        self.check()

    def toggle_mirror(self, on):
        if not self.canvas.set_mirror(on):
            self.mirror_box.setChecked(False)
            self.message.setText("This curve cannot be mirrored: it has to cross the middle exactly twice.")

    def check(self):
        error = self.canvas.error()
        self.message.setText(error or "")
        self.use_button.setEnabled(error is None)

    def section(self):
        return [[round(x, 5), round(y, 5)] for x, y in self.canvas.points]


def _same_points(a, b, tolerance=0.01):
    if len(a) != len(b):
        return False
    a, b = np.array(a), np.array(b)
    return bool(np.linalg.norm(a[:, None] - b[None], axis=-1).min(axis=1).max() < tolerance)


def edit_section(parent=None, section=None):
    """Show the editor. Returns the new control points, or None if cancelled."""
    dialog = SectionEditor(parent, section)
    return dialog.section() if dialog.exec() == QDialog.DialogCode.Accepted else None
