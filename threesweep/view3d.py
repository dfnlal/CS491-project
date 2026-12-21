"""3D view and part editor inside the app (pyqtgraph + OpenGL).

Choose a part, by a click on it or in the list, and move, rotate or scale
it; the other parts stay as they are. Edits are stored in the model, so
Export and Save project include them.

Drag with the left mouse button to orbit, the wheel zooms, middle drag
(or Ctrl + left drag) pans.
"""

import numpy as np
from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtGui import QVector3D
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import pyqtgraph.opengl as gl
from OpenGL import GL

# Draw over the model in its own color (no depth test, normal blending).
ON_TOP = {
    GL.GL_DEPTH_TEST: False,
    GL.GL_BLEND: True,
    "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA),
}

from .gameready import LOD_LEVELS
from .picking import mesh_at
from .section_editor import edit_section
from .texmesh import PhotoTexture, TexturedMesh
from .theme import BACK, icon
from .widgets import Check, NumberField, Section, leave_keys_to_the_photo, note, segments
from .workspace import FULL


# Light from the front, above and to the right (pyqtgraph space, Z up,
# -Y toward where the photo was taken).
LIGHT = np.array([0.35, -0.8, 0.5]) / np.linalg.norm([0.35, -0.8, 0.5])


def to_display(vertices, origin):
    """Model space (Y up) -> pyqtgraph space (Z up), relative to origin."""
    v = vertices - origin
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


class View3D(QWidget):
    """The 3D model, shown next to the photo. `panel` holds the editor of the chosen part."""

    def __init__(self, model, window):
        super().__init__()
        self.model, self.win = model, window
        self.row = None  # the chosen part
        self.items = []
        self.collider_items = []
        self.lod = 0
        self.origin = np.zeros(3)
        self.extent = 100.0
        self.photo = PhotoTexture()

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(BACK)
        self.view.setMinimumWidth(260)
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.view.installEventFilter(self)
        self._pressed = None
        self.grid = gl.GLGridItem()
        self.grid.setColor((255, 255, 255, 40))
        self.view.addItem(self.grid)

        bar = QFrame()
        bar.setObjectName("bar")
        line = QHBoxLayout(bar)
        line.setContentsMargins(12, 6, 8, 6)
        self.hint = note("3D model")
        self.hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        line.addWidget(self.hint, 1)
        self.wide_button = self._button("wide", "Full width", window.toggle_full_3d)
        self.wide_button.setCheckable(True)
        for button in (self._button("camera", "As in the photo", self.reset_camera), self.wide_button,
                       self._button("close", "Hide 3D", window.toggle_3d)):
            line.addWidget(button)
        bar.setFixedHeight(50)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addWidget(self.view, 1)

        self.spins = {}
        self.edit_box = Section("Move, rotate, scale")
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(5)
        for col, axis in enumerate("XYZ"):
            grid.addWidget(note(axis), 0, col + 1, alignment=Qt.AlignmentFlag.AlignCenter)
        for row, (key, label, lo, hi, step, digits) in enumerate(
            (
                ("translate", "Move", -1e4, 1e4, 5.0, 1),
                ("rotate", "Rotate", -180.0, 180.0, 5.0, 1),
                ("scale", "Scale", 0.05, 20.0, 0.05, 2),
            ),
            start=1,
        ):
            grid.addWidget(QLabel(label), row, 0)
            for col in range(3):
                spin = NumberField()
                spin.setRange(lo, hi)
                spin.setSingleStep(step)
                spin.setDecimals(digits)
                spin.setButtonSymbols(NumberField.ButtonSymbols.NoButtons)
                spin.setToolTip("Click, then type a number or turn the wheel.")
                spin.setMinimumWidth(40)
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda value, k=key, c=col: self.edit(k, c, value))
                grid.addWidget(spin, row, col + 1)
                self.spins[(key, col)] = spin
        self.edit_box.addLayout(grid)
        reset = QPushButton("Reset")
        reset.setToolTip("Puts the part back where the photo shows it.")
        reset.clicked.connect(self.reset_part)
        self.edit_box.addWidget(reset)

        # hollow: open one end and leave walls and a floor of chosen thickness
        self.hollow_section = Section("Inside")
        self.hollow_box = Check("Hollow, like a cup")
        self.hollow_box.toggled.connect(self.set_hollow)
        self.hollow_section.addWidget(self.hollow_box)
        self.wall_label = note()
        self.hollow_section.addWidget(self.wall_label)
        self.wall_slider = QSlider(Qt.Orientation.Horizontal)
        self.wall_slider.setRange(3, 80)
        self.wall_slider.setToolTip("Wall and floor thickness, as a percentage of the part's radius")
        self.wall_slider.valueChanged.connect(self.set_wall)
        self.hollow_section.addWidget(self.wall_slider)
        self.open_label = note("Open at")
        self.hollow_section.addWidget(self.open_label)
        self.open_box = segments(("First end", "Other end"), ("The end where you drew the first two strokes.",))
        self.open_box.currentIndexChanged.connect(self.set_open_end)
        self.hollow_section.addWidget(self.open_box)
        self.section_button = QPushButton("Edit cross-section...")
        self.section_button.setToolTip("Change the curve this free-form part was made from.")
        self.section_button.clicked.connect(self.edit_section)
        self.edit_box.addWidget(self.section_button)

        self.choose = Section("Edit in 3D")
        self.choose.addWidget(note("Choose a part in the list or click it in 3D to move, resize or hollow it."))

        game = Section("For games", folded=False)
        self.lod_box = QComboBox()
        self.lod_box.currentIndexChanged.connect(self.set_lod)
        game.addWidget(note("Detail level (LOD)"))
        game.addWidget(self.lod_box)
        self.collider_box = Check("Show colliders")
        self.collider_box.toggled.connect(lambda _: self.draw_colliders())
        game.addWidget(self.collider_box)
        self.collider_label = note()
        self.collider_label.hide()
        game.addWidget(self.collider_label)

        self.panel = QWidget()
        side = QVBoxLayout(self.panel)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        for section in (self.choose, self.edit_box, self.hollow_section, game):
            side.addWidget(section)
        leave_keys_to_the_photo(self.panel)
        self.select_part(window.selected)

    def _button(self, name, text, slot):
        button = QToolButton()
        button.setIcon(icon(name))
        button.setToolTip(text)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda: slot())
        return button

    def show_mode(self, mode):
        self.wide_button.setChecked(mode == FULL)
        self.hint.setText("Drag to turn, wheel to zoom, click a part to choose it." if mode == FULL else "3D model")

    def eventFilter(self, watched, event):
        """A click that does not turn the model chooses the part under it."""
        if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.position()
            self.win.focus_page()  # out of the number fields
        elif event.type() == QEvent.Type.MouseButtonRelease and self._pressed is not None:
            at, start, self._pressed = event.position(), self._pressed, None
            if (at - start).manhattanLength() < 4:
                self.win.select_part(self.part_at(at))
        return False

    def part_at(self, at):
        size = (self.view.width(), self.view.height())
        area = (0, 0, *size)
        matrix = np.array((self.view.projectionMatrix(area, area) * self.view.viewMatrix()).copyDataTo()).reshape(4, 4)
        meshes = [(to_display(m.vertices, self.origin), m.faces) for m in self.model.part_meshes(1)]
        return mesh_at(matrix, size, (at.x(), at.y()), meshes)

    # --- scene -----------------------------------------------------------

    def refresh(self, reset_camera=False):
        for item in self.items:
            self.view.removeItem(item)
        self.items = []
        if self.model.image is None or not self.model.results:
            self.select_part(None)
            self.draw_colliders()
            return
        self.photo.set_image(self.model.texture_image()[..., ::-1])
        self.update_lod_labels()
        allv = np.concatenate([m.vertices for m in self.model.part_meshes(0)])
        meshes = self.model.part_meshes(self.lod)
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        self.origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        self.extent = float((hi - lo).max())
        self.grid.setSize(self.extent * 2, self.extent * 2)
        self.grid.setSpacing(self.extent / 10, self.extent / 10)

        for mesh in meshes:
            verts = to_display(mesh.vertices, self.origin)
            item = TexturedMesh(
                self.photo, LIGHT, vertexes=verts, faces=mesh.faces, uv=mesh.uv, smooth=mesh.kind != "rect",
                weld=mesh.weld,
            )
            self.view.addItem(item)
            self.items.append(item)
        # the selected part's axis, drawn on top
        self.axis_line = gl.GLLinePlotItem(color=(1.0, 0.85, 0.2, 1.0), width=3, antialias=True, glOptions=ON_TOP)
        self.view.addItem(self.axis_line)
        self.items.append(self.axis_line)

        self.select_part(self.row)
        self.draw_colliders()
        if reset_camera:
            self.reset_camera()

    def update_lod_labels(self):
        self.lod_box.blockSignals(True)
        self.lod_box.clear()
        for i, level in enumerate(LOD_LEVELS):
            self.lod_box.addItem(f"{level.label} - {self.model.triangle_count(i):,} triangles")
        self.lod_box.setCurrentIndex(self.lod)
        self.lod_box.blockSignals(False)

    def set_lod(self, index):
        if index >= 0 and index != self.lod:
            self.lod = index
            self.refresh()

    def draw_colliders(self):
        for item in self.collider_items:
            self.view.removeItem(item)
        self.collider_items = []
        self.collider_label.setVisible(self.collider_box.isChecked() and bool(self.model.results))
        if not self.collider_box.isChecked() or not self.model.results:
            return
        colliders = self.model.colliders()
        kinds = [c.kind for c in colliders]
        self.collider_label.setText(
            f"{len(colliders)} colliders: {kinds.count('box')} box, {kinds.count('cylinder')} cylinder"
            + (f", {kinds.count('convex')} convex" if "convex" in kinds else "")
        )
        for c in colliders:
            item = gl.GLMeshItem(
                vertexes=to_display(c.vertices, self.origin),
                faces=c.faces,
                drawFaces=False,
                drawEdges=True,
                edgeColor=(0.3, 1.0, 0.45, 1.0),
                glOptions=ON_TOP,
            )
            self.view.addItem(item)
            self.collider_items.append(item)

    def reset_camera(self):
        # azimuth -90 puts the camera where the photo was taken from
        self.view.setCameraPosition(
            pos=QVector3D(0.0, 0.0, self.extent * 0.4), elevation=20, azimuth=-90,
            distance=1.4 * self.extent * max(1.0, self.view.width() / max(self.view.height(), 1)),
        )

    def reset_camera_soon(self):
        """For a view that was just shown: it has its size only after the events that wait."""
        QTimer.singleShot(0, self.reset_camera)

    def select_part(self, row):
        self.row = row if row is not None and 0 <= row < len(self.model.specs) else None
        row = self.row
        self.choose.setVisible(row is None)
        self.edit_box.setVisible(row is not None)
        self.hollow_section.setVisible(row is not None)
        if row is None:
            if self.items:
                self.axis_line.setVisible(False)
            return
        if self.items:
            self.show_axis(row)
        spec = self.model.specs[row]
        for (key, col), spin in self.spins.items():
            spin.blockSignals(True)
            spin.setValue(getattr(spec, key)[col])
            spin.blockSignals(False)
        for widget, value in (
            (self.hollow_box, spec.hollow),
            (self.wall_slider, round(spec.wall * 100)),
            (self.open_box, 0 if spec.open_end == "start" else 1),
        ):
            widget.blockSignals(True)
            if widget is self.hollow_box:
                widget.setChecked(value)
            elif widget is self.wall_slider:
                widget.setValue(value)
            else:
                widget.setCurrentIndex(value)
            widget.blockSignals(False)
        self.section_button.setVisible(spec.kind == "free")
        self.update_hollow_widgets(spec)

    def update_hollow_widgets(self, spec):
        self.wall_label.setText(f"Wall thickness: {round(spec.wall * 100)}%")
        for widget in (self.wall_label, self.wall_slider, self.open_label, self.open_box):
            widget.setVisible(spec.hollow)

    def _edit_spec(self, **changes):
        row = self.row
        if row is None:
            return
        spec = self.model.specs[row]
        for key, value in changes.items():
            setattr(spec, key, value)
        self.update_hollow_widgets(spec)
        self.update_part(row)
        self.update_lod_labels()
        self.win.part_edited(tuple(changes))

    def edit_section(self):
        row = self.row
        if row is None or self.model.specs[row].kind != "free":
            return
        section = edit_section(self, self.model.specs[row].section)
        if section is None:
            return
        try:
            self.model.set_section(row, section)
        except ValueError as err:
            QMessageBox.warning(self, "3-Sweep", f"Cross-section not changed: {err}")
            return
        self.win.parts_changed()

    def set_hollow(self, on):
        self._edit_spec(hollow=bool(on))

    def set_wall(self, percent):
        self._edit_spec(wall=percent / 100.0)

    def set_open_end(self, index):
        self._edit_spec(open_end="start" if index == 0 else "end")

    def edit(self, key, col, value):
        if self.row is None:
            return
        getattr(self.model.specs[self.row], key)[col] = float(value)
        self.update_part(self.row)
        self.win.part_edited((key, col))

    def reset_part(self):
        if self.row is not None:
            self.model.specs[self.row].reset_edits()
            self.select_part(self.row)
            self.update_part(self.row)
            self.win.part_edited("reset")

    def update_part(self, row):
        mesh = self.model.part_mesh(row, self.lod)
        verts = to_display(mesh.vertices, self.origin)
        self.items[row].setMeshData(vertexes=verts, faces=mesh.faces, uv=mesh.uv, smooth=mesh.kind != "rect", weld=mesh.weld)
        self.show_axis(row)
        self.draw_colliders()

    def show_axis(self, row):
        """Draw the part's axis, moved along with the part's edits."""
        self.axis_line.setVisible(row == self.row)
        centers = self.model.place(self.model.results[row].centers, row)
        self.axis_line.setData(pos=to_display(centers, self.origin))
