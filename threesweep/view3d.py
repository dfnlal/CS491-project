"""3D view and part editor inside the app (pyqtgraph + OpenGL).

Pick a part in the list and move, rotate or scale it; the other parts
stay as they are. Edits are stored in the model, so Export and Save
project include them.

Drag with the left mouse button to orbit, the wheel zooms, middle drag
(or Ctrl + left drag) pans.
"""

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QVector3D
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSlider,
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
from .section_editor import edit_section
from .texmesh import PhotoTexture, TexturedMesh


# Light from the front, above and to the right (pyqtgraph space, Z up,
# -Y toward where the photo was taken).
LIGHT = np.array([0.35, -0.8, 0.5]) / np.linalg.norm([0.35, -0.8, 0.5])


def to_display(vertices, origin):
    """Model space (Y up) -> pyqtgraph space (Z up), relative to origin."""
    v = vertices - origin
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


class View3D(QWidget):
    def __init__(self, model, export_callback=None):
        super().__init__()
        self.setWindowTitle("3-Sweep - 3D view")
        self.resize(1100, 720)
        self.model = model
        self.export_callback = export_callback
        self.items = []
        self.collider_items = []
        self.lod = 0
        self.origin = np.zeros(3)
        self.extent = 100.0
        self.photo = PhotoTexture()

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor("#1e1e1e")
        self.grid = gl.GLGridItem()
        self.grid.setColor((255, 255, 255, 40))
        self.view.addItem(self.grid)

        self.part_list = QListWidget()
        self.part_list.currentRowChanged.connect(self.select_part)

        self.spins = {}
        edit_box = QGroupBox("Selected part")
        grid = QGridLayout(edit_box)
        for col, axis in enumerate("XYZ"):
            grid.addWidget(QLabel(axis), 0, col + 1, alignment=Qt.AlignmentFlag.AlignCenter)
        for row, (key, label, lo, hi, step) in enumerate(
            (
                ("translate", "Move", -1e4, 1e4, 5.0),
                ("rotate", "Rotate", -180.0, 180.0, 5.0),
                ("scale", "Scale", 0.05, 20.0, 0.05),
            ),
            start=1,
        ):
            grid.addWidget(QLabel(label), row, 0)
            for col in range(3):
                spin = QDoubleSpinBox()
                spin.setRange(lo, hi)
                spin.setSingleStep(step)
                spin.setDecimals(2)
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda value, k=key, c=col: self.edit(k, c, value))
                grid.addWidget(spin, row, col + 1)
                self.spins[(key, col)] = spin
        reset = QPushButton("Reset part")
        reset.clicked.connect(self.reset_part)
        grid.addWidget(reset, 4, 0, 1, 4)

        # hollow: open one end and leave walls and a floor of chosen thickness
        self.hollow_box = QCheckBox("Hollow (e.g. inside of a cup)")
        self.hollow_box.toggled.connect(self.set_hollow)
        grid.addWidget(self.hollow_box, 5, 0, 1, 4)
        self.wall_label = QLabel()
        grid.addWidget(self.wall_label, 6, 0, 1, 2)
        self.wall_slider = QSlider(Qt.Orientation.Horizontal)
        self.wall_slider.setRange(3, 80)
        self.wall_slider.setToolTip("Wall and floor thickness, as a percentage of the part's radius")
        self.wall_slider.valueChanged.connect(self.set_wall)
        grid.addWidget(self.wall_slider, 6, 2, 1, 2)
        grid.addWidget(QLabel("Open end"), 7, 0, 1, 2)
        self.open_box = QComboBox()
        self.open_box.addItems(["Profile end", "Other end"])
        self.open_box.setToolTip("Profile end: the end where you drew the first two strokes.")
        self.open_box.currentIndexChanged.connect(self.set_open_end)
        grid.addWidget(self.open_box, 7, 2, 1, 2)
        self.section_button = QPushButton("Edit cross-section...")
        self.section_button.setToolTip("For free-form parts: change the curve the part was made from.")
        self.section_button.clicked.connect(self.edit_section)
        grid.addWidget(self.section_button, 8, 0, 1, 4)

        hint = QLabel(
            "Each part is edited on its own: for example, make a table top\n"
            "wider without touching the legs.\n\n"
            "Mouse: left drag orbits, wheel zooms,\nmiddle drag pans."
        )
        hint.setStyleSheet("color: #888;")
        export = QPushButton("Export model (.glb / .obj)...")
        export.clicked.connect(lambda: self.export_callback and self.export_callback())
        home = QPushButton("Reset camera")
        home.clicked.connect(self.reset_camera)

        game_box = QGroupBox("Game-ready")
        game = QVBoxLayout(game_box)
        self.lod_box = QComboBox()
        self.lod_box.currentIndexChanged.connect(self.set_lod)
        game.addWidget(QLabel("Detail level (LOD)"))
        game.addWidget(self.lod_box)
        self.collider_box = QCheckBox("Show colliders")
        self.collider_box.toggled.connect(lambda _: self.draw_colliders())
        game.addWidget(self.collider_box)
        self.collider_label = QLabel()
        self.collider_label.setStyleSheet("color: #888;")
        game.addWidget(self.collider_label)

        side = QVBoxLayout()
        side.addWidget(QLabel("Parts"))
        side.addWidget(self.part_list, 1)
        side.addWidget(edit_box)
        side.addWidget(game_box)
        side.addWidget(home)
        side.addWidget(export)
        side.addWidget(hint)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(330)

        layout = QHBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addWidget(panel)

    # --- scene -----------------------------------------------------------

    def refresh(self, reset_camera=False):
        for item in self.items:
            self.view.removeItem(item)
        self.items = []
        if self.model.image is None or not self.model.results:
            self.part_list.clear()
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

        row = self.part_list.currentRow()
        self.part_list.blockSignals(True)
        self.part_list.clear()
        self.part_list.addItems([self.model.part_name(i) for i in range(len(meshes))])
        self.part_list.blockSignals(False)
        self.part_list.setCurrentRow(min(max(row, 0), len(meshes) - 1))
        self.select_part(self.part_list.currentRow())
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
        if not self.collider_box.isChecked() or not self.model.results:
            self.collider_label.setText("")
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
            pos=QVector3D(0.0, 0.0, self.extent * 0.4), distance=self.extent * 2.2, elevation=20, azimuth=-90
        )

    def select_part(self, row):
        if not (0 <= row < len(self.model.specs)):
            return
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
        self.section_button.setEnabled(spec.kind == "free")
        self.update_hollow_widgets(spec)

    def update_hollow_widgets(self, spec):
        self.wall_label.setText(f"Wall thickness: {round(spec.wall * 100)}%")
        self.wall_slider.setEnabled(spec.hollow)
        self.open_box.setEnabled(spec.hollow)

    def _edit_spec(self, **changes):
        row = self.part_list.currentRow()
        if not (0 <= row < len(self.model.specs)):
            return
        spec = self.model.specs[row]
        for key, value in changes.items():
            setattr(spec, key, value)
        self.update_hollow_widgets(spec)
        self.update_part(row)
        self.update_lod_labels()

    def edit_section(self):
        row = self.part_list.currentRow()
        if not (0 <= row < len(self.model.specs)) or self.model.specs[row].kind != "free":
            return
        section = edit_section(self, self.model.specs[row].section)
        if section is None:
            return
        try:
            self.model.set_section(row, section)
        except ValueError as err:
            QMessageBox.warning(self, "3-Sweep", f"Cross-section not changed: {err}")
            return
        self.refresh()

    def set_hollow(self, on):
        self._edit_spec(hollow=bool(on))

    def set_wall(self, percent):
        self._edit_spec(wall=percent / 100.0)

    def set_open_end(self, index):
        self._edit_spec(open_end="start" if index == 0 else "end")

    def edit(self, key, col, value):
        row = self.part_list.currentRow()
        if not (0 <= row < len(self.model.specs)):
            return
        getattr(self.model.specs[row], key)[col] = float(value)
        self.update_part(row)

    def reset_part(self):
        row = self.part_list.currentRow()
        if 0 <= row < len(self.model.specs):
            self.model.specs[row].reset_edits()
            self.select_part(row)
            self.update_part(row)

    def update_part(self, row):
        mesh = self.model.part_mesh(row, self.lod)
        verts = to_display(mesh.vertices, self.origin)
        self.items[row].setMeshData(vertexes=verts, faces=mesh.faces, uv=mesh.uv, smooth=mesh.kind != "rect", weld=mesh.weld)
        self.show_axis(row)
        self.draw_colliders()

    def show_axis(self, row):
        """Draw the part's axis, moved along with the part's edits."""
        centers = self.model.place(self.model.results[row].centers, row)
        self.axis_line.setData(pos=to_display(centers, self.origin))
