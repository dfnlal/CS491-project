"""3D preview of a draft: one flat color per part, and a fixed side view.

The side view looks along the photo's left-right axis with a narrow field
of view, so a part that floats or leans in depth is obvious. It does not
orbit. The existing View3D editor is unchanged and still edits accepted parts.
"""

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QVector3D
from PyQt6.QtWidgets import QDockWidget, QHBoxLayout, QSizePolicy, QWidget

import pyqtgraph.opengl as gl

from .mesh import primitive_mesh
from .model import upright_rotation
from .view3d import to_display


class _FixedView(gl.GLViewWidget):
    """A view the mouse does not move."""

    def mousePressEvent(self, event):
        event.ignore()

    def mouseMoveEvent(self, event):
        event.ignore()

    def mouseReleaseEvent(self, event):
        event.ignore()

    def wheelEvent(self, event):
        event.ignore()


class DraftView(QDockWidget):
    def __init__(self, window):
        super().__init__("Draft 3D", window)
        self.win = window
        self.highlight = None
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor("#1e1e1e")
        self.side = _FixedView()
        self.side.setBackgroundColor("#1e1e1e")
        self.side.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._items = []
        body = QWidget()
        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 3)
        layout.addWidget(self.side, 2)
        self.setWidget(body)
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea)

    def set_highlight(self, index):
        if index == self.highlight:
            return
        self.highlight = index
        self.refresh()

    def refresh(self):
        for view, item in self._items:
            view.removeItem(item)
        self._items = []
        draft = self.win.draft
        if draft is None:
            return
        results, ids = draft.preview_results()
        if not results:
            return
        rot = upright_rotation(results)
        by_id = {p.id: p for p in draft.parts}
        meshes = []
        for result, part_id in zip(results, ids):
            verts, faces = primitive_mesh(result)
            meshes.append((by_id[part_id], verts @ rot.T, faces))
        allv = np.concatenate([v for _, v, _ in meshes])
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        extent = max(float((hi - lo).max()), 1.0)
        center = QVector3D(0, 0, extent * 0.35)
        for part, verts, faces in meshes:
            shown = to_display(verts, origin)
            index = draft.index_of(part.id)
            color = _gl_color(part, highlighted=index is not None and index == self.highlight)
            smooth = part.chosen_candidate is not None and part.chosen_candidate.kind == "circle"
            for view in (self.view, self.side):
                item = gl.GLMeshItem(
                    vertexes=shown, faces=faces, color=color, smooth=smooth,
                    shader="shaded", drawEdges=index == self.highlight,
                )
                view.addItem(item)
                self._items.append((view, item))
        self.view.opts["center"] = center
        self.view.setCameraPosition(distance=extent * 2.4, elevation=18, azimuth=-90)
        self.side.opts["center"] = center
        # From the side: display Y is depth, display Z is up. Narrow field of view.
        self.side.opts["fov"] = 16
        self.side.setCameraPosition(distance=extent * 2.8, elevation=0, azimuth=0)


def _gl_color(part, highlighted):
    from .app import part_color

    hex_color = "#9e9e9e" if part.status == "excluded" else part_color(part.color)
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    if highlighted:
        rgb = [min(c * 1.35, 1.0) for c in rgb]
    return (*rgb, 1.0)
