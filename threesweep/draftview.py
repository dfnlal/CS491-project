"""3D preview of a draft: one flat color per part, and a fixed side view.

The side view looks along the photo's left-right axis with a narrow field
of view, so a part that floats or leans in depth is obvious. It does not
orbit. The existing View3D editor is unchanged and still edits accepted parts.
"""

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QVector3D, QVector4D
from PyQt6.QtWidgets import QDockWidget, QHBoxLayout, QSizePolicy, QWidget

import pyqtgraph.opengl as gl

from .mesh import primitive_mesh
from .model import upright_rotation
from .view3d import to_display


class _SideView(gl.GLViewWidget):
    """Side view: the camera stays put, and a drag moves a handle end in depth."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def mousePressEvent(self, event):
        self.owner.side_press(event)

    def mouseMoveEvent(self, event):
        self.owner.side_move(event)

    def mouseReleaseEvent(self, event):
        self.owner.side_release(event)

    def wheelEvent(self, event):
        event.ignore()


class DraftView(QDockWidget):
    def __init__(self, window):
        super().__init__("Draft 3D", window)
        self.win = window
        self.highlight = None
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor("#1e1e1e")
        self.side = _SideView(self)
        self.side.setBackgroundColor("#1e1e1e")
        self._origin = np.zeros(3)
        self._rot = np.eye(3)
        self._ends = []  # (part id, end index 0 or 1, display point)
        self._depth_drag = None  # (part id, last mouse x)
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
        self._ends = []
        draft = self.win.draft
        if draft is None:
            return
        results, ids = draft.preview_results()
        if not results:
            return
        rot = upright_rotation(results)
        self._rot = rot
        by_id = {p.id: p for p in draft.parts}
        meshes = []
        for result, part_id in zip(results, ids):
            verts, faces = primitive_mesh(result)
            meshes.append((by_id[part_id], verts @ rot.T, faces))
        allv = np.concatenate([v for _, v, _ in meshes])
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        self._origin = origin
        extent = max(float((hi - lo).max()), 1.0)
        center = QVector3D(0, 0, extent * 0.35)
        for (part, verts, faces), result in zip(meshes, results):
            shown = to_display(verts, origin)
            for end_index, end in enumerate((result.centers[0], result.centers[-1])):
                placed = rot @ end
                self._ends.append((part.id, end_index, to_display(placed[None, :], origin)[0]))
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

    def _screen(self, display_point):
        view = self.side
        matrix = view.projectionMatrix() * view.viewMatrix()
        clip = matrix.map(QVector4D(float(display_point[0]), float(display_point[1]), float(display_point[2]), 1.0))
        if abs(clip.w()) < 1e-8:
            return None
        x = (clip.x() / clip.w() + 1.0) * 0.5 * view.width()
        y = (1.0 - clip.y() / clip.w()) * 0.5 * view.height()
        return np.array([x, y])

    def side_press(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.win.draft is None:
            return
        click = np.array([event.position().x(), event.position().y()])
        best, best_end, best_d = None, 0, 14.0
        for part_id, end_index, point in self._ends:
            screen = self._screen(point)
            if screen is None:
                continue
            dist = float(np.linalg.norm(screen - click))
            if dist < best_d:
                best, best_end, best_d = part_id, end_index, dist
        if best is None:
            return
        part = self.win.draft.part(best)
        if part is None or part.locked:
            return
        self.win.highlight_draft(self.win.draft.index_of(best))
        self._depth_drag = (best, best_end, float(event.position().x()))

    def side_move(self, event):
        if self._depth_drag is None:
            return
        part_id, end_index, last_x = self._depth_drag
        x = float(event.position().x())
        # One screen pixel is about this many depth units at the current zoom.
        span = max(self.side.width(), 1)
        depth_per_px = (2.0 * self.side.opts["distance"] * np.tan(np.radians(self.side.opts["fov"] / 2))) / span
        self.win.nudge_draft_end_depth(part_id, end_index, (x - last_x) * depth_per_px)
        self._depth_drag = (part_id, end_index, x)

    def side_release(self, event):
        self._depth_drag = None


def _gl_color(part, highlighted):
    from .app import part_color

    hex_color = "#9e9e9e" if part.status == "excluded" else part_color(part.color)
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    if highlighted:
        rgb = [min(c * 1.35, 1.0) for c in rgb]
    return (*rgb, 1.0)
