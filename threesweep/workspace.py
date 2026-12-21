"""How the main window is divided: tools on the left, photo in the middle with
the 3D model next to it when wanted, parts on the right.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QSplitter, QStackedWidget, QVBoxLayout, QWidget

ONE, SEVERAL = range(2)  # photos
HIDDEN, BESIDE, FULL = range(3)  # the 3D view


class Workspace(QWidget):
    def __init__(self, strip, start, canvas, tools, parts):
        super().__init__()
        self.canvas, self.start = canvas, start
        self.photo = QStackedWidget()
        self.photo.addWidget(start)
        self.photo.addWidget(canvas)
        one = QWidget()
        box = QVBoxLayout(one)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(strip)
        box.addWidget(self.photo, 1)
        self.strip = strip
        self.pages, self.left, self.right = QStackedWidget(), QStackedWidget(), parts
        self.pages.addWidget(one)
        self.left.addWidget(tools)
        self.left.setFixedWidth(tools.width())
        self.middle = QSplitter(Qt.Orientation.Horizontal)
        self.middle.setHandleWidth(3)
        self.middle.setChildrenCollapsible(False)
        self.middle.addWidget(self.pages)
        self.solid = None
        self.solid_mode = HIDDEN
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(0)
        line.addWidget(self.left)
        line.addWidget(self.middle, 1)
        line.addWidget(self.right)
        self.photo_opened(False)

    def photo_opened(self, opened):
        """Tools are of no use before there is a photo."""
        self.photo.setCurrentWidget(self.canvas if opened else self.start)
        self.strip.setVisible(opened)
        self.right.setVisible(opened)
        self.left.setVisible(opened and self.solid_mode != FULL)

    def add_several(self, page, steps):
        self.pages.addWidget(page)
        self.left.addWidget(steps)

    def show_page(self, page):
        self.pages.setCurrentIndex(page)
        self.left.setCurrentIndex(page)

    def page(self):
        return self.pages.currentIndex()

    def set_solid(self, view):
        """The 3D view, made when it is first needed. None: it did not work."""
        if view is None and self.solid is not None:
            self.solid.setParent(None)
        self.solid = view
        if view is not None:
            self.middle.addWidget(view)
        else:
            self.show_solid(HIDDEN)

    def show_solid(self, mode):
        self.solid_mode = mode
        if self.solid is not None:
            self.solid.setVisible(mode != HIDDEN)
        self.pages.setVisible(mode != FULL)
        self.left.setVisible(mode != FULL and not self.right.isHidden())
        if mode == BESIDE:
            half = max(self.middle.width() // 2, 1)
            self.middle.setSizes([half, half])
