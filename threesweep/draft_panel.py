"""The list of parts in a draft: color, shape and status, plus the actions."""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import QDockWidget, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from .draft import part_caption


class DraftPanel(QDockWidget):
    def __init__(self, window):
        super().__init__("Draft", window)
        self.win = window
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._row_changed)

        self.accept_all_btn = QPushButton("Accept all")
        self.accept_all_btn.setToolTip("Add every part that has a sweep. One undo removes them all.")
        self.accept_all_btn.clicked.connect(window.accept_draft)
        self.accept_btn = QPushButton("Accept part")
        self.accept_btn.setToolTip("Add only the selected part.")
        self.accept_btn.clicked.connect(window.accept_draft_part)
        self.exclude_btn = QPushButton("Exclude")
        self.exclude_btn.setToolTip("Leave the selected part out of Accept all.")
        self.exclude_btn.clicked.connect(window.exclude_draft_part)
        self.discard_btn = QPushButton("Discard draft")
        self.discard_btn.clicked.connect(window.discard_draft)

        row = QHBoxLayout()
        row.addWidget(self.accept_all_btn)
        row.addWidget(self.accept_btn)
        buttons = QHBoxLayout()
        buttons.addWidget(self.exclude_btn)
        buttons.addWidget(self.discard_btn)
        layout = QVBoxLayout()
        layout.addWidget(self.list, 1)
        layout.addLayout(row)
        layout.addLayout(buttons)
        body = QWidget()
        body.setLayout(layout)
        self.setWidget(body)

    def refresh(self):
        draft = self.win.draft
        self.list.blockSignals(True)
        row = self.list.currentRow()
        self.list.clear()
        if draft is not None:
            from .app import part_color

            for i, part in enumerate(draft.parts):
                item = QListWidgetItem(part_caption(part, i + 1))
                item.setIcon(_swatch(part_color(part.color) if part.status != "excluded" else "#9e9e9e"))
                self.list.addItem(item)
            if self.list.count():
                self.list.setCurrentRow(min(max(row, 0), self.list.count() - 1))
        self.list.blockSignals(False)
        ready = draft is not None and any(p.fitted for p in draft.parts)
        self.accept_all_btn.setEnabled(ready)
        self.accept_btn.setEnabled(ready and self.list.currentRow() >= 0)

    def set_current(self, index):
        if index is None or index < 0 or index >= self.list.count():
            return
        if self.list.currentRow() == index:
            return
        self.list.blockSignals(True)
        self.list.setCurrentRow(index)
        self.list.blockSignals(False)

    def _row_changed(self, row):
        self.win.highlight_draft(row if row >= 0 else None)


def _swatch(hex_color):
    pix = QPixmap(14, 14)
    pix.fill(QColor(hex_color))
    return QIcon(pix)
