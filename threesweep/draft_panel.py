"""The list of parts in a draft: color, shape and status, plus the correction tools."""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .draft import part_caption


class DraftPanel(QDockWidget):
    def __init__(self, window):
        super().__init__("Draft", window)
        self.win = window
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._row_changed)

        self.kind_box = QComboBox()
        self.kind_box.addItems(["Auto", "Round", "Box"])
        self.axis_box = QComboBox()
        self.axis_box.addItems(["Auto", "Straight"])
        self.size_box = QComboBox()
        self.size_box.addItems(["Auto", "Free", "Constant", "Linear"])
        for box in (self.kind_box, self.axis_box, self.size_box):
            box.currentIndexChanged.connect(self._override_changed)
        form = QFormLayout()
        form.addRow("Shape", self.kind_box)
        form.addRow("Axis", self.axis_box)
        form.addRow("Size", self.size_box)
        self.alt_label = QLabel("")
        self.alt_label.setWordWrap(True)
        self.alt_label.setStyleSheet("color: #888;")

        self.split_btn = QPushButton("Split")
        self.split_btn.setCheckable(True)
        self.split_btn.setToolTip("Draw a line across the selected part to cut it in two.")
        self.split_btn.toggled.connect(lambda on: window.set_draft_tool("split" if on else "select"))
        self.add_btn = QPushButton("Brush +")
        self.add_btn.setCheckable(True)
        self.add_btn.setToolTip("Paint more of the photo into the selected part.")
        self.add_btn.toggled.connect(lambda on: window.set_draft_tool("brush_add" if on else "select"))
        self.erase_btn = QPushButton("Brush -")
        self.erase_btn.setCheckable(True)
        self.erase_btn.setToolTip("Erase part of the selected region's mask.")
        self.erase_btn.toggled.connect(lambda on: window.set_draft_tool("brush_erase" if on else "select"))
        self.pick_btn = QPushButton("Add part")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip("Click a missed part. The selection model finds its region.")
        self.pick_btn.toggled.connect(lambda on: window.set_draft_tool("add_part" if on else "select"))
        self.merge_btn = QPushButton("Merge")
        self.merge_btn.setToolTip("Merge the selected part with the part it touches most.")
        self.merge_btn.clicked.connect(window.merge_draft_part)

        self.accept_all_btn = QPushButton("Accept all")
        self.accept_all_btn.setToolTip("Add every part that has a sweep. One undo removes them all.")
        self.accept_all_btn.clicked.connect(window.accept_draft)
        self.accept_btn = QPushButton("Accept part")
        self.accept_btn.setToolTip("Add only the selected part.")
        self.accept_btn.clicked.connect(window.accept_draft_part)
        self.lock_btn = QPushButton("Lock")
        self.lock_btn.setToolTip("Keep the selected part fixed while the parts attached to it are edited.")
        self.lock_btn.clicked.connect(window.toggle_draft_lock)
        self.exclude_btn = QPushButton("Exclude")
        self.exclude_btn.setToolTip("Leave the selected part out of Accept all.")
        self.exclude_btn.clicked.connect(window.exclude_draft_part)
        self.discard_btn = QPushButton("Discard draft")
        self.discard_btn.clicked.connect(window.discard_draft)

        tools = QHBoxLayout()
        for btn in (self.split_btn, self.add_btn, self.erase_btn):
            tools.addWidget(btn)
        tools2 = QHBoxLayout()
        tools2.addWidget(self.pick_btn)
        tools2.addWidget(self.merge_btn)
        row = QHBoxLayout()
        row.addWidget(self.accept_all_btn)
        row.addWidget(self.accept_btn)
        buttons = QHBoxLayout()
        buttons.addWidget(self.lock_btn)
        buttons.addWidget(self.exclude_btn)
        buttons.addWidget(self.discard_btn)
        layout = QVBoxLayout()
        layout.addWidget(self.list, 1)
        layout.addLayout(form)
        layout.addWidget(self.alt_label)
        layout.addLayout(tools)
        layout.addLayout(tools2)
        layout.addLayout(row)
        layout.addLayout(buttons)
        body = QWidget()
        body.setLayout(layout)
        self.setWidget(body)
        self.setMinimumWidth(260)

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
        row = self.list.currentRow()
        if row >= 0 and self.win.draft_highlight != row:
            self.win.highlight_draft(row)
        self._sync_overrides()
        blocked = draft is None or draft.blocks_accept()
        ready = draft is not None and any(p.fitted for p in draft.parts)
        self.accept_all_btn.setEnabled(ready and not blocked)
        self.accept_btn.setEnabled(ready and self.list.currentRow() >= 0)
        part = self._selected()
        self.lock_btn.setText("Unlock" if part is not None and part.locked else "Lock")

    def set_current(self, index):
        if index is None or index < 0 or index >= self.list.count():
            return
        if self.list.currentRow() == index:
            return
        self.list.blockSignals(True)
        self.list.setCurrentRow(index)
        self.list.blockSignals(False)
        self._sync_overrides()

    def set_tool(self, tool):
        for btn, name in (
            (self.split_btn, "split"),
            (self.add_btn, "brush_add"),
            (self.erase_btn, "brush_erase"),
            (self.pick_btn, "add_part"),
        ):
            btn.blockSignals(True)
            btn.setChecked(tool == name)
            btn.blockSignals(False)

    def _row_changed(self, row):
        self.win.highlight_draft(row if row >= 0 else None)
        self._sync_overrides()

    def _selected(self):
        draft = self.win.draft
        row = self.list.currentRow()
        if draft is None or row < 0 or row >= len(draft.parts):
            return None
        return draft.parts[row]

    def _sync_overrides(self):
        part = self._selected()
        for box in (self.kind_box, self.axis_box, self.size_box):
            box.blockSignals(True)
        if part is None:
            self.alt_label.setText("")
        else:
            self.kind_box.setCurrentIndex({"auto": 0, "circle": 1, "rect": 2}[part.kind_override])
            self.axis_box.setCurrentIndex(0 if part.axis_override == "auto" else 1)
            self.size_box.setCurrentIndex({"auto": 0, "free": 1, "constant": 2, "linear": 3}[part.size_override])
            alt = self.win.draft.alternative(part) if self.win.draft else None
            self.alt_label.setText("" if alt is None else f"Alternative: {alt.label()}")
        for box in (self.kind_box, self.axis_box, self.size_box):
            box.blockSignals(False)

    def _override_changed(self, _index):
        part = self._selected()
        if part is None:
            return
        kind = ("auto", "circle", "rect")[self.kind_box.currentIndex()]
        axis = ("auto", "straight")[self.axis_box.currentIndex()]
        size = ("auto", "free", "constant", "linear")[self.size_box.currentIndex()]
        self.win.override_draft_part(part.id, kind, axis, size)


def _swatch(hex_color):
    pix = QPixmap(14, 14)
    pix.fill(QColor(hex_color))
    return QIcon(pix)
