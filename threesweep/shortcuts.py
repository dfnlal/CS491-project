"""Keyboard shortcuts of the main window: keys that act at once, keys that act
while they are held down (Shift, Space, Backspace), and the list of all of them.

Shortcuts with Ctrl (Cmd on a Mac) belong to the menus, see app.py.
"""

import sys

from PyQt6.QtCore import QElapsedTimer, QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QDialog, QGridLayout, QLabel, QVBoxLayout

from . import theme
from .widgets import HoldBar, note

HOLD = 1000  # ms that Backspace is held down to delete everything
SHOW_AFTER = 250  # ms after which the bar appears, so that a tap does not flash

SHORTCUTS = (
    ("Draw", (
        ("1 - 5", "Choose the shape"),
        ("Shift", "Hold: straight axis while sweeping; level or diagonal first line"),
        ("S", "Size along the axis: free, constant, linear"),
        ("X", "Flip depth"),
        ("C", "Flat curves on or off"),
        ("E", "Show the edges that parts snap to"),
        ("Enter", "Finish an outline, or accept a suggestion"),
        ("Esc", "Cancel what is being drawn; then: choose no part"),
    )),
    ("Take back", (
        ("Backspace", "Remove the last point or stroke; if there is none, the chosen part or the last one"),
        ("Backspace", "Hold for 1 second: delete all parts"),
        ("Delete", "Delete the chosen part"),
        ("Ctrl+Z", "Undo"),
        ("Ctrl+Shift+Z", "Redo"),
    )),
    ("Choose and look", (
        ("Click", "On a part, in the photo or in 3D: choose it"),
        ("Up / Down", "Choose the previous or next part"),
        ("Space", "Hold and drag: move the photo (or drag with the right button)"),
        ("+ / -", "Zoom (also the wheel, or two fingers on a trackpad)"),
        ("F", "Fit the photo in the window"),
    )),
    ("Window", (
        ("Ctrl+1", "One photo"),
        ("Ctrl+2", "Several photos; 1 - 5 then choose the step"),
        ("Ctrl+3", "Show or hide 3D next to the photo"),
        ("Ctrl+4", "3D in the full width"),
        ("Ctrl+O", "Open a photo"),
        ("Ctrl+S", "Save the project"),
        ("Ctrl+E", "Export the model"),
        ("?", "This list"),
    )),
)


def key_name(key):
    """As it is written on this computer's keyboard."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText) if key.startswith("Ctrl+") else key


class Keys(QObject):
    """Takes the keys that the photo, or a number field, did not use.

    The page that is open answers step_back(), cancel() (drop what is being
    drawn: True if there was something), zoom_by(factor) and pick_tool(number).
    step_back removes the last point and says what it belonged to: "drawing"
    (not a part yet), "other", or "" when there was none and a part may go.
    """

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.shift = self.space = False
        self.bar = HoldBar(window)
        self.timer, self.clock = QTimer(self), QElapsedTimer()
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._holding)
        window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.WindowDeactivate, QEvent.Type.Hide):  # the release goes to another window
            self.stop_holding()
            self.space = False
            self.set_shift(False)
        return False

    def press(self, event):
        """True if the key was used."""
        key = event.key()
        if key == Qt.Key.Key_Shift:
            self.set_shift(True)
        elif event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
                                  | Qt.KeyboardModifier.MetaModifier):
            return False
        elif key == Qt.Key.Key_Backspace:
            if not event.isAutoRepeat():
                self.start_holding()
        elif key == Qt.Key.Key_Space:
            self.space = True
            self.win.show_move_cursor(True)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            self.win.page().zoom_by(1 / 1.25 if key == Qt.Key.Key_Minus else 1.25)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.win.select_next(-1 if key == Qt.Key.Key_Up else 1)
        elif event.isAutoRepeat():
            return False
        elif key == Qt.Key.Key_Delete:
            self.win.delete_selected()
        elif key == Qt.Key.Key_Escape:
            if not self.win.page().cancel():
                self.win.select_part(None)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(QApplication.focusWidget(), QAbstractSpinBox):
            self.win.focus_page()
        elif Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
            return self.win.page().pick_tool(key - Qt.Key.Key_1)
        elif event.text() == "?":
            self.win.show_shortcuts()
        else:
            return self.win.option_key(event.text().upper())
        return True

    def release(self, event):
        if event.isAutoRepeat():
            return False
        key = event.key()
        if key == Qt.Key.Key_Shift:
            self.set_shift(False)
        elif key == Qt.Key.Key_Backspace:
            self.stop_holding()
        elif key == Qt.Key.Key_Space:
            self.space = False
            self.win.show_move_cursor(False)
        else:
            return False
        return True

    def set_shift(self, on):
        if on != self.shift:
            self.shift = on
            self.win.shift_changed(on)

    # --- Backspace ---------------------------------------------------------

    def start_holding(self):
        """The last point or part goes at once; holding the key on deletes everything."""
        taken = self.win.page().step_back()
        self.drawing = taken == "drawing"
        self.removed = 0 if taken else self.win.delete_last()
        if self.drawing or self.win.model.specs:
            self.clock.start()
            self.timer.start()

    def stop_holding(self):
        self.timer.stop()
        self.bar.hide()

    def _holding(self):
        elapsed = self.clock.elapsed()
        n = len(self.win.model.specs)
        if elapsed >= HOLD:
            self.stop_holding()
            if self.drawing:
                self.win.page().cancel()
            else:
                self.win.delete_all(self.removed)
        elif elapsed >= SHOW_AFTER:
            self.bar.show_part("Keep holding to cancel the drawing" if self.drawing else
                               f"Keep holding to delete {'all ' if n + self.removed > 1 else ''}"
                               f"{n + self.removed} part{'s' if n + self.removed != 1 else ''}", elapsed / HOLD)


class ShortcutsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        grid = QGridLayout()
        grid.setHorizontalSpacing(34)
        grid.setVerticalSpacing(20)
        for i, (title, rows) in enumerate(SHORTCUTS):
            block = QGridLayout()
            block.setHorizontalSpacing(12)
            block.setVerticalSpacing(8)
            heading = QLabel(title)
            font = heading.font()
            font.setBold(True)
            heading.setFont(font)
            block.addWidget(heading, 0, 0, 1, 2)
            for r, (key, what) in enumerate(rows, start=1):
                cap = QLabel(key_name(key))
                cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cap.setStyleSheet(f"background: {theme.RAISED}; border: 1px solid {theme.LINE}; border-radius: 5px; padding: 3px 8px;")
                text = note(what)
                text.setFixedWidth(270)
                block.addWidget(cap, r, 0, Qt.AlignmentFlag.AlignTop)
                block.addWidget(text, r, 1)
            block.setRowStretch(len(rows) + 1, 1)
            grid.addLayout(block, i // 2, i % 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.addLayout(grid)
        if sys.platform == "darwin":
            layout.addSpacing(8)
            layout.addWidget(note("On a Mac keyboard, Backspace is the key marked \"delete\" or ⌫. Delete is Fn + ⌫."))
