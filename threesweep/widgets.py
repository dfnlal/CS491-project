"""Building blocks of the windows: side panel sections, tool buttons, the list
of steps above the photo, the start page and the list of parts.
"""

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QEvent, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .theme import icon, pixmap, swatch


def note(text=""):
    """A quiet line of explanation."""
    label = QLabel(text)
    label.setObjectName("note")
    label.setWordWrap(True)
    return label


def key_line(*pairs):
    """(key, what it does) pairs for the line at the bottom of the window."""
    gap = "&nbsp;" * 6
    return gap.join(f'<span style="color:{theme.TEXT}">{key}</span>&nbsp; {what}' for key, what in pairs)


def restyle(widget, **properties):
    """Set properties that the style sheet looks at."""
    for name, value in properties.items():
        widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def leave_keys_to_the_photo(widget):
    """Only number fields take the keyboard; every other key is a shortcut."""
    for child in (widget, *widget.findChildren(QWidget)):
        if not isinstance(child, QAbstractSpinBox) and not isinstance(child.parentWidget(), QAbstractSpinBox):
            child.setFocusPolicy(Qt.FocusPolicy.NoFocus)


class PinchZoom:
    """Two fingers on a trackpad, for widgets with zoom_at(position, factor)."""

    def event(self, event):
        if event.type() == QEvent.Type.NativeGesture \
                and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_at(event.position(), float(np.clip(1 + event.value(), 0.5, 2.0)))
            return True
        return super().event(event)


def draw_key(painter, right, middle, key, font, color, border):
    """The name of a key in a small frame, ending at x = right. Returns where it begins."""
    font.setPointSizeF(font.pointSizeF() * 0.85)
    width = max(QFontMetrics(font).horizontalAdvance(key) + 10, 20)
    frame = QRectF(right - width, middle - 9, width, 18)
    painter.setPen(QColor(border))
    painter.drawRoundedRect(frame, 4, 4)
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(frame, Qt.AlignmentFlag.AlignCenter, key)
    return right - width


class Message(QLabel):
    """Takes no room while it has nothing to say."""

    def __init__(self):
        super().__init__()
        self.setObjectName("note")
        self.setWordWrap(True)
        self.hide()

    def setText(self, text):
        QLabel.setText(self, text.strip())
        self.setVisible(bool(text.strip()))


def hide_while_empty(label):
    """Lets a plain label behave like a Message."""
    label.setObjectName("note")
    label.setWordWrap(True)
    label.hide()
    label.setText = lambda text: Message.setText(label, text)


class Check(QCheckBox):
    """A check box with its key on the right. held: lit while its key is down."""

    def __init__(self, text, key="", tip=""):
        super().__init__(text)
        self.key, self.held = key, False
        self.setToolTip(tip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def set_held(self, on):
        self.held = on
        self.update()

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 80, 26)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, middle = self.isChecked() or self.held, self.height() / 2
        box = QPainterPath()
        box.addRoundedRect(QRectF(1.5, middle - 8.5, 17, 17), 4.5, 4.5)
        fill = (theme.SELECTED if self.held else theme.ACCENT) if on else theme.HOVER if self.underMouse() else theme.RAISED
        painter.fillPath(box, QColor(fill if self.isEnabled() else theme.RAISED))
        if not on or not self.isEnabled():
            painter.setPen(QColor(theme.FAINT if self.isEnabled() else theme.LINE))
            painter.drawPath(box)
        if on:
            mark = "#202226" if self.held else "#ffffff" if self.isEnabled() else theme.FAINT
            painter.drawPixmap(2, round(middle - 8), pixmap("check", mark, 16))
        painter.setPen(QColor(theme.TEXT if self.isEnabled() else theme.FAINT))
        painter.drawText(QRectF(28, 0, self.width() - 28, self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
        if self.key:
            draw_key(painter, self.width() - 10, middle, self.key, self.font(), theme.MUTED, theme.LINE)


class Caption(QWidget):
    """The name of the choice below it, and the key that changes it."""

    def __init__(self, text, key):
        super().__init__()
        self.text, self.key = text, key
        self.setFixedHeight(24)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(theme.MUTED))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter, self.text)
        draw_key(painter, self.width() - 10, self.height() / 2, self.key, self.font(), theme.MUTED, theme.LINE)


class ToolRow(QAbstractButton):
    """A full-width button: icon, name and, on the right, its key."""

    def __init__(self, name, text, key="", tip=""):
        super().__init__()
        self.name, self.key = name, key
        self.setText(text)
        self.setToolTip(tip)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 80, 34)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, over = self.isChecked(), self.underMouse() and self.isEnabled()
        if on or over:
            shape = QPainterPath()
            shape.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 1.5, -0.5, -1.5), 7, 7)
            painter.fillPath(shape, QColor(theme.ACCENT if on else theme.RAISED))
        color = "#ffffff" if on else theme.TEXT if self.isEnabled() else theme.FAINT
        middle = self.height() / 2
        painter.drawPixmap(9, round(middle - 10), pixmap(self.name, color))
        right = self.width() - 10
        if self.key:
            right = draw_key(painter, right, middle, self.key, self.font(), "#ffffff" if on else theme.MUTED,
                             "#a9c8ff" if on else theme.LINE) - 6
        painter.setFont(self.font())
        painter.setPen(QColor(color))
        painter.drawText(QRectF(38, 0, right - 38, self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())


class Choice(QWidget):
    """One of several buttons is on. Asked and set like a combo box."""

    currentIndexChanged = pyqtSignal(int)

    def __init__(self, buttons, layout):
        super().__init__()
        self.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        self.group = QButtonGroup(self)
        for i, button in enumerate(buttons):
            button.setCheckable(True)
            self.group.addButton(button, i)
            layout.addWidget(button)
        self.group.button(0).setChecked(True)
        self._current = 0
        self.group.idToggled.connect(self._toggled)

    def _toggled(self, i, on):
        if on and i != self._current:
            self._current = i
            self.currentIndexChanged.emit(i)

    def currentIndex(self):
        return self._current

    def setCurrentIndex(self, i):
        self.group.button(i).setChecked(True)

    def count(self):
        return len(self.group.buttons())


def tool_list(rows):
    """rows: (icon, text, key, tooltip)"""
    layout = QVBoxLayout()
    layout.setSpacing(1)
    return Choice([ToolRow(*row) for row in rows], layout)


def segments(texts, tips=()):
    layout = QHBoxLayout()
    layout.setSpacing(0)
    buttons = []
    for i, text in enumerate(texts):
        button = QPushButton(text)
        button.setObjectName("segment")
        button.setProperty("place", "first" if i == 0 else "last" if i == len(texts) - 1 else "middle")
        button.setToolTip(tips[i] if i < len(tips) else "")
        buttons.append(button)
    return Choice(buttons, layout)


class ActionButton(QToolButton):
    """A button for an action; it is only there while the action is of use."""

    def __init__(self, action, name=None, only_when_enabled=False):
        super().__init__()
        self.only_when_enabled = only_when_enabled
        if name:
            action.setIcon(icon(name))
        self.setDefaultAction(action)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon if not action.icon().isNull()
                                else Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        action.changed.connect(self.follow)
        self.follow()

    def follow(self):
        action = self.defaultAction()
        self.setVisible(action.isVisible() and (action.isEnabled() or not self.only_when_enabled))


class Section(QFrame):
    """A titled group in a side panel. Takes widgets and actions, like a tool bar."""

    def __init__(self, title, folded=None):
        """folded: True or False for a section that can be folded, None for one that cannot."""
        super().__init__()
        self.setObjectName("section")
        self.title = title
        self.heading = QToolButton() if folded is not None else QLabel()
        self.heading.setObjectName("heading")
        self.body = QWidget()
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(6)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 11, 12, 12)
        outer.setSpacing(8)
        outer.addWidget(self.heading)
        outer.addWidget(self.body)
        if folded is not None:
            self.heading.setCursor(Qt.CursorShape.PointingHandCursor)
            self.heading.clicked.connect(lambda: self.fold(not self.folded()))
        self.can_fold = folded is not None
        self.fold(bool(folded))

    def folded(self):
        return self.body.isHidden()

    def fold(self, on):
        self.body.setVisible(not on)
        self.set_title(self.title)

    def set_title(self, title, target=False):
        self.title = title
        self.heading.setText(f"{'▸' if self.folded() else '▾'}  {title}" if self.can_fold else title)
        restyle(self.heading, target=target)

    def addWidget(self, widget, stretch=0):
        self.box.addWidget(widget, stretch)
        return widget

    def addLayout(self, layout):
        self.box.addLayout(layout)

    def row(self, *widgets):
        line = QHBoxLayout()
        line.setSpacing(6)
        for widget in widgets:
            line.addWidget(widget)
        self.box.addLayout(line)

    def addAction(self, action, name=None, only_when_enabled=False):
        button = ActionButton(action, name, only_when_enabled)
        self.box.addWidget(button)
        return button

    def addActions(self, actions):
        """Buttons that are only shown while they can be used."""
        for action in actions:
            self.addAction(action, only_when_enabled=True)


class NumberField(QDoubleSpinBox):
    """A click selects the whole number, ready to type another."""

    def focusInEvent(self, event):
        super().focusInEvent(event)
        QTimer.singleShot(0, self.selectAll)


class Column(QScrollArea):
    """A side panel: sections under each other, scrolled when the window is low."""

    def __init__(self, sections, width, name):
        super().__init__()
        self.setObjectName("column")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedWidth(width)
        body = QWidget()
        self.box = QVBoxLayout(body)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(0)
        for section in sections:
            self.add(section)
        self.setWidget(body)
        self.setProperty("side", name)

    def add(self, section, stretch=0, at=-1):
        self.box.insertWidget(at, section, stretch)
        for kind in (QSlider, QComboBox, QAbstractSpinBox):
            for child in section.findChildren(kind):
                child.installEventFilter(self)

    def eventFilter(self, watched, event):
        """The wheel scrolls the panel; it does not change a setting that happens to pass under the mouse."""
        if event.type() == QEvent.Type.Wheel and not watched.hasFocus():
            event.ignore()
            return True
        return super().eventFilter(watched, event)


class StepStrip(QFrame):
    """Above the photo: the steps of the chosen tool, the current one lit, and what to do now."""

    def __init__(self):
        super().__init__()
        self.setObjectName("strip")
        self.setMinimumHeight(50)
        self.steps, self.current = (), 0
        self.figures = QWidget()
        self.figures.paintEvent = self._paint_steps
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.line = QHBoxLayout(self)
        self.line.setContentsMargins(12, 6, 10, 6)
        self.line.setSpacing(12)
        self.line.addWidget(self.figures)
        self.line.addWidget(self.text, 1)

    def add_action(self, action, name):
        button = ActionButton(action, name, only_when_enabled=True)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.line.addWidget(button)

    def show_steps(self, steps, current, text):
        """steps: (icon, name) of each"""
        self.steps, self.current = tuple(steps), current
        self.figures.setFixedSize(self._width(), 38)
        self.figures.setVisible(bool(steps))
        self.figures.update()
        self.text.setText(text)

    def show_text(self, text):
        self.show_steps((), 0, text)

    def _places(self):
        x, out = 0, []
        for _, name in self.steps:
            width = 36 + self.fontMetrics().horizontalAdvance(name) + 12
            out.append((x, width))
            x += width + 4
        return out

    def _width(self):
        places = self._places()
        return sum(places[-1]) if places else 0

    def _paint_steps(self, event):
        painter = QPainter(self.figures)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, ((x, width), (name, text)) in enumerate(zip(self._places(), self.steps)):
            now = i == self.current
            if now:
                shape = QPainterPath()
                shape.addRoundedRect(QRectF(x, 2, width, 34), 7, 7)
                painter.fillPath(shape, QColor(theme.HOVER))
            painter.setOpacity(1.0 if now else 0.55)
            painter.drawPixmap(x + 8, 9, pixmap(name))
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(QRectF(x + 34, 2, width, 34), Qt.AlignmentFlag.AlignVCenter, text)
        painter.end()


class HoldBar(QWidget):
    """Fills while a key is held down; when it is full, something is deleted."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.text, self.part = "", 0.0
        self.hide()

    def show_part(self, text, part):
        self.text, self.part = text, part
        width = self.fontMetrics().horizontalAdvance(text) + 48
        area = self.parentWidget().rect()
        self.setGeometry((area.width() - width) // 2, area.height() - 110, width, 46)
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(self.rect()), 10, 10)
        painter.setClipPath(shape)
        painter.fillRect(self.rect(), QColor(20, 21, 24, 235))
        painter.fillRect(QRectF(0, 0, self.width() * self.part, self.height()), QColor(211, 47, 47, 210))
        painter.setPen(QColor("#ffffff"))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text)


class StartPage(QWidget):
    """What the window shows before a photo is open."""

    def __init__(self, open_photo, open_project, open_path, recent):
        super().__init__()
        self.open_path, self.recent = open_path, recent
        title = QLabel("Make a 3D model from a photo")
        font = title.font()
        font.setPointSizeF(font.pointSizeF() * 1.7)
        font.setBold(True)
        title.setFont(font)
        text = note("Open a photo, then draw each part with three strokes: its width, its depth and its length. "
                    "You can also drop a photo or a project on this window.")
        photo, project = QPushButton(icon("photo", "#ffffff"), "  Open photo..."), QPushButton(icon("folder"), "  Open project...")
        photo.setObjectName("primary")
        photo.clicked.connect(lambda: open_photo())
        project.clicked.connect(lambda: open_project())
        buttons = QHBoxLayout()
        buttons.addWidget(photo)
        buttons.addWidget(project)
        buttons.addStretch(1)
        self.recent_title = note("Recent")
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(0)
        card = QWidget()
        card.setFixedWidth(460)
        box = QVBoxLayout(card)
        box.setSpacing(12)
        for item in (title, text):
            box.addWidget(item)
        box.addLayout(buttons)
        box.addSpacing(10)
        box.addWidget(self.recent_title)
        box.addLayout(self.recent_box)
        outer = QHBoxLayout(self)
        outer.addWidget(card, 0, Qt.AlignmentFlag.AlignCenter)
        self.refresh()

    def refresh(self):
        while self.recent_box.count():
            self.recent_box.takeAt(0).widget().deleteLater()
        paths = self.recent()
        self.recent_title.setVisible(bool(paths))
        for path in paths:
            path = Path(path)
            button = QPushButton(icon("folder" if path.suffix.lower() == ".json" else "photo", theme.ACCENT),
                                 f"  {path.name}   ({path.parent.name})")
            button.setObjectName("link")
            button.setToolTip(str(path))
            button.clicked.connect(lambda _, p=str(path): self.open_path(p))
            self.recent_box.addWidget(button)


class PartsList(Section):
    """All parts of the model. The chosen one is also marked on the photo and in 3D."""

    chosen = pyqtSignal(object)  # index or None
    delete = pyqtSignal()

    def __init__(self):
        super().__init__("Parts")
        self.list = QListWidget()
        self.list.setIconSize(QSize(16, 16))
        self.list.itemPressed.connect(self._pressed)
        self.empty = note("No parts yet. Choose a shape on the left and draw it on the photo.")
        self.delete_button = QPushButton(icon("trash"), " Delete part")
        self.delete_button.clicked.connect(lambda: self.delete.emit())
        self.addWidget(self.empty)
        self.addWidget(self.list)
        self.addWidget(self.delete_button)
        self._chosen = None

    def show_parts(self, names, colors, chosen):
        self._chosen = chosen
        self.set_title(f"Parts ({len(names)})" if names else "Parts")
        self.list.clear()
        for name, color in zip(names, colors):
            self.list.addItem(QListWidgetItem(swatch(color), name))
        if chosen is not None:
            self.list.setCurrentRow(chosen)
        self.empty.setVisible(not names)
        self.list.setVisible(bool(names))
        row = self.list.sizeHintForRow(0) if names else 0
        self.list.setFixedHeight(min(max(len(names), 1), 8) * max(row, 24) + 4)
        self.delete_button.setVisible(bool(names))
        self.delete_button.setEnabled(chosen is not None)

    def _pressed(self, item):
        row = self.list.row(item)
        self.chosen.emit(None if row == self._chosen else row)
