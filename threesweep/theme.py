"""Colors, style sheet and icons of the whole program, in one place.

One dark, neutral look on every system: the photo is the only colorful thing
in the window, next to the strokes drawn on it and one blue for what is active.
"""

from functools import lru_cache

from PyQt6.QtCore import QByteArray, Qt
from PyQt6.QtGui import QColor, QFontInfo, QIcon, QPainter, QPalette, QPixmap
from PyQt6.QtSvg import QSvgRenderer

BACK = "#17181b"  # behind the photos and the 3D model
WINDOW = "#202226"
RAISED = "#2c2f35"
HOVER = "#363a42"
LINE = "#383c44"
TEXT = "#e9ebee"
MUTED = "#a3a9b3"
FAINT = "#6f7681"
ACCENT = "#4c8dff"
WARNING = "#ffa726"
ERROR = "#ff8a65"
SELECTED = "#ffca28"
# the three strokes of a part, on the photo and in the list of steps
STROKES = ("#ff5252", "#69f0ae", "#448aff")

STYLE = f"""
QMainWindow, QDialog, QMessageBox {{ background: {WINDOW}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 5px; }}
QMenuBar, QStatusBar {{ background: {WINDOW}; color: {MUTED}; }}
QStatusBar {{ border-top: 1px solid {LINE}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ padding: 4px 8px; }}

#topbar {{ background: {WINDOW}; border: none; border-bottom: 1px solid {LINE}; padding: 5px 8px; spacing: 4px; }}
#topbar::separator {{ background: {LINE}; width: 1px; margin: 5px 6px; }}
#topbar QToolButton {{ color: {TEXT}; background: transparent; border: none; border-radius: 6px; padding: 6px 10px; }}
#topbar QToolButton:hover {{ background: {HOVER}; }}
#topbar QToolButton:checked {{ background: {RAISED}; color: {ACCENT}; }}
#topbar QToolButton:disabled {{ color: {FAINT}; }}
#topbar QToolButton#primary {{ background: {ACCENT}; color: white; font-weight: 600; }}
#topbar QToolButton#primary:hover {{ background: #6aa0ff; }}
#topbar QToolButton#primary:disabled {{ background: {RAISED}; color: {FAINT}; }}

#column {{ background: {WINDOW}; border: none; }}
#column > QWidget > QWidget {{ background: {WINDOW}; }}
#column[side="left"] {{ border-right: 1px solid {LINE}; }}
#column[side="right"] {{ border-left: 1px solid {LINE}; }}
#section {{ background: {WINDOW}; border: none; border-bottom: 1px solid {LINE}; }}
#heading, #section QToolButton#heading {{ color: {MUTED}; font-weight: 600; background: transparent; border: none; text-align: left; padding: 0; }}
#heading[target="true"], #section QToolButton#heading[target="true"] {{ color: {SELECTED}; }}
#note {{ color: {MUTED}; background: transparent; }}

#strip {{ background: {WINDOW}; border: none; border-bottom: 1px solid {LINE}; }}

QPushButton, #section QToolButton, #strip QToolButton, #bar QToolButton {{
  background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 10px; }}
QPushButton:hover, #section QToolButton:hover, #strip QToolButton:hover, #bar QToolButton:hover {{ background: {HOVER}; }}
QPushButton:disabled, #section QToolButton:disabled {{ color: {FAINT}; background: transparent; }}
QPushButton:default, QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:disabled {{ background: transparent; border-color: {LINE}; color: {FAINT}; }}
#section QToolButton:checked, #bar QToolButton:checked {{ border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton#link {{ background: transparent; border: none; color: {ACCENT}; text-align: left; padding: 4px 2px; }}
QPushButton#link:hover {{ color: #8ab4ff; }}

QPushButton#segment {{ border-radius: 0; border-right-width: 0; padding: 6px 4px; }}
QPushButton#segment[place="first"] {{ border-top-left-radius: 6px; border-bottom-left-radius: 6px; }}
QPushButton#segment[place="last"] {{ border-top-right-radius: 6px; border-bottom-right-radius: 6px; border-right-width: 1px; }}
QPushButton#segment:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: white; }}
QPushButton#segment:disabled {{ color: {FAINT}; background: transparent; }}
QPushButton#segment:checked:disabled {{ background: {HOVER}; border-color: {LINE}; }}

QListWidget {{ background: {WINDOW}; border: none; outline: none; }}
QListWidget::item {{ padding: 6px 6px; border-radius: 6px; }}
QListWidget::item:hover {{ background: {RAISED}; }}
QListWidget::item:selected {{ background: {HOVER}; color: {TEXT}; }}
QSplitter::handle {{ background: {LINE}; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {HOVER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
"""


def apply_theme(app):
    if app.property("themed"):
        return
    app.setProperty("themed", True)
    app.setStyle("Fusion")
    colors = app.palette()
    role = QPalette.ColorRole
    for r, color in (
        (role.Window, WINDOW), (role.Base, RAISED), (role.AlternateBase, WINDOW), (role.Button, RAISED),
        (role.WindowText, TEXT), (role.Text, TEXT), (role.ButtonText, TEXT), (role.BrightText, "#ffffff"),
        (role.ToolTipBase, RAISED), (role.ToolTipText, TEXT), (role.PlaceholderText, MUTED),
        (role.Highlight, ACCENT), (role.HighlightedText, "#ffffff"), (role.Link, ACCENT), (role.Accent, ACCENT),
        (role.Light, HOVER), (role.Midlight, HOVER), (role.Mid, LINE), (role.Dark, BACK), (role.Shadow, "#000000"),
    ):
        colors.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        colors.setColor(QPalette.ColorGroup.Disabled, r, QColor(FAINT))
    app.setPalette(colors)
    size = QFontInfo(app.font()).pixelSize()  # a Mac makes the text of some widgets smaller
    app.setStyleSheet(STYLE + f"QToolButton, QListWidget, QComboBox {{ font-size: {size}px; }}")


# --- icons -----------------------------------------------------------------

# Drawn on a 24 x 24 grid with lines only; "R", "G" and "B" are the stroke colors.
ICONS = {
    "photo": '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.6"/><path d="M4 18l5.5-5 3.5 3 3-2.5 4.5 4"/>',
    "photos": '<rect x="3.5" y="3.5" width="7" height="7" rx="1.2"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.2"/>'
              '<rect x="3.5" y="13.5" width="7" height="7" rx="1.2"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.2"/>',
    "folder": '<path d="M3 18V6.5A1.5 1.5 0 014.5 5H9l2 2.5h8.5A1.5 1.5 0 0121 9v9a1.5 1.5 0 01-1.5 1.5h-15A1.5 1.5 0 013 18z"/>',
    "save": '<path d="M5 4h11l4 4v11a1 1 0 01-1 1H5a1 1 0 01-1-1V5a1 1 0 011-1z"/><path d="M8 4v5h7V4M8 20v-6h8v6"/>',
    "undo": '<path d="M8 5L4 9l4 4"/><path d="M4 9h10a6 6 0 010 11h-3"/>',
    "redo": '<path d="M16 5l4 4-4 4"/><path d="M20 9H10a6 6 0 000 11h3"/>',
    "cube": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>',
    "export": '<path d="M12 15V4M8 8l4-4 4 4"/><path d="M4 14v5a1 1 0 001 1h14a1 1 0 001-1v-5"/>',
    "circle": '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/>',
    "rect": '<path d="M4 8l10-3 6 3v9l-10 4-6-4z"/><path d="M4 8l6 3 10-3M10 11v10"/>',
    "free": '<path d="M4 6c0-3 4-3 8-2s8-1 8 2-4 3-8 2-8 1-8-2z"/><path d="M4 6v11c0 3 4 4 8 3s8 1 8-3V6"/>',
    "plate": '<path d="M5 19L8 6l9-2 3 9-7 2z"/><g fill="#"><circle cx="5" cy="19" r="1.3"/><circle cx="8" cy="6" r="1.3"/>'
             '<circle cx="17" cy="4" r="1.3"/><circle cx="20" cy="13" r="1.3"/><circle cx="13" cy="15" r="1.3"/></g>',
    "lathe": '<path d="M9 3h6M9 3c0 4-4 5-4 10 0 4 2 6 3 8h8c1-2 3-4 3-8 0-5-4-6-4-10"/><path d="M12 6v12" stroke-dasharray="2 2"/>',
    "wand": '<path d="M4 20L14 10"/><path d="M17 3v4M15 5h4M19 11v3M17.5 12.5h3M10 3v3M8.5 4.5h3"/>',
    "depth": '<path d="M4 19L14 5M14 5v5M14 5H9"/><path d="M20 19H9" stroke-dasharray="2 2"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6.5 7l1 13h9l1-13M10 11v5M14 11v5"/>',
    "points": '<circle cx="12" cy="12" r="3"/><path d="M12 3v5M12 16v5M3 12h5M16 12h5"/>',
    "base": '<ellipse cx="7" cy="12" rx="3" ry="7"/><path d="M12 12h9M17 8l4 4-4 4"/>',
    "fit": '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/><rect x="8" y="8" width="8" height="8" rx="1"/>',
    "body": '<path d="M4 4h7v16H4zM15 6h5v12h-5z"/>',
    "keyboard": '<rect x="2.5" y="6" width="19" height="12" rx="2"/><path d="M6 10h.1M10 10h.1M14 10h.1M18 10h.1M8 14.5h8"/>',
    "wide": '<path d="M3 12h18M7 8l-4 4 4 4M17 8l4 4-4 4"/>',
    "camera": '<path d="M4 12a8 8 0 108-8c-2.5 0-4.7 1.2-6.2 3"/><path d="M5 3v4.5h4.5"/>',
    "curve": '<path d="M12 4c5 0 8 2 8 5s-4 3-4 5 1 6-4 6-4-4-4-6-4-2-4-5 3-5 8-5z"/>',
    "circle1": '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/><path d="M5 6h14" stroke="R" stroke-width="2.6"/>',
    "circle2": '<path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/><ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M12 6v3" stroke="G" stroke-width="2.6"/>',
    "circle3": '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/><path d="M12 6v14" stroke="B" stroke-width="2.6"/>',
    "rect1": '<path d="M4 8l10-3 6 3v9l-10 4-6-4z"/><path d="M4 8l6 3 10-3M10 11v10"/><path d="M4 8l6 3" stroke="R" stroke-width="2.6"/>',
    "rect2": '<path d="M4 8l10-3 6 3v9l-10 4-6-4z"/><path d="M4 8l6 3 10-3M10 11v10"/><path d="M10 11l10-3" stroke="G" stroke-width="2.6"/>',
    "rect3": '<path d="M4 8l10-3 6 3v9l-10 4-6-4z"/><path d="M4 8l6 3 10-3M10 11v10"/><path d="M10 11v10" stroke="B" stroke-width="2.6"/>',
    "plate1": '<path d="M5 19L8 6l9-2 3 9"/><g stroke="R" stroke-width="3.4"><path d="M5 19v.1M8 6v.1M17 4v.1M20 13v.1"/></g>',
    "plate2": '<path d="M5 19L8 6l9-2 3 9z"/><path d="M5 19v.1" stroke="G" stroke-width="5"/>',
}
for _step in "123":
    ICONS[f"free{_step}"] = ICONS[f"circle{_step}"]
for _step in "12":
    ICONS[f"lathe{_step}"] = ICONS[f"plate{_step}"]


@lru_cache(maxsize=None)
def pixmap(name, color=TEXT, size=20):
    body = ICONS[name].replace('fill="#"', f'fill="{color}"')
    for letter, stroke in zip("RGB", STROKES):
        body = body.replace(f'stroke="{letter}"', f'stroke="{stroke}"')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
    image = QPixmap(3 * size, 3 * size)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    image.setDevicePixelRatio(3.0)
    return image


def icon(name, color=TEXT):
    made = QIcon(pixmap(name, color))
    made.addPixmap(pixmap(name, FAINT), QIcon.Mode.Disabled)
    if color == TEXT:
        made.addPixmap(pixmap(name, ACCENT), QIcon.Mode.Normal, QIcon.State.On)
    return made


def swatch(color):
    """A dot in a part's color."""
    image = QPixmap(48, 48)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(9, 9, 30, 30)
    painter.end()
    image.setDevicePixelRatio(3.0)
    made = QIcon(image)
    made.addPixmap(image, QIcon.Mode.Selected)
    return made
