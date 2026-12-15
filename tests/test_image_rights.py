"""FR23: the image rights notice comes before the first image and only once."""

import os

import cv2
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from threesweep import synthetic  # noqa: E402
from threesweep.app import MainWindow, app_settings  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "cyl.png"
    cv2.imwrite(str(path), synthetic.cylinder()[0])
    return str(path)


def answer_notice(accept, seen):
    def click():
        box = QApplication.activeModalWidget()
        if not isinstance(box, QMessageBox):
            QTimer.singleShot(10, click)
            return
        seen.append(box.text())
        for b in box.buttons():
            if (box.buttonRole(b) == QMessageBox.ButtonRole.AcceptRole) == accept:
                b.click()
                return

    QTimer.singleShot(0, click)


def test_notice_before_first_image(qapp, photo):
    app_settings().clear()
    win = MainWindow()
    seen = []

    answer_notice(False, seen)
    win.load_image(photo)
    assert len(seen) == 1 and "right to use" in seen[0]
    assert win.model.image is None

    answer_notice(True, seen)
    win.load_image(photo)
    assert len(seen) == 2 and win.model.image is not None

    win.load_image(photo)  # no notice the second time
    assert len(seen) == 2
    win.close()
