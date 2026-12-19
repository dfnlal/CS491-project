import pytest
from PyQt6.QtCore import QSettings

from threesweep.app import app_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path):
    """Keep tests away from the user's settings; the image rights notice counts as accepted."""
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    app_settings().setValue("image_rights_accepted", True)
    yield


@pytest.fixture(autouse=True)
def no_unsaved_question(monkeypatch):
    """Tests close windows with unsaved parts; nobody is there to answer the question.
    Tests of the question itself replace this again."""
    monkeypatch.setattr("threesweep.app.MainWindow.ask_unsaved", lambda self, question: "discard")
