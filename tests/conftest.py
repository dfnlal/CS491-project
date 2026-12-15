import pytest
from PyQt6.QtCore import QSettings

from threesweep.app import app_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path):
    """Keep tests away from the user's settings; the image rights notice counts as accepted."""
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    app_settings().setValue("image_rights_accepted", True)
    yield
