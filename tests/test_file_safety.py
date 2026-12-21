"""No work is lost without a question (NFR23) or through a file error (NFR24)."""

import errno
import json
import os

import cv2
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_app import qapp  # noqa: E402, F401
from threesweep import app as app_module  # noqa: E402
from threesweep import files, synthetic  # noqa: E402
from threesweep.app import MainWindow  # noqa: E402
from threesweep.model import PartSpec  # noqa: E402


def add_part(win):
    s = synthetic.cylinder()[1]
    win.model.add_part(PartSpec(kind="circle", s1=list(s["s1"]), s2=list(s["s2"]), s3=list(s["s3"]),
                                axis=[list(p) for p in s["axis"]]))


@pytest.fixture
def warnings(monkeypatch):
    shown = []
    monkeypatch.setattr(app_module.QMessageBox, "warning", lambda *a: shown.append(a[-1]))
    return shown


@pytest.fixture
def asked(monkeypatch):
    """Questions asked; the answer is asked.answer."""

    class Asked(list):
        answer = "cancel"

    log = Asked()
    monkeypatch.setattr(MainWindow, "ask_unsaved", lambda self, q: log.append(q) or log.answer)
    return log


@pytest.fixture
def win(qapp, tmp_path, warnings, asked):  # noqa: F811
    cv2.imwrite(str(tmp_path / "photo.png"), synthetic.cylinder()[0])
    w = MainWindow(str(tmp_path / "photo.png"))
    add_part(w)
    yield w
    asked.answer = "discard"
    w.close()


def choose_file(monkeypatch, path):
    for name in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(app_module.QFileDialog, name, lambda *a: (str(path), ""))


# --- NFR24 -----------------------------------------------------------------


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_bad_image_keeps_the_work(win, warnings, tmp_path, content):
    (tmp_path / "bad.png").write_bytes(content)
    win.load_image(str(tmp_path / "bad.png"))
    win.load_image(str(tmp_path / "missing.png"))
    assert len(warnings) == 2 and len(win.model.results) == 1
    assert win.model.image_path.endswith("photo.png")


def good_project(win, tmp_path):
    win.model.save(tmp_path / "good.json")
    return json.loads((tmp_path / "good.json").read_text())


@pytest.mark.parametrize("change", [
    lambda d: d["parts"][0].update(sparkle=1),
    lambda d: d["parts"][0].update(scale="big"),
    lambda d: d["parts"][0].update(s1=None),
    lambda d: d["parts"][0].pop("kind"),
    lambda d: d.update(parts=5),
    lambda d: d.update(parts=[7]),
    lambda d: d.update(sensitivity="high"),
    lambda d: d.update(mask="AAAA"),
    lambda d: d.update(image=3),
    lambda d: d.pop("parts"),
])
def test_unknown_project_content_never_ends_the_program(win, warnings, tmp_path, change):
    data = good_project(win, tmp_path)
    change(data)
    (tmp_path / "odd.json").write_text(json.dumps(data))
    part = win.model.specs[0]
    win.load_project(str(tmp_path / "odd.json"))
    # Either it opens (unknown keys may be ignored) or the current work stays.
    if warnings:
        assert win.model.specs[0] is part
    assert len(win.model.results) == 1


def test_partly_readable_project_says_what_is_missing(win, warnings, tmp_path):
    add_part(win)
    data = good_project(win, tmp_path)
    data["parts"][1]["kind"] = "sphere"
    (tmp_path / "odd.json").write_text(json.dumps(data))
    win.load_project(str(tmp_path / "odd.json"))
    assert len(win.model.results) == 1
    assert "1 of the 2 parts" in warnings[-1]


@pytest.mark.parametrize("text", ["", "[]", "null", "{", "\x00\x01", '{"image": "gone.png", "parts": []}'])
def test_damaged_project_keeps_the_work(win, warnings, tmp_path, text):
    (tmp_path / "bad.json").write_text(text)
    win.load_project(str(tmp_path / "bad.json"))
    assert len(warnings) == 1 and len(win.model.results) == 1


def test_full_disk_keeps_parts_and_the_old_file(win, warnings, asked, monkeypatch, tmp_path):
    target = tmp_path / "p.json"
    choose_file(monkeypatch, target)
    assert win.save_project()
    before = target.read_text()
    add_part(win)

    def full(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(files.os, "fsync", full)
    assert not win.save_project()
    assert "No space left" in warnings[-1]
    assert target.read_text() == before and len(win.model.results) == 2
    assert not list(tmp_path.glob(".*.tmp"))
    # Choosing Save in the question does not lose the parts either.
    asked.answer = "save"
    assert not win.may_discard_parts("?")


# --- NFR23 -----------------------------------------------------------------


def test_cancel_keeps_everything(win, asked, monkeypatch, tmp_path):
    choose_file(monkeypatch, tmp_path / "photo.png")
    win.open_image()
    win.open_project()
    win.show()
    assert not win.close()
    assert win.isVisible() and len(win.model.results) == 1 and len(asked) == 3


def test_deleting_all_parts_needs_no_question_because_undo_brings_them_back(win, asked):
    win.parts_changed()
    win.clear_parts()
    assert not win.model.results and not asked
    win.undo_part()
    assert len(win.model.results) == 1


def test_discard_goes_on(win, asked, monkeypatch, tmp_path):
    asked.answer = "discard"
    choose_file(monkeypatch, tmp_path / "photo.png")
    win.open_image()
    assert not win.model.results and len(asked) == 1
    win.open_image()  # nothing left to lose: no question
    assert len(asked) == 1


def test_save_then_go_on(win, asked, monkeypatch, tmp_path):
    asked.answer = "save"
    choose_file(monkeypatch, tmp_path / "p.json")
    assert win.may_discard_parts("?") and not win.has_unsaved_parts()
    win.clear_parts()
    win.load_project(str(tmp_path / "p.json"))
    assert len(win.model.results) == 1


def test_no_question_right_after_saving_or_opening(win, asked, monkeypatch, tmp_path):
    choose_file(monkeypatch, tmp_path / "p.json")
    assert win.save_project() and not win.has_unsaved_parts()
    win.load_project(str(tmp_path / "p.json"))
    assert not win.has_unsaved_parts()
    win.model.specs[0].rotate[1] = 20.0  # an edit in the 3D view
    assert win.has_unsaved_parts()
    win.model.specs[0].rotate[1] = 0.0
    win.toggle_mirror(True)
    assert win.has_unsaved_parts()
