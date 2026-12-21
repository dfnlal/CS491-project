"""Undo and redo (history.py) without a window."""

import numpy as np
import pytest

from threesweep import synthetic
from threesweep.history import LIMIT, History
from threesweep.model import Model, PartSpec


@pytest.fixture
def model(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "photo.png"), synthetic.cylinder()[0])
    m = Model()
    m.load_image(str(tmp_path / "photo.png"))
    return m


def add(model):
    s = synthetic.cylinder()[1]
    model.add_part(PartSpec("circle", list(s["s1"]), list(s["s2"]), list(s["s3"]), axis=[list(p) for p in s["axis"]]))


def test_every_kind_of_change_goes_back_and_forth(model):
    history = History(model)
    assert not history.can_undo() and not history.undo() and not history.redo()
    add(model)
    history.note()
    model.specs[0].rotate[1] = 30.0  # edited in place, as in the 3D view
    history.note()
    model.back_texture = "mirror"
    history.note()
    model.multiview.points[1] = {"front": [5.0, 6.0]}
    history.note()
    history.note()  # nothing changed: no step
    assert len(history.steps) == 5

    assert model.undo() and not model.multiview.points  # the model's own undo is the same one
    assert history.undo() and model.back_texture == "repeat" and model.specs[0].rotate[1] == 30.0
    assert history.undo() and model.specs[0].rotate[1] == 0.0 and len(model.results) == 1
    assert history.undo() and not model.specs and not model.results
    assert not history.can_undo()
    for _ in range(4):
        assert history.redo()
    assert model.multiview.points[1] == {"front": [5.0, 6.0]} and model.specs[0].rotate[1] == 30.0
    assert not history.can_redo()


def test_changing_a_restored_model_does_not_change_the_step(model):
    history = History(model)
    add(model)
    history.note()
    history.undo()
    history.redo()
    model.specs[0].translate[0] = 9.0
    history.note()
    history.undo()
    assert model.specs[0].translate[0] == 0.0
    history.redo()
    assert model.specs[0].translate[0] == 9.0


def test_a_new_change_drops_what_could_be_redone(model):
    history = History(model)
    for _ in range(2):
        add(model)
        history.note()
    history.undo()
    model.specs[0].flip_depth = True
    history.note()
    assert not history.can_redo() and len(history.steps) == 3


def test_a_slider_is_one_step(model):
    history = History(model)
    add(model)
    history.note()
    for x in range(5):
        model.specs[0].translate[0] = float(x + 1)
        history.note(("translate", 0, 0))
    model.specs[0].translate[1] = 1.0
    history.note(("translate", 0, 1))
    assert len(history.steps) == 4
    history.undo()
    history.undo()
    assert model.specs[0].translate[0] == 0.0


def test_a_change_nobody_noted_is_not_lost(model):
    history = History(model)
    add(model)
    assert history.can_undo() and history.undo() and not model.specs
    assert history.redo() and len(model.specs) == 1


def test_several_changes_as_one_step(model):
    history = History(model)
    with history:
        add(model)
        history.note()
        add(model)
        history.note()
    assert len(history.steps) == 2
    for _ in range(2):
        model.specs = model.specs[:-1]
        model.results = model.results[:-1]
        history.note()
    history.join(1)  # the last change and the one before it
    assert history.undo() and len(model.specs) == 2


def test_the_number_of_steps_is_limited(model):
    history = History(model)
    for x in range(LIMIT + 20):
        model.multiview.points[1] = {"front": [float(x), 0.0]}
        history.note()
    assert len(history.steps) == LIMIT
    while history.undo():
        pass
    assert np.isclose(model.multiview.points[1]["front"][0], 20)


def test_something_half_drawn_takes_the_undo(model):
    history = History(model)
    add(model)
    history.note()
    history.drawing = lambda: True
    assert history.undo() and len(model.specs) == 1
