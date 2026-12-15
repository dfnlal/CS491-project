"""Texture fill (FR21): no background color on the model, and the original can be kept."""

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from threesweep import synthetic  # noqa: E402
from threesweep.app import MainWindow  # noqa: E402
from threesweep.model import Model, PartSpec  # noqa: E402
from threesweep.texture import filled_texture  # noqa: E402


def spec_of(strokes):
    return PartSpec(
        kind=strokes["kind"], s1=list(strokes["s1"]), s2=list(strokes["s2"]), s3=list(strokes["s3"]),
        axis=[list(p) for p in strokes["axis"]],
    )


def background_share(model):
    tex = model.texture_image().astype(int)
    h, w = tex.shape[:2]
    colors = []
    for mesh in model.part_meshes():
        x = np.clip((mesh.uv[:, 0] * w).astype(int), 0, w - 1)
        y = np.clip(((1 - mesh.uv[:, 1]) * h).astype(int), 0, h - 1)
        colors.append(tex[y, x])
    colors = np.concatenate(colors)
    return float((np.abs(colors - np.array(synthetic.BACKGROUND)).sum(axis=1) < 60).mean())


@pytest.fixture(params=["cylinder", "box"])
def model(request, tmp_path):
    img, strokes, _ = getattr(synthetic, request.param)()
    path = tmp_path / "photo.png"
    cv2.imwrite(str(path), img)
    m = Model()
    m.load_image(path)
    m.add_part(spec_of(strokes))
    return m


def test_fill_keeps_background_off_the_model(model):
    model.fill_texture = False
    assert background_share(model) > 0.05
    model.fill_texture = True
    assert background_share(model) == 0.0
    model.set_mask(np.any(model.image != synthetic.BACKGROUND, axis=2))
    assert background_share(model) == 0.0


def test_object_pixels_and_far_pixels_are_unchanged(model):
    tex = model.texture_image()
    assert tex is not model.image and tex.shape == model.image.shape
    changed = np.any(tex != model.image, axis=2)
    assert changed.any()
    assert not changed[:5].any() and not changed[:, :5].any()
    img, strokes, _ = synthetic.cylinder()
    center = tuple(int(v) for v in strokes["axis"][1])
    assert np.array_equal(filled_texture(img, model.results)[center[1], center[0]], img[center[1], center[0]])


def test_original_photo_when_turned_off_or_empty(model):
    model.fill_texture = False
    assert model.texture_image() is model.image
    model.fill_texture = True
    model.clear()
    assert model.texture_image() is model.image


def test_choice_is_saved_with_the_project(model, tmp_path):
    model.fill_texture = False
    model.save(tmp_path / "p.json")
    loaded = Model()
    loaded.load(tmp_path / "p.json")
    assert loaded.fill_texture is False


def test_menu_toggle(tmp_path):
    app = QApplication.instance() or QApplication([])  # noqa: F841 (must stay alive)
    img, strokes, _ = synthetic.cylinder()
    path = tmp_path / "cyl.png"
    cv2.imwrite(str(path), img)
    win = MainWindow(str(path))
    win.model.add_part(spec_of(strokes))
    assert win.fill_act.isChecked() and win.model.fill_texture
    win.fill_act.setChecked(False)
    assert win.model.fill_texture is False
    win.close()
