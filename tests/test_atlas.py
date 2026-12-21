"""Texture from several photos: every surface takes its color from the photo that sees it."""

import cv2
import numpy as np
import pytest
import trimesh

from test_multiview import spec
from threesweep.export import export_model
from threesweep.model import Model
from threesweep.multiview import Camera
from threesweep.union import merge_parts

COLORS = {"front": (40, 40, 220), "right": (40, 200, 40), "back": (220, 60, 40), "left": (30, 210, 230)}  # BGR
TOWARD = {"front": (0, 0, 1), "right": (1, 0, 0), "back": (0, 0, -1), "left": (-1, 0, 0)}
CORNERS = np.array([(x, y, z) for x in (150, 250) for y in (-50, -450) for z in (-40, 40)], float)
CAMERAS = {"front": Camera("front"), "right": Camera("right", 1.3, 400, 20), "back": Camera("back", 0.9, 500, 60),
           "left": Camera("left", 1.1, 260, 5)}
BOX = {"x": (150, 250), "y": (-50, -450)}


def rectangle(view, x, y):
    return CAMERAS[view].project(np.array([(a, b, a) for a, b in ((x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]))],
                                          float)).tolist()


def photo(view, boxes):
    """A box with one color per side, on a grey background."""
    img = np.full((760, 760, 3), 128, np.uint8)
    for (x, y), color in boxes:
        cv2.fillConvexPoly(img, np.rint(rectangle(view, x, y)).astype(np.int32), color)
    return img


def make(tmp_path, views=tuple(COLORS), kind="mv_box"):
    model = Model()
    for view in views:
        across = (150, 250) if view in ("front", "back") else (-40, 40)
        cv2.imwrite(str(tmp_path / f"{view}.png"), photo(view, [((across, BOX["y"]), COLORS[view])]))
    model.load_image(tmp_path / "front.png")
    model.multiview.photos = {v: str(tmp_path / f"{v}.png") for v in views if v != "front"}
    model.multiview.points = {i + 1: {v: CAMERAS[v].project(p).tolist() for v in views} for i, p in enumerate(CORNERS)}
    side = next(v for v in views if v in ("right", "left"))
    model.add_part(spec(kind, outlines={"front": rectangle("front", (150, 250), BOX["y"]),
                                        side: rectangle(side, (-40, 40), BOX["y"])}))
    return model


def side_color(model, mesh, toward):
    """Median color of the faces that look one way."""
    image = model.texture_image()
    corners = mesh.vertices[mesh.faces]
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    uv = mesh.uv[mesh.faces[n @ np.array(toward, float) > 0.95]].mean(axis=1)
    h, w = image.shape[:2]
    return np.median(image[((1 - uv[:, 1]) * h).astype(int), (uv[:, 0] * w).astype(int)], axis=0)


@pytest.mark.parametrize("kind", ["mv_box", "mv_round"])
def test_each_side_has_the_color_of_its_own_photo(tmp_path, kind):
    model = make(tmp_path, kind=kind)
    for lod in range(3 if kind == "mv_box" else 2):
        mesh = model.part_mesh(0, lod)
        for view, color in COLORS.items():
            assert np.allclose(side_color(model, mesh, TOWARD[view]), color, atol=4), view


def test_no_background_gets_into_the_texture(tmp_path):
    model = make(tmp_path)
    mesh, image = model.part_mesh(0), model.texture_image()
    h, w = image.shape[:2]
    seen = image[((1 - mesh.uv[:, 1]) * h).astype(int).clip(0, h - 1), (mesh.uv[:, 0] * w).astype(int).clip(0, w - 1)]
    assert np.abs(seen.astype(int) - 128).max(axis=1).min() > 40


def test_a_side_without_a_photo_copies_the_opposite_one(tmp_path):
    model = make(tmp_path, ("front", "right"))
    mesh = model.part_mesh(0)
    assert np.allclose(side_color(model, mesh, TOWARD["right"]), COLORS["right"], atol=4)
    assert np.allclose(side_color(model, mesh, TOWARD["left"]), COLORS["right"], atol=4)
    assert np.allclose(side_color(model, mesh, TOWARD["back"]), COLORS["front"], atol=4)


def test_a_photo_that_is_gone_is_left_out(tmp_path):
    model = make(tmp_path)
    (tmp_path / "back.png").unlink()
    model.rebuild()
    assert np.allclose(side_color(model, model.part_mesh(0), TOWARD["back"]), COLORS["front"], atol=4)
    for view in ("left", "right"):
        (tmp_path / f"{view}.png").unlink()
    model.rebuild()
    assert model.atlas() is None
    assert model.texture_image().shape == model.image.shape


def test_mesh_stays_closed_and_exports_with_one_texture(tmp_path):
    model = make(tmp_path)
    mesh = model.part_mesh(0)
    assert trimesh.Trimesh(mesh.vertices, mesh.faces, process=True, merge_tex=True, merge_norm=True).is_watertight
    assert mesh.uv.min() >= 0 and mesh.uv.max() <= 1
    merged = merge_parts([mesh])
    assert merged.volume == pytest.approx(100 * 80 * 400, rel=0.01)
    for view, color in COLORS.items():
        assert np.allclose(side_color(model, merged.mesh, TOWARD[view]), color, atol=4)
    written = export_model(tmp_path / "box.glb", [mesh], model.texture_image(), model.colliders())
    loaded = next(g for g in trimesh.load(written[0]).geometry.values() if hasattr(g.visual, "uv") and g.visual.uv is not None)
    assert loaded.visual.material.baseColorTexture.size == model.texture_image().shape[1::-1]


def test_texture_follows_edits_and_changes(tmp_path):
    model = make(tmp_path)
    before, atlas = model.part_mesh(0), model.atlas()
    model.specs[0].translate = [500.0, 0.0, 0.0]
    moved = model.part_mesh(0)
    assert model.atlas() is atlas and np.allclose(moved.uv, before.uv)
    assert np.allclose(moved.vertices - before.vertices, [500, 0, 0])
    model.fill_texture = False
    assert model.atlas() is not atlas


def test_parts_with_a_guessed_depth_use_the_front_photo_only(tmp_path):
    model = make(tmp_path)
    cv2.fillConvexPoly(model.image, np.array([[500, 50], [600, 50], [600, 150], [500, 150]], np.int32), (10, 150, 250))
    model.add_part(spec("plate", section=[[505, 55], [595, 55], [595, 145], [505, 145]]))
    assert not model.results[1].measured
    mesh = model.part_mesh(1)
    for view in COLORS:
        assert np.allclose(side_color(model, mesh, TOWARD[view]), (10, 150, 250), atol=6)


def test_a_photo_is_not_used_where_another_part_is_in_the_way(tmp_path):
    """A board in front of the box, to its right, hides it in the right photo only."""
    model = make(tmp_path)
    for view in ("right", "left"):
        img = cv2.imread(str(tmp_path / f"{view}.png"))
        if view == "right":
            cv2.fillConvexPoly(img, np.rint(rectangle(view, (-40, 40), (-50, -250))).astype(np.int32), (200, 0, 200))
        cv2.imwrite(str(tmp_path / f"{view}.png"), img)
    model.add_part(spec("mv_box", outlines={"front": rectangle("front", (300, 320), (-50, -250)),
                                            "right": rectangle("right", (-40, 40), (-50, -250))}))
    box = model.part_mesh(0)
    corners = box.vertices[box.faces].mean(axis=1)
    atlas = model.atlas()
    v, f = box.vertices, box.faces
    best, _ = atlas._choose(v, f, list(atlas.tiles), True, model.results[0])
    right = list(atlas.tiles).index("right")
    side = np.abs(v[f][:, :, 0] - 250).max(axis=1) < 1
    upper, lower = side & (corners[:, 1] > -230), side & (corners[:, 1] < -270)
    assert (best[lower] == right).all()
    assert upper.any()  # nothing else shows this side, so the photo is still used there
    assert np.allclose(side_color(model, model.part_mesh(1), TOWARD["right"]), (200, 0, 200), atol=4)


def test_background_beside_a_narrower_section_is_painted_over(tmp_path):
    """The box is as wide as the object's head; below it the table runs on into the box."""
    model = make(tmp_path)
    img = np.full((760, 760, 3), (150, 170, 200), np.uint8)
    cv2.fillConvexPoly(img, np.rint(rectangle("right", (-40, 40), (-50, -200))).astype(np.int32), COLORS["right"])
    cv2.fillConvexPoly(img, np.rint(rectangle("right", (-29, 29), (-200, -450))).astype(np.int32), COLORS["right"])
    cv2.imwrite(str(tmp_path / "right.png"), img)
    model.rebuild()
    mesh, image = model.part_mesh(0), model.texture_image()
    h, w = image.shape[:2]
    corners = mesh.vertices[mesh.faces]
    right = np.abs(corners[:, :, 0] - 250).max(axis=1) < 1
    for along in np.linspace(0.03, 0.97, 30):  # across the side, at every height
        uv = mesh.uv[mesh.faces[right]]
        z = corners[right][:, :, 2]
        near, far = (np.take_along_axis(uv, f(z, axis=1)[:, None, None], axis=1)[:, 0] for f in (np.argmin, np.argmax))
        p = near + along * (far - near)
        seen = image[((1 - p[:, 1]) * h).astype(int), (p[:, 0] * w).astype(int)]
        assert np.abs(seen.astype(int) - COLORS["right"]).max() < 60
