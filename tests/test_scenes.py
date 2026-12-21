"""Multi-part test scenes, images with transparency, and attaching short parts."""

import cv2
import numpy as np
import pytest

from threesweep import synthetic
from threesweep.edges import load_image_alpha
from threesweep.geometry import normalize
from threesweep.model import Model, PartSpec


def spec_from(strokes):
    return PartSpec(
        kind=strokes["kind"], s1=list(strokes["s1"]), s2=list(strokes["s2"]), s3=list(strokes["s3"]),
        axis=[list(p) for p in strokes["axis"]],
    )


def model_with(scene, tmp_path, names):
    cv2.imwrite(str(tmp_path / "scene.png"), scene.image)
    m = Model()
    m.load_image(tmp_path / "scene.png")
    for name in names:
        m.add_part(spec_from(scene.part(name).strokes))
    return m


def axis_dir(result):
    return normalize(result.centers[-1] - result.centers[0])


@pytest.mark.parametrize("name", sorted(synthetic.SCENES))
def test_scene_masks_and_strokes_fit_together(name):
    scene = synthetic.SCENES[name]()
    union = np.zeros(scene.image.shape[:2], int)
    for part in scene.parts:
        assert part.visible_mask.any()
        assert not (part.visible_mask & ~part.full_mask).any()
        union += part.visible_mask
        # the strokes' end points lie on (or right next to) the part
        near = cv2.dilate(part.full_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for p in (part.strokes["s1"], part.strokes["s2"]):
            x, y = (int(round(v)) for v in p)
            assert near[y, x]
    assert union.max() == 1  # visible regions do not overlap


def test_cap_stands_straight_on_the_bottle(tmp_path):
    scene = synthetic.bottle_with_cap()
    m = model_with(scene, tmp_path, ["body", "cap"])
    body, cap = m.results
    angle = np.degrees(np.arccos(np.clip(axis_dir(body) @ axis_dir(cap), -1, 1)))
    assert angle < 3.0
    # the cap's lower end sits on the body's top, in depth too
    assert cap.centers[-1, 2] == pytest.approx(body.centers[0, 2], abs=3.0)


def test_mug_handle_still_tilts_to_meet_the_body(tmp_path):
    scene = synthetic.mug_parts()
    m = model_with(scene, tmp_path, ["body", "handle"])
    body, handle = m.results
    for end in (0, -1):
        k = np.argmin(np.linalg.norm(body.centers[:, :2] - handle.centers[end, :2], axis=1))
        assert handle.centers[end, 2] == pytest.approx(body.centers[k, 2], abs=3.0)


def test_sprite_keeps_its_alpha(tmp_path):
    scene = synthetic.sprite_rgba()
    path = tmp_path / "sprite.png"
    cv2.imwrite(str(path), scene.image)
    m = Model()
    m.load_image(path)
    fg = scene.parts[0].visible_mask
    assert m.alpha is not None and np.array_equal(m.alpha > 127, fg)
    assert m.image.shape == (*fg.shape, 3)
    backdrop = m.image[~fg]
    assert (backdrop == backdrop[0]).all()  # one flat color behind the sprite
    # its outline is found as edges
    outline = fg & ~(cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    near_edge = cv2.dilate(m.edge_map.edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert near_edge[outline].mean() > 0.95
    m.add_part(spec_from(scene.parts[0].strokes))
    assert np.median(m.results[0].radii()) == pytest.approx(scene.parts[0].truth["radius"], rel=0.05)


def test_opaque_image_has_no_alpha(tmp_path):
    img, _, _ = synthetic.cylinder()
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)  # an alpha channel with nothing transparent
    cv2.imwrite(str(tmp_path / "a.png"), bgra)
    cv2.imwrite(str(tmp_path / "b.png"), img)
    for name in ("a.png", "b.png"):
        image, alpha = load_image_alpha(tmp_path / name)
        assert alpha is None and np.array_equal(image, img)


def test_large_sprite_is_scaled_with_its_alpha(tmp_path):
    rgba = cv2.resize(synthetic.sprite_rgba().image, (2000, 2100), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(tmp_path / "big.png"), rgba)
    image, alpha = load_image_alpha(tmp_path / "big.png")
    assert max(image.shape[:2]) == 1600 and alpha.shape == image.shape[:2]


def test_table_legs_stand_at_the_corners():
    scene = synthetic.table()
    legs = scene.truth["legs"]
    w = scene.truth["width"]
    xs = sorted({round(c[0]) for c in legs.values()})
    assert len(legs) == 4 and xs[1] - xs[0] > 0.8 * w
