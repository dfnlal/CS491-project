"""Part ids, project files (version 2, and version 1 still opening), undo and safe rebuilds."""

import json

import cv2
import numpy as np
import pytest

from threesweep import synthetic
from threesweep.model import Model, PartSpec, mask_to_text


def spec_from(strokes, **extra):
    return PartSpec(
        kind=strokes["kind"], s1=list(strokes["s1"]), s2=list(strokes["s2"]), s3=list(strokes["s3"]),
        axis=[list(p) for p in strokes["axis"]], **extra,
    )


@pytest.fixture
def bottle(tmp_path):
    scene = synthetic.bottle_with_cap()
    cv2.imwrite(str(tmp_path / "bottle.png"), scene.image)
    m = Model()
    m.load_image(tmp_path / "bottle.png")
    return m, scene


def test_parts_get_ids_and_fixed_colors(bottle):
    m, scene = bottle
    m.add_part(spec_from(scene.part("body").strokes))
    m.add_part(spec_from(scene.part("cap").strokes))
    m.add_part(spec_from(scene.part("cap").strokes))
    assert len({s.id for s in m.specs}) == 3
    assert [s.color for s in m.specs] == [0, 1, 2]
    m.undo()
    assert [s.color for s in m.specs] == [0, 1]
    m.add_part(spec_from(scene.part("cap").strokes))
    assert m.specs[-1].color == 2


def test_version_2_round_trip_keeps_identity(bottle, tmp_path):
    m, scene = bottle
    mask = scene.part("cap").visible_mask
    m.add_part(spec_from(scene.part("body").strokes, locked=True))
    m.add_part(spec_from(scene.part("cap").strokes, source="proposed", mask=mask_to_text(mask), parent=m.specs[0].id))
    m.specs[1].scale = [1.0, 1.5, 1.0]
    m.save(tmp_path / "p.json")
    assert json.loads((tmp_path / "p.json").read_text())["version"] == 2

    other = Model()
    other.load(tmp_path / "p.json")
    for a, b in zip(m.specs, other.specs):
        assert (a.id, a.color, a.source, a.mask, a.parent, a.locked) == (b.id, b.color, b.source, b.mask, b.parent, b.locked)
    for i in range(2):
        assert np.allclose(other.part_mesh(i).vertices, m.part_mesh(i).vertices, atol=1e-6)


def test_version_1_project_still_opens(bottle, tmp_path):
    m, scene = bottle
    m.add_part(spec_from(scene.part("body").strokes))
    m.add_part(spec_from(scene.part("cap").strokes))
    m.save(tmp_path / "p.json")
    data = json.loads((tmp_path / "p.json").read_text())
    data["version"] = 1
    for part in data["parts"]:
        for key in ("id", "source", "color", "mask", "parent", "locked"):
            del part[key]
    part["from_a_newer_version"] = True  # unknown keys are ignored
    (tmp_path / "p.json").write_text(json.dumps(data))

    other = Model()
    other.load(tmp_path / "p.json")
    assert len(other.results) == 2
    assert [s.color for s in other.specs] == [0, 1] and all(s.id for s in other.specs)
    assert np.allclose(other.part_mesh(1).vertices, m.part_mesh(1).vertices, atol=1e-6)


def test_undo_restores_each_action(bottle):
    m, scene = bottle
    m.add_part(spec_from(scene.part("body").strokes))
    m.add_part(spec_from(scene.part("cap").strokes))
    ids = [s.id for s in m.specs]
    m.flip_parts([1])
    assert m.specs[1].flip_depth and m.specs[1].id == ids[1]
    m.specs[0].translate = [5.0, 0.0, 0.0]  # a 3D-view edit, not undone
    m.undo()
    assert not m.specs[1].flip_depth and m.specs[0].translate == [5.0, 0.0, 0.0]
    m.clear()
    assert not m.specs
    m.undo()
    assert [s.id for s in m.specs] == ids and len(m.results) == 2
    m.undo()
    m.undo()
    assert not m.specs and not m.can_undo() and not m.undo()


def test_several_parts_added_as_one_step(bottle):
    m, scene = bottle
    m.checkpoint()
    m.add_part(spec_from(scene.part("body").strokes), record=False)
    m.add_part(spec_from(scene.part("cap").strokes), record=False)
    m.undo()
    assert not m.specs


def test_update_part_keeps_the_old_part_when_the_new_one_fails(bottle):
    m, scene = bottle
    m.add_part(spec_from(scene.part("body").strokes))
    part_id, before = m.specs[0].id, m.results[0].centers.copy()
    bad = spec_from(dict(scene.part("body").strokes, axis=[(210, 170), (210, 172)]))
    assert m.update_part(part_id, bad)
    assert m.specs[0].axis == [list(p) for p in scene.part("body").strokes["axis"]]
    assert np.array_equal(m.results[0].centers, before)

    flipped = spec_from(scene.part("body").strokes, flip_depth=True)
    assert m.update_part(part_id, flipped) is None
    assert m.specs[0].flip_depth and m.specs[0].id == part_id
    m.undo()
    assert not m.specs[0].flip_depth


def test_rebuild_keeps_parts_that_fail(bottle, monkeypatch):
    m, scene = bottle
    m.add_part(spec_from(scene.part("body").strokes))
    m.add_part(spec_from(scene.part("cap").strokes))
    cap_id, cap_result = m.specs[1].id, m.results[1]
    build = m.build

    def failing(spec):
        if spec.id == cap_id:
            raise ValueError("no longer fits")
        return build(spec)

    monkeypatch.setattr(m, "build", failing)
    m.set_sensitivity(1.5)
    assert len(m.specs) == 2 and m.failed == [cap_id] and m.results[1] is cap_result
