"""Saving parts for game engines and other tools.

Each part stays a separate object in the file, so it can still be edited
on its own (e.g. scale a table top without touching the legs).

Exported models are Y-up, +Z toward the front (glTF convention), scaled
so the whole object fits in a 1 x 1 x 1 box, centered on X/Z and resting
on Y = 0.

Colliders (optional) are written two ways:
- inside the model file as convex meshes named "<part>_colN-convcolonly";
  Godot turns these into static collision shapes on import, Unity does
  the same with the import script in unity/Editor, other tools show them
  as extra objects you can hide or delete;
- as "<name>_colliders.json": exact boxes and cylinders (center, rotation,
  size) for engines where you add the colliders from your own script.

Unity builds a LOD Group from objects named "<part>_LOD0", "<part>_LOD1",
... in one file; `lod_group_parts` names the parts that way.
"""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .mesh import PartMesh

# Godot's own name for "convex collision shape, no visible mesh"; the Unity
# import script (unity/Editor/ThreeSweepImport.cs) looks for the same ending.
CONVEX_COLLIDER_SUFFIX = "-convcolonly"


def export_frame(parts):
    """(offset, scale) that moves the parts into export units."""
    allv = np.concatenate([p.vertices for p in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    scale = 1.0 / max(float((hi - lo).max()), 1e-9)
    offset = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    return offset, scale


def lod_group_parts(levels):
    """Parts of several detail levels, for one file.

    `levels` lists each level's parts, full detail first. Each part is
    renamed "<part>_LOD<n>"; Unity shows such objects as the levels of one
    LOD Group and switches between them by distance.
    """
    return [replace(p, name=f"{p.name}_LOD{n}") for n, parts in enumerate(levels) for p in parts]


def to_export_space(parts, frame=None):
    """Copies of the parts moved and scaled into export units."""
    if not parts:
        return []
    offset, scale = frame or export_frame(parts)
    return [PartMesh(p.name, p.kind, (p.vertices - offset) * scale, p.faces, p.uv) for p in parts]


def _write_png(path, image_bgr):
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise IOError("Could not encode texture")
    buf.tofile(str(path))


def _obj_object(name):
    """Lines that start a named object. Blender and Godot read the "o" line;
    Unity only splits a file at "g" lines and otherwise imports everything
    as one mesh called "default"."""
    return [f"o {name}", f"g {name}"]


def export_obj(path, parts, image_bgr=None, frame=None, colliders=None):
    """Wavefront OBJ with one object per part, plus .mtl and texture png.

    Colliders become extra objects, named as in the .glb."""
    path = Path(path)
    if parts and not frame:
        frame = export_frame(parts)
    parts = to_export_space(parts, frame)
    lines = []
    if image_bgr is not None:
        tex_name = path.stem + "_texture.png"
        mtl_name = path.stem + ".mtl"
        _write_png(path.with_name(tex_name), image_bgr)
        mtl = "newmtl photo\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd " + tex_name + "\n"
        if colliders:
            mtl += "\nnewmtl collider\nKd 0.2 0.8 0.2\nKs 0 0 0\nillum 1\n"
        path.with_name(mtl_name).write_text(mtl, encoding="utf-8")
        lines.append(f"mtllib {mtl_name}")
    base = 1
    for p in parts:
        lines += _obj_object(p.name)
        if image_bgr is not None:
            lines.append("usemtl photo")
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in p.vertices)
        lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in p.uv)
        for a, b, c in p.faces + base:
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
        base += len(p.vertices)
    for c in colliders or []:
        c = c.transformed(*frame)
        lines += _obj_object(c.name + CONVEX_COLLIDER_SUFFIX)
        if image_bgr is not None:
            lines.append("usemtl collider")
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in c.vertices)
        lines.extend(f"f {i} {j} {k}" for i, j, k in c.faces + base)
        base += len(c.vertices)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_glb(path, parts, image_bgr=None, colliders=None, frame=None):
    """Binary glTF (.glb), the easiest format for Godot, Unity and Blender."""
    import trimesh
    from PIL import Image

    path = Path(path)
    frame = frame or export_frame(parts)
    parts = to_export_space(parts, frame)
    texture = None
    if image_bgr is not None:
        texture = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    scene = trimesh.Scene()
    for p in parts:
        visual = None
        if texture is not None:
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=1.0
            )
            visual = trimesh.visual.TextureVisuals(uv=p.uv, material=material)
        mesh = trimesh.Trimesh(p.vertices, p.faces, visual=visual, process=False)
        scene.add_geometry(mesh, node_name=p.name, geom_name=p.name)
    for c in colliders or []:
        c = c.transformed(*frame)
        name = c.name + CONVEX_COLLIDER_SUFFIX
        scene.add_geometry(trimesh.Trimesh(c.vertices, c.faces, process=False), node_name=name, geom_name=name)
    path.write_bytes(scene.export(file_type="glb"))
    return path


def write_colliders_json(path, colliders, frame):
    data = {
        "units": "same as the exported model (Y up, fits in a 1 x 1 x 1 box)",
        "colliders": [c.transformed(*frame).to_dict() for c in colliders],
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return Path(path)


def export_model(path, parts, image_bgr=None, colliders=None, frame=None):
    """Write a .glb or .obj (plus colliders json if given). Returns the written paths."""
    path = Path(path)
    suffix = path.suffix.lower()
    frame = frame or export_frame(parts)
    if suffix == ".obj":
        written = [export_obj(path, parts, image_bgr, frame, colliders)]
    elif suffix in (".glb", ".gltf"):
        written = [export_glb(path.with_suffix(".glb"), parts, image_bgr, colliders, frame)]
    else:
        raise ValueError(f"Unsupported format: {suffix} (use .glb or .obj)")
    if colliders:
        written.append(write_colliders_json(path.with_name(path.stem + "_colliders.json"), colliders, frame))
    return written


def save_scene(path, parts, image_bgr=None):
    """Bundle parts and texture into one .npz file for the 3D viewer process."""
    data = {"count": np.array(len(parts))}
    for i, p in enumerate(parts):
        data[f"name_{i}"] = np.array(p.name)
        data[f"kind_{i}"] = np.array(p.kind)
        data[f"vertices_{i}"] = p.vertices
        data[f"faces_{i}"] = p.faces
        data[f"uv_{i}"] = p.uv
    if image_bgr is not None:
        data["texture"] = image_bgr
    np.savez_compressed(path, **data)


def load_scene(path):
    data = np.load(path, allow_pickle=False)
    parts = [
        PartMesh(
            str(data[f"name_{i}"]),
            str(data[f"kind_{i}"]),
            data[f"vertices_{i}"],
            data[f"faces_{i}"],
            data[f"uv_{i}"],
        )
        for i in range(int(data["count"]))
    ]
    image = data["texture"] if "texture" in data.files else None
    return parts, image
