"""Merging all parts into one closed mesh during export (FR19).

Uses the Manifold library (Apache 2.0), which computes unions that are
closed by construction. Texture coordinates go through the union with the
surface they belong to, and so do normals, which keep the hard edges of
cuboids from being shaded round. The project itself keeps its parts.
"""

from dataclasses import dataclass

import numpy as np

from .mesh import PartMesh, vertex_normals


class MergeError(ValueError):
    """The parts could not be merged; the message says why."""


@dataclass
class MergedMesh:
    mesh: PartMesh
    pieces: int  # 1 when all parts touch each other
    volume: float


def _library():
    try:
        import manifold3d
    except ImportError as err:  # not installed, or its library file is blocked
        raise MergeError(
            f"Merging needs the manifold3d library, which could not be loaded ({err}).\n"
            "Install it with: pip install -r requirements.txt\n"
            "You can still export the parts as separate objects."
        ) from err
    return manifold3d


def _weld(vertices, tolerance):
    """(from, to) pairs of vertices that are the same point of the surface."""
    _, first, inverse = np.unique(np.round(vertices / tolerance), axis=0, return_index=True, return_inverse=True)
    target = first[inverse.reshape(-1)]
    source = np.nonzero(target != np.arange(len(vertices)))[0]
    return source.astype(np.uint64), target[source].astype(np.uint64)


def _to_manifold(m, part):
    v = np.asarray(part.vertices, dtype=float)
    size = max(float(np.ptp(v, axis=0).max()), 1e-9)
    merge_from, merge_to = _weld(v, 1e-7 * size)
    properties = np.concatenate([v, part.uv, vertex_normals(v, part.faces)], axis=1)
    message = f"{part.name} is not a closed solid, so the parts cannot be merged."
    try:
        solid = m.Manifold(m.Mesh64(
            vert_properties=np.ascontiguousarray(properties),
            tri_verts=np.ascontiguousarray(part.faces, dtype=np.uint64),
            merge_from_vert=merge_from, merge_to_vert=merge_to,
        ))
        usable = solid.status() == m.Error.NoError and not solid.is_empty()
    except (ValueError, RuntimeError, m.ManifoldError) as err:  # newer versions raise, older ones set the status
        raise MergeError(message) from err
    if not usable:
        raise MergeError(message)
    return solid


def merge_parts(parts, name="merged"):
    """One closed mesh that covers all parts; inner surfaces are gone."""
    if not parts:
        raise MergeError("There are no parts to merge.")
    m = _library()
    solid = m.Manifold.batch_boolean([_to_manifold(m, p) for p in parts], m.OpType.Add)
    if solid.status() != m.Error.NoError or solid.is_empty():
        raise MergeError("The parts could not be merged.")
    out = solid.to_mesh64()
    properties = np.asarray(out.vert_properties, dtype=float)
    mesh = PartMesh(
        name=name, kind="merged", vertices=properties[:, :3].copy(),
        faces=np.asarray(out.tri_verts, dtype=np.int64).copy(), uv=properties[:, 3:5].copy(),
    )
    return MergedMesh(mesh, len(solid.decompose()), float(solid.volume()))
