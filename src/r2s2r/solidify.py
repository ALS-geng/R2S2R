"""Convert a closed shell into a solid mesh while preserving vertex colours."""

import numpy as np
import trimesh

from .surface_voxels import filled_grid


def solid_mesh(mesh, voxels_across=128):
    pitch = float(mesh.extents.max()) / voxels_across
    solid, transform = filled_grid(mesh, pitch)
    out = trimesh.voxel.VoxelGrid(solid).marching_cubes  # index space (identity transform)
    out.apply_transform(transform @ trimesh.transformations.translation_matrix([-4, -4, -4]))
    out = out.process()
    trimesh.smoothing.filter_taubin(out, iterations=10)
    out.fix_normals()
    if len(out.faces) > 20000:
        s = out.simplify_quadric_decimation(face_count=20000)
        s.fix_normals()
        if s.is_watertight and s.volume > 0:
            out = s
    # keep the vertex colours of the source surface by nearest-vertex transfer
    if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(
        mesh.vertices
    ):
        _, idx = mesh.kdtree.query(out.vertices)
        out.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)[idx]
    return out
