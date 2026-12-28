"""Preserve thin surfaces that intersect SAM 3D's finite FlexiCubes grid."""

from contextlib import contextmanager

import torch
from torch.nn.functional import pad


def needs_padding(sdf, res):
    # Negative samples are inside. At a grid face the extractor lacks neighbours
    # to triangulate a sign change. Only inspect the six outside planes.
    grid = sdf.reshape((res + 1,) * 3)
    minima = [side.amin() for axis in range(3) for side in grid.movedim(axis, 0)[::res]]
    return bool(torch.stack(minima).amin() < 0)


def _border(data, n, value=0):
    if data is None:
        return None
    grid = data.reshape(n, n, n, -1)
    return pad(grid, (0, 0, 1, 1, 1, 1, 1, 1), value=value).reshape(-1, *data.shape[1:])


def outside_layer(args):
    from sam3d_objects.model.backbone.tdfy_dit.representations.mesh.utils_cube import (
        construct_dense_grid,
    )

    r = args["resolution"]
    sdf, xyz = args["scalar_field"], args["voxelgrid_vertices"]
    grid, cubes = construct_dense_grid(r + 2, device=sdf.device)
    # Preserve every learned vertex and the original pitch. Only the new
    # exterior uses the decoder's defaults (SDF +1 and neutral cube weights).
    points = grid.to(dtype=xyz.dtype).sub_(1).div_(r).sub_(0.5)
    points.view(r + 3, r + 3, r + 3, 3)[1:-1, 1:-1, 1:-1] = xyz.reshape(r + 1, r + 1, r + 1, 3)
    return dict(
        args,
        resolution=r + 2,
        cube_idx=cubes,
        voxelgrid_vertices=points,
        scalar_field=_border(sdf, r + 1, 1),
        voxelgrid_colors=_border(args.get("voxelgrid_colors"), r + 1),
        **{k: _border(args.get(k), r) for k in ("alpha", "beta", "gamma_f")},
    )


@contextmanager
def guard_boundary(pipe):
    """Wrap just this inference call, including when a worker reuses the model."""
    decoder = pipe.models["slat_decoder_mesh"].mesh_extractor
    extract = decoder.mesh_extractor
    stats = {"exterior_layer": False}

    def guarded(**args):
        if needs_padding(args["scalar_field"], args["resolution"]):
            args = outside_layer(args)
            stats["exterior_layer"] = True
        return extract(**args)

    decoder.mesh_extractor = guarded
    try:
        yield stats
    finally:
        decoder.mesh_extractor = extract
