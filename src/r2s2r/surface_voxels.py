"""Dense, bounded-memory surface sampling for small reconstruction grids."""

import numpy as np
import trimesh


def voxel_grid(mesh, pitch):
    """Use half-pitch edge subdivision without building a subdivided mesh.

    The sampled set is the original face vertices plus three edge midpoints
    for each split. Repeated samples set the same bit, so neither an edge
    index nor a sort of the occupied voxel coordinates is needed.
    """
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected a positive voxel pitch")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if not len(faces):
        raise ValueError("Surface sampling needs faces")
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    hits = np.rint(vertices[used] / pitch).astype(np.int64)
    origin = hits.min(0)
    shape = hits.max(0) - origin + 1
    if np.prod(shape, dtype=float) > 256**3:
        return mesh.voxelized(pitch)
    grid = np.zeros(shape, dtype=bool)
    grid[tuple((hits - origin).T)] = True

    def distance(a, b):
        d = a - b
        return np.sqrt((d * d).sum(axis=1))

    def split(a, b, c, level):
        longest = np.maximum.reduce((distance(a, b), distance(b, c), distance(c, a)))
        mask = longest > pitch * 0.5
        if not mask.any():
            return
        if level == 10:
            raise ValueError("Too many subdivision steps")
        a, b, c = a[mask], b[mask], c[mask]
        p, q, r = (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5
        for v in (p, q, r):
            grid[tuple((np.rint(v / pitch).astype(np.int64) - origin).T)] = True
        # Each child has half the edge lengths. Recheck the threshold band
        # in the children to allow for rounding of the midpoint coordinates.
        keep = longest[mask] >= pitch - tolerance
        if keep.any():
            a, b, c, p, q, r = (x[keep] for x in (a, b, c, p, q, r))
            for x, y, z in ((a, p, r), (p, b, q), (r, q, c), (p, q, r)):
                split(x, y, z, level + 1)

    tolerance = 16 * np.finfo(float).eps * max(pitch, np.abs(mesh.bounds).max())
    for start in range(0, len(faces), 65536):
        a, b, c = (vertices[idx] for idx in faces[start : start + 65536].T)
        split(a, b, c, 0)
    matrix = trimesh.transformations.scale_and_translate(scale=pitch, translate=origin * pitch)
    return trimesh.voxel.VoxelGrid(grid, transform=matrix)


def _cuda_closed(mesh, pitch):
    """Return the padded closed surface and the unpadded grid transform."""
    import torch
    from torch.nn import functional as F

    if not len(mesh.faces) or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Surface sampling needs faces and positive pitch")
    vertices = torch.as_tensor(np.asarray(mesh.vertices), device="cuda", dtype=torch.float64)
    faces = torch.as_tensor(np.asarray(mesh.faces), device="cuda", dtype=torch.long)
    # Use double precision division for half-to-even voxel rounding.
    scale = torch.tensor(pitch, device="cuda", dtype=torch.float64)
    hits = (vertices / scale).round().long()
    used = torch.zeros(len(vertices), dtype=torch.bool, device="cuda")
    used[faces] = True
    hits = hits[used]
    origin = hits.amin(0)
    shape = (hits.amax(0) - origin + 1).tolist()
    if np.prod(shape, dtype=float) > 256**3:
        return None
    grid = torch.zeros(shape, device="cuda", dtype=torch.bool)
    grid[tuple((hits - origin).T)] = True
    tolerance = 16 * np.finfo(float).eps * max(pitch, np.abs(mesh.bounds).max())
    for batch in faces.split(131072):
        triangles = vertices[batch]
        for level in range(11):
            delta = triangles - triangles.roll(1, dims=1)
            longest = (delta * delta).sum(2).amax(1).sqrt()
            mask = longest > pitch * 0.5
            selected = triangles[mask]
            if not len(selected):
                break
            if level == 10:
                raise ValueError("Too many subdivision steps")
            mid = (selected + selected.roll(-1, dims=1)) * 0.5
            coords = (mid.reshape(-1, 3) / scale).round().long() - origin
            grid[tuple(coords.T)] = True
            keep = longest[mask] >= pitch - tolerance
            parents = selected[keep]
            if not len(parents):
                break
            if len(parents) > 262144:
                return None  # depth-first CPU traversal bounds temporary storage
            mids = mid[keep]
            corners = torch.stack((parents, mids, mids.roll(1, dims=1)), dim=2)
            triangles = torch.cat((corners.reshape(-1, 3, 3), mids))

    # Two 3x3x3 dilations then two erosions equal one separable width-5
    # pass in each direction. Four empty boundary voxels avoid edge effects.
    x = F.pad(grid.float()[None, None], (4,) * 6)
    for _ in range(2):
        for axis in range(3):
            kernel, pad = [1] * 3, [0] * 3
            kernel[axis], pad[axis] = 5, 2
            x = F.max_pool3d(x, kernel, stride=1, padding=pad)
        x = 1 - x
    transform = trimesh.transformations.scale_and_translate(
        scale=pitch, translate=origin.cpu().numpy() * pitch
    )
    return x[0, 0].bool().cpu().numpy(), transform


def filled_grid(mesh, pitch, *, cuda=None):
    """Sample and close on an already initialized GPU, then fill connected cavities."""
    import sys

    from scipy import ndimage

    torch = sys.modules.get("torch")
    if cuda is None:
        cuda = torch is not None and torch.cuda.is_initialized()
    output = None
    if cuda:
        import torch

        try:
            output = _cuda_closed(mesh, pitch)
        except torch.cuda.OutOfMemoryError:
            pass
    if output is None:
        vox = voxel_grid(mesh, pitch)
        closed = ndimage.binary_closing(
            np.pad(vox.matrix, 4), structure=np.ones((3, 3, 3)), iterations=2
        )
        transform = vox.transform
    else:
        closed, transform = output
    return ndimage.binary_fill_holes(closed), transform
