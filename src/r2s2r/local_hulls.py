import numpy as np
import torch
import trimesh
import warp as wp
from scipy.spatial import ConvexHull, QhullError


@wp.kernel
def classify(
    mesh_id: wp.uint64,
    coords: wp.array(dtype=wp.vec3),
    inside: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    hit = wp.mesh_query_point_sign_normal(mesh_id, coords[i], 1.0e5)
    inside[i] = int(hit.result and hit.sign < 0.0)


def occupancy(mesh, points):
    dev = "cuda:0"
    obj = wp.Mesh(
        points=wp.array(np.asarray(mesh.vertices), dtype=wp.vec3, device=dev),
        indices=wp.array(np.asarray(mesh.faces).ravel(), dtype=wp.int32, device=dev),
    )
    out = wp.zeros(len(points), dtype=wp.int32, device=dev)
    xyz = wp.array(points, dtype=wp.vec3, device=dev)
    wp.launch(classify, dim=len(points), inputs=[obj.id, xyz, out], device=dev)
    return out.numpy().astype(bool)


def hull(x):
    try:
        c = ConvexHull(x)
    except QhullError:
        return None
    if c.volume < 1e-13:
        return None
    f = c.simplices.copy()
    tri = x[f]
    flips = (
        np.einsum(
            "ij,ij->i",
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
            c.equations[:, :3],
        )
        < 0
    )
    f[flips] = f[flips, ::-1]
    a, b = np.unique(f.ravel(), return_inverse=True)
    return trimesh.Trimesh(x[a], b.reshape(-1, 3), process=False)


def local_parts(m, n=4):
    lo, hi = m.bounds
    step = hi - lo
    dims = np.ceil(step * n / step.max()).astype(int)
    cell = step / dims
    # Add interior lattice points to the exact surface vertices, sharing
    # inside points on cutting planes between adjacent cells.
    cells = np.indices(dims).reshape(3, -1).T
    offsets = np.indices((9, 9, 9)).reshape(3, -1).T / 8
    pts = (lo + cell * (cells[:, None, :] + offsets[None, :, :])).reshape(-1, 3)
    keep = occupancy(m, pts)
    v = np.asarray(m.vertices)
    label = np.clip(((v - lo) / cell).astype(int), 0, dims - 1)
    # Sample all edge crossings and share them between the two cells
    # at the cut. This protects narrow walls that slip between grid points.
    samples = [v, pts[keep]]
    groups = [
        np.ravel_multi_index(label.T, dims),
        np.repeat(np.arange(len(cells)), len(offsets))[keep],
    ]
    for axis in range(3):
        faces = np.asarray(m.faces)
        labels = label[:, axis][faces]
        split = faces[labels.max(1) != labels.min(1)]
        if not len(split):
            continue
        left, right = split.ravel(), np.roll(split, -1, axis=1).ravel()
        different = label[left, axis] != label[right, axis]
        left, right = left[different], right[different]
        low = np.minimum(label[left, axis], label[right, axis])
        high = np.maximum(label[left, axis], label[right, axis])
        for plane in range(1, dims[axis]):
            crossing = (low < plane) & (high >= plane)
            a, b = v[left[crossing]], v[right[crossing]]
            w = (lo[axis] + plane * cell[axis] - a[:, axis]) / (b[:, axis] - a[:, axis])
            q = a + (b - a) * w[:, None]
            target = np.clip(((q - lo) / cell).astype(int), 0, dims - 1)
            for j in (plane - 1, plane):
                target[:, axis] = j
                samples.append(q)
                groups.append(np.ravel_multi_index(target.T, dims))
    groups = np.concatenate(groups)
    x = np.vstack(samples).astype("f")
    cloud = torch.as_tensor(x, device="cuda")
    group = torch.as_tensor(groups, device="cuda")
    # Choose extrema in 64 directions independently for each occupied cell.
    k = np.arange(58)
    z = 1 - (k + 0.5) / 29
    r = np.sqrt(1 - z * z)
    a = 2.3999632297 * k
    axes = torch.as_tensor(
        np.vstack([np.eye(3), -np.eye(3), np.column_stack([r * np.cos(a), r * np.sin(a), z])]),
        device="cuda",
        dtype=torch.float32,
    )
    scores = cloud @ axes.T
    index = group[:, None].expand_as(scores)
    best = cloud.new_full((len(cells), len(axes)), -torch.inf)
    best.scatter_reduce_(0, index, scores, reduce="amax")
    idx = torch.arange(len(x), device="cuda", dtype=torch.int32)
    matches = torch.where(scores == best[group], idx[:, None], len(x))
    chosen = idx.new_full(best.shape, len(x))
    chosen.scatter_reduce_(0, index, matches, reduce="amin")
    parts = []
    for indices in chosen.cpu().numpy():
        valid = np.unique(indices[indices < len(x)])
        if len(valid) < 4:
            continue
        h = hull(x[valid].astype(float))
        if h is not None:
            parts.append(h)
    if not parts or abs(min(p.bounds[0, 2] for p in parts) - lo[2]) > 1.0e-6:
        raise ValueError("lost support")
    return parts
