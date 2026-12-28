"""Align geometric and predicted orientations with limited aspect change."""

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

MAX_AXIS_RATIO = 1.10  # Maximum relative stretch, including the later uniform retry.


def sam_camera_rotation(quaternion):
    """Map the saved local z-up mesh to the optical (right/down/forward) frame."""
    if quaternion is None:
        return None
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        return None
    # SAM's get_mesh undoes to_glb's axis change, just like generate.py.
    # compose_transform then right-multiplies row vertices by quaternion_to_matrix.
    # Our transforms use columns. A crop/resize changes K but not the camera axes.
    row_rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    return np.diag([-1.0, -1.0, 1.0]) @ row_rotation.T


def _limit_scale(logs):
    """Project a batch of log-scale updates after each optimizer step."""
    mean = logs.mean(1, keepdim=True).clamp(np.log(0.5), np.log(2.0))
    delta = logs - logs.mean(1, keepdim=True)
    limit = 0.5 * np.log(MAX_AXIS_RATIO)
    return mean + delta * (limit / delta.abs().amax(1, keepdim=True).clamp_min(limit))


def footprint(points):
    (x, y), (length, width), angle = cv2.minAreaRect(np.array(points[:, :2], np.float32))
    if width > length:
        angle += 90
        length, width = width, length
    yaw = np.deg2rad((angle + 90) % 180 - 90)
    return np.array([x, y]), np.array([length, width]), float(yaw)


def tensor(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32, device="cuda")


def rotation(angles):
    """Z-Y-X Euler rotations, evaluated in parallel."""
    x, y, z = angles.unbind(1)
    a, b, c = x.cos(), y.cos(), z.cos()
    i, j, k = x.sin(), y.sin(), z.sin()
    return torch.stack(
        (
            c * b,
            c * j * i - k * a,
            c * j * a + k * i,
            k * b,
            k * j * i + c * a,
            k * j * a - c * i,
            -j,
            b * i,
            b * a,
        ),
        1,
    ).view(-1, 3, 3)


def align(
    mesh,
    pts,
    table_z,
    render,
    mask,
    depth,
    valid,
    steps,
    *,
    predicted_rotation=None,
    return_initial=False,
):
    # The 24 geometric hypotheses share a footprint yaw. Cancel it for SAM's
    # independent prediction so decode(0) keeps the network's actual direction.
    source = trimesh.bounds.oriented_bounds(mesh, angle_digits=1)[0][:3, :3]
    axes = Rotation.create_group("O").as_matrix() @ source
    center, extent, yaw = footprint(pts)
    yaw_matrix = Rotation.from_euler("z", yaw).as_matrix()
    if predicted_rotation is not None:
        axes = np.vstack((axes, (yaw_matrix.T @ predicted_rotation)[None]))
    height = np.quantile(pts[:, 2], 0.995) - table_z
    dim = np.r_[extent, height]
    init = tensor(axes)
    v = tensor(mesh.vertices)
    f = torch.as_tensor(mesh.faces.copy(), dtype=torch.int32, device=v.device).contiguous()
    local = v @ init.transpose(1, 2)
    midpoint = (local.amin(1) + local.amax(1)) / 2
    ratios = tensor(dim) / (local.amax(1) - local.amin(1)).clamp_min(1e-6)
    # An occluded extent need not equal the full width of the generated object.
    unit_scale = ratios.median(1, keepdim=True).values.clamp_min(1e-6)
    norm = (local - midpoint[:, None]) * unit_scale[:, None]
    base = tensor(yaw_matrix)
    xy = tensor(center)
    target = tensor(mask)
    obs = tensor(np.nan_to_num(depth))
    measured = torch.as_tensor(valid.copy(), device=v.device)
    q = v.new_zeros((len(axes), 8), requires_grad=True)
    optimizer = torch.optim.Adam([q], lr=0.023)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00015)
    losses = q.new_full((len(axes),), float("inf"))
    best = q.detach().clone()

    def decode(q):
        scale = q[:, :3].exp()
        rot = base @ rotation(q[:, 5:])
        relative = (norm * scale[:, None, :]) @ rot.transpose(1, 2)
        t = torch.cat((xy + 0.06 * q[:, 3:5], table_z - relative[:, :, 2:3].amin(1)), 1)
        return relative + t[:, None], scale, rot, t

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        w, _, _, _ = decode(q)
        pred, zpred, hard = render(w, f)
        inter = (pred * target).sum((1, 2))
        overlap = inter / (pred.sum((1, 2)) + target.sum() - inter).clamp_min(1)
        both = measured & (hard > 0)
        residual = torch.where(both, zpred - obs, 0.0)
        depth_loss = ((1 + (residual / 0.003).square()).sqrt() - 1).sum((1, 2)) / both.sum(
            (1, 2)
        ).clamp_min(1)
        # Penalize implausible aspect distortions when a surface is invisible.
        log_scale = torch.log(unit_scale) + q[:, :3]
        prior = (log_scale - log_scale.mean(1, keepdim=True)).square().mean(1)
        loss = 4 * (1 - overlap) + depth_loss + 0.18 * prior
        with torch.no_grad():
            best = torch.where((loss < losses)[:, None], q, best)
            losses = torch.minimum(loss, losses)
        loss.sum().backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            q[:, :3] = _limit_scale(q[:, :3])
    k = int(losses.argmin())

    def matrix_for(params):
        _, scale, rot, t = decode(params)
        linear = rot[k] @ torch.diag((scale * unit_scale)[k])
        matrix = np.eye(4)
        matrix[:3, :3] = linear.cpu().numpy() @ axes[k]
        # midpoint is already in the rotated axis frame.
        matrix[:3, 3] = (t[k] - linear @ midpoint[k]).cpu().numpy()
        return matrix

    result = (matrix_for(best), k, float(losses[k]))
    if not return_initial:
        return result
    return (*result, matrix_for(torch.zeros_like(best)))


def read_mesh(path):
    # Keep the principal connected component to avoid disconnected SAM specks.
    src = trimesh.load(path, force="mesh", process=False)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(src.faces)
    edges = coo_matrix(
        (
            np.ones(len(faces) * 2, np.uint8),
            (faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel()),
        ),
        shape=(len(src.vertices),) * 2,
    )
    n, labels = connected_components(edges, directed=False)
    if n > 1:
        src.update_faces(labels[faces[:, 0]] == np.bincount(labels).argmax())
        src.remove_unreferenced_vertices()
    if len(src.faces) < 40000:
        return src
    clean = src.simplify_quadric_decimation(face_count=40000)
    if src.visual.kind == "vertex":
        _, index = src.kdtree.query(clean.vertices)
        clean.visual.vertex_colors = src.visual.vertex_colors[index]
    return clean
