"""Constrained sizes and separate support poses for one family in a single view."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..settings import ACCEPT
from .optimizer import metric_scale, scale_dof, tensor


def canonical(family, report):
    """Put equivalent box axes in the same order without moving the object centre."""
    dims = np.asarray(report["scale"])
    pose = np.asarray(report["T_world_object"])
    rot = pose[:3, :3]
    centre = pose[:3, 3] + 0.5 * dims[2] * rot[:, 2]
    if family in ("box", "rectangular-hollow"):
        # The vessel opening fixes Z. A solid cuboid can rest on any of its faces.
        count = 3 if family == "box" else 2
        order = np.arange(3)
        order[:count] = np.argsort(-dims[:count], kind="stable")
        dims, rot = dims[order], rot[:, order].copy()
        if np.linalg.det(rot) < 0:
            rot[:, 0] *= -1
    return dims, rot, centre


def _support_rotation(mesh, dims, rotation, normal):
    """Seat the downward-facing facet while retaining the predicted heading."""
    normals = np.asarray(mesh.face_normals) / dims
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    world = normals @ rotation.T
    bottom = world[np.argmin(world @ normal)]
    correction = Rotation.align_vectors([-normal], [bottom])[0].as_matrix()
    return correction @ rotation


def place(vertices, log_size, poses, rotations, centres, basis, offset):
    """The size tensor has no instance axis. XY offsets and headings are independent."""
    scale = metric_scale(log_size)
    c, s = poses[:, 2].cos(), poses[:, 2].sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    yaw = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), 1).reshape(-1, 3, 3)
    R = basis @ yaw @ basis.T @ rotations
    relative = (vertices * scale) @ R.transpose(1, 2)
    t = centres + poses[:, :2] @ basis[:, :2].T - 0.5 * scale[2] * R[:, :, 2]
    n = basis[:, 2]
    gap = (relative @ n).amin(1) + t @ n + offset
    t = t - gap[:, None] * n
    return relative + t[:, None], scale, R, t


def fit_dimensions(family, mesh, views, initial, steps=800):
    """Joint RGB-D fit. All members either use the same update or keep the same seed."""
    from ..render import Renderer
    from .refine import _valid_depth

    camera = views[0]
    for view in views[1:]:
        if view.mask.shape != camera.mask.shape or not all(
            np.allclose(getattr(view, field), getattr(camera, field))
            for field in ("K", "world_from_camera", "plane")
        ):
            raise ValueError("Shared size requires the same calibrated frame and support")
    renderer = Renderer(camera.K, camera.mask.shape, np.linalg.inv(camera.world_from_camera))
    normal, offset = camera.plane[:3], float(camera.plane[3])
    basis = Rotation.align_vectors([normal], [[0, 0, 1]])[0].as_matrix()
    sizes, rotations, centres = zip(*(canonical(family, r) for r in initial), strict=True)
    seed = np.median(sizes, axis=0)
    if not np.isfinite(seed).all() or np.any(seed <= 0):
        raise ValueError("Invalid metric dimensions")
    rotations = [_support_rotation(mesh, seed, r, normal) for r in rotations]
    fixed = tensor(rotations), tensor(centres), tensor(basis), offset
    vertices = tensor(mesh.vertices)
    faces = torch.tensor(mesh.faces.copy(), device=vertices.device, dtype=torch.int32)
    valid = tensor([~v.occluded for v in views]).bool()
    target = tensor([v.mask for v in views]) * valid
    measured = tensor([_valid_depth(v) for v in views]).bool() & (target > 0)
    depth = tensor([np.nan_to_num(v.depth) for v in views])
    dof = scale_dof(family)
    packed = seed[[0, 2]] if dof == 2 else seed[:dof]
    log_seed = tensor(np.log(packed))
    delta = torch.zeros_like(log_seed, requires_grad=True)
    pose = vertices.new_zeros((len(views), 3), requires_grad=True)

    def evaluate(change, xy_yaw):
        world, scale, R, t = place(vertices, log_seed + change, xy_yaw, *fixed)
        mask, z, hard = renderer(world, faces)
        p = mask * valid
        inter = (p * target).sum((1, 2))
        iou = inter / ((p + target).sum((1, 2)) - inter).clamp_min(1)
        both = measured & (hard > 0)
        residual = torch.where(both, z - depth, 0.0)
        dep = ((1 + (residual / 0.003).square()).sqrt() - 1).sum((1, 2))
        loss = 4 * (1 - iou) + dep / both.sum((1, 2)).clamp_min(1)
        return loss, iou, residual, both, scale, R, t

    def summarize(state):
        loss, iou, residual, both = state[:4]
        metrics = []
        for i in range(len(views)):
            error = residual[i][both[i]].abs()
            metrics.append(
                {
                    "loss": float(loss[i]),
                    "iou": float(iou[i]),
                    "depth_median_mm": float(error.median() * 1000) if error.numel() else None,
                }
            )
        return metrics

    # Only one objective and one checkpoint for the entire group, including its poses.
    optimizer = torch.optim.Adam([delta, pose], lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    best = delta.new_tensor(float("inf"))
    shared, separate = delta.detach().clone(), pose.detach().clone()
    with torch.no_grad():
        start = evaluate(shared, separate)
        before = summarize(start)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        objective = evaluate(delta, pose)[0].mean()
        with torch.no_grad():
            improved = objective < best
            shared = torch.where(improved, delta, shared)
            separate = torch.where(improved, pose, separate)
            best = torch.minimum(best, objective)
        objective.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            delta.clamp_(np.log(0.5), np.log(2.0))
    if not torch.isfinite(best):
        raise ValueError("Non-finite dimension fit")
    with torch.no_grad():
        proposed = evaluate(shared, separate)
        after = summarize(proposed)
    accepted = all(
        b["iou"] >= a["iou"] - 0.001
        and b["depth_median_mm"] is not None
        and b["depth_median_mm"] <= ACCEPT["depth_median_mm"]
        for a, b in zip(before, after, strict=True)
    )
    final = proposed if accepted else start
    losses, _, _, _, scale, R, t = final
    reports = []
    for i, first in enumerate(initial):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R[i].cpu().numpy(), t[i].cpu().numpy()
        reports.append(
            {
                "T_world_object": T.tolist(),
                "scale": scale.cpu().tolist(),
                "loss": float(losses[i]),
                "independent_fit": first,
                "dimension_dof": dof,
                "median_seed_m": seed.tolist(),
                "proposed_scale_m": proposed[4].cpu().tolist(),
                "refinement_accepted": accepted,
                "before": before[i],
                "proposed": after[i],
            }
        )
    return reports
