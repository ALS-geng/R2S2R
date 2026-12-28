"""Check all 24 axis rotations against camera depth and the observed silhouette."""

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from ..render import Renderer
from ..settings import ACCEPT, TABLE_BAND
from ..support_base import BASE_MARGIN, MAX_CUT_MM, supported_collision
from .optimizer import tensor


def refine(
    vertices,
    faces,
    center,
    rotations,
    t0,
    basis,
    normal,
    offset,
    renderer,
    valid,
    mask,
    depth_valid,
    depth,
    steps=800,
):
    # Rotate a shared unit template and optimize each orientation independently.
    rotation = torch.as_tensor(rotations, dtype=vertices.dtype, device=vertices.device)
    local = (vertices - center) @ rotation.transpose(-1, -2)
    faces = torch.as_tensor(faces, dtype=torch.int32, device=vertices.device).contiguous()
    target = valid * mask
    measured = depth_valid & valid & (mask > 0)
    q = vertices.new_zeros((len(rotation), 7))
    q[:, 3:6] = t0
    best = q.clone()
    losses = q.new_full((len(q),), float("inf"))
    optimizer = torch.optim.Adam([q.requires_grad_()], lr=0.003)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        c, s = q[:, 6].cos(), q[:, 6].sin()
        z, one = torch.zeros_like(c), torch.ones_like(c)
        yaw = torch.stack((c, -s, z, s, c, z, z, z, one), 1).reshape(-1, 3, 3)
        world = ((local * q[:, None, :3].exp()) @ yaw.transpose(1, 2)) @ basis.T + q[
            :, None, 3:6
        ]
        pred, camera_z, hard = renderer(world, faces)
        pv = pred * valid
        inter = pv * target
        iou = inter.sum((1, 2)) / (pv + target - inter).sum((1, 2)).clamp_min(1)
        both = measured & (hard > 0)
        r = torch.where(both, camera_z - depth, 0.0)
        dep = (torch.sqrt(1 + (r / 0.003).square()) - 1).sum((1, 2)) / both.sum(
            (1, 2)
        ).clamp_min(1)
        sd = world @ normal + offset
        loss = (
            4 * (1 - iou)
            + dep
            + (sd.amin(1) / 0.002).square()
            + (torch.relu(-sd) / 0.002).square().mean(1)
        )
        with torch.no_grad():
            better = loss < losses
            best = torch.where(better[:, None], q, best)
            losses = torch.where(better, loss, losses)
        loss.sum().backward()
        optimizer.step()
        with torch.no_grad():
            q[:, :3].clamp_(np.log(0.5), np.log(2.0))
    if not torch.isfinite(losses).all():
        raise RuntimeError("Missing finite orientation loss")
    k = int(losses.argmin())
    return k, best[k], losses.tolist(), local[k] + center, faces


def _valid_depth(view):
    """Depth residuals on the support plane would incorrectly fill a through-hole."""
    K, depth = view.K, view.depth
    v, u = np.indices(depth.shape)
    camera = np.stack(
        [(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth], -1
    )
    T = view.world_from_camera
    with np.errstate(invalid="ignore"):
        above = (camera @ T[:3, :3].T + T[:3, 3]) @ view.plane[:3] + view.plane[3] > TABLE_BAND
    return np.isfinite(depth) & (depth > 0) & above


def _yaw(angle):
    c, s = torch.cos(angle), torch.sin(angle)
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, o, s, c, o, o, o, one]).reshape(3, 3)


def refine_asset(asset, view, out):
    mesh = trimesh.load(asset["visual_mesh"], force="mesh", process=False)
    pose = np.array(asset["T_world_object"])
    normal, offset = view.plane[:3], float(view.plane[3])
    x = np.cross([0, 1.0, 0], normal)
    x /= np.linalg.norm(x)
    basis = np.c_[x, np.cross(normal, x), normal]
    local = (mesh.vertices @ pose[:3, :3].T) @ basis
    center = local.mean(0)
    rotations = Rotation.create_group("O").as_matrix()

    renderer = Renderer(view.K, view.mask.shape, np.linalg.inv(view.world_from_camera))
    vertices, faces = tensor(local), mesh.faces
    translation = tensor(pose[:3, 3] + basis @ center)
    B, origin = tensor(basis), tensor(center)
    mask = tensor(view.mask)
    valid = torch.tensor(~view.occluded, device="cuda")
    measured = torch.tensor(_valid_depth(view), device="cuda")
    depth = tensor(np.nan_to_num(view.depth))

    @torch.no_grad()
    def score(vertices, faces, params):
        shifted = (vertices - origin) * torch.exp(params[:3])
        world = (shifted @ _yaw(params[6]).T) @ B.T + params[3:6]
        silhouette, z, hard = renderer(world, faces)
        p, t = silhouette[0] * valid, mask * valid
        iou = (p * t).sum() / (p + t - p * t).sum().clamp_min(1)
        common = measured & valid & (hard[0] > 0) & (mask > 0)
        residual = (z[0] - depth)[common]
        return {
            "iou": float(1 - (1 - iou)),
            "depth_median_mm": float(residual.abs().median() * 1000)
            if residual.numel()
            else None,
        }

    start = vertices.new_zeros(7)
    start[3:6] = translation
    before = score(vertices, faces, start)
    k, params, losses, fitted, faces = refine(
        vertices,
        faces,
        origin,
        rotations,
        translation,
        B,
        tensor(normal),
        offset,
        renderer,
        valid,
        mask,
        measured,
        depth,
    )
    after = score(fitted, faces, params)
    after.update(orientation_chosen=k, final_loss=losses[k])
    median = after["depth_median_mm"]
    if not (
        after["iou"] >= before["iou"] - 1e-3
        and median is not None
        and median <= ACCEPT["depth_median_mm"]
    ):
        return asset

    # Bake the chosen orientation into local geometry. Keep the cavity registered.
    scale = np.exp(params[:3].cpu().numpy())
    yaw = _yaw(params[6].cpu()).numpy()
    table = np.eye(4)
    table[:3, :3] = Rotation.align_vectors([[0.0, 0.0, 1.0]], [normal])[0].as_matrix()
    table[2, 3] = offset

    def transform(part):
        coords = (part.vertices @ pose[:3, :3].T) @ basis
        oriented = (coords - center) @ rotations[k].T + center
        part.vertices = (((oriented - origin.cpu().numpy()) * scale) @ yaw.T) @ basis.T
        part.vertices = part.vertices @ table[:3, :3].T

    transform(mesh)
    cut_limit = 0.0 if asset["geometry_family"] == "box" else MAX_CUT_MM
    mesh, parts, cut, margin, _ = supported_collision(mesh, cut_limit)
    bottom = min(part.bounds[0, 2] for part in parts)
    if abs(bottom - mesh.bounds[0, 2]) > 1e-6:
        return asset

    adjusted = np.eye(4)
    adjusted[:3, 3] = params[3:6].cpu().numpy()
    adjusted = table @ adjusted
    adjusted[:3, :3] = np.eye(3)
    adjusted[2, 3] = -bottom
    adjusted = np.linalg.inv(table) @ adjusted
    out.mkdir(parents=True, exist_ok=True)
    mesh.export(out / "visual.ply")
    paths = []
    for i, part in enumerate(parts):
        path = out / f"collision-{i:03d}.ply"
        part.export(path)
        paths.append(str(path))
    if asset.get("containment_mesh"):
        cavity = trimesh.load(asset["containment_mesh"], force="mesh", process=False)
        transform(cavity)
        cavity.export(out / "containment.ply")
        asset["containment_mesh"] = str(out / "containment.ply")
    density = asset["mass_kg"] / asset["mesh_volume_m3"]
    volume = float(mesh.volume if mesh.is_watertight else mesh.convex_hull.volume)
    asset.update(
        visual_mesh=str(out / "visual.ply"),
        collision_parts=paths,
        collision_parts_volume_sum_m3=sum(float(part.volume) for part in parts),
        mesh_volume_m3=volume,
        mass_kg=volume * density,
        T_world_object_previous=asset["T_world_object"],
        T_world_object=adjusted.tolist(),
        local_bbox_dimensions_m=mesh.extents.tolist(),
        depth_fit={
            "before": before,
            "after": after,
            "dims_mm": (mesh.extents * 1000).tolist(),
            "flat_base_mm": cut,
            "needs_natural_settling": margin < BASE_MARGIN,
            "engine_base_margin_mm": None if margin == -1 else margin * 1000,
        },
    )
    return asset
