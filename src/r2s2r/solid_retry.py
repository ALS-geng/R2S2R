"""Refit the solid in its existing support frame. Never relax the original full-frame gate."""

from pathlib import Path

import numpy as np
import trimesh

MIN_RETRY_IOU = 0.90
SHORT_SEARCH_IOU = 0.95
RETRY_STEPS = 96


def refine(mesh, body, gate, K, Tw, target, valid, measured, depth, steps=RETRY_STEPS):
    import torch

    from .fit_irregular import rotation
    from .reconstruct import crop
    from .render import Renderer
    from .settings import ACCEPT

    roi = crop(target, 40)
    rt = K.copy()
    rt[:2, 2] -= [roi[1].start, roi[0].start]
    render = Renderer(rt, target[roi].shape, np.linalg.inv(Tw))
    full = Renderer(K, target.shape, np.linalg.inv(Tw))

    def to(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    tv = to(target) * valid
    v = to(mesh.vertices)
    f = torch.as_tensor(np.array(mesh.faces), dtype=torch.int32, device="cuda")
    pose = to(np.asarray(body["pose"]))
    bottom = v[:, 2].min()
    weights = to([4, 32, 256, 2048])
    # A single scale preserves the axis ratio bound from the first fit, even
    # when the local solid axes differ from the original mesh's axes.
    q = torch.zeros((len(weights), 6), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([q], lr=0.009)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)

    def decode(q):
        R = rotation(q[:, 3:])
        M = R * q[:, :1, None].exp()
        xyz = v @ M.transpose(1, 2)
        t = torch.cat((q[:, 1:3] * 0.08, bottom - xyz[:, :, 2].amin(1, keepdim=True)), 1)
        return (xyz + t[:, None, :]) @ pose[:3, :3].T + pose[:3, 3], M, t

    def terms(xyz, cam, cut):
        pred, z, hard = cam(xyz, f)
        pv = pred * valid[cut]
        gt = tv[cut]
        both = measured[cut] & (hard > 0)
        iou = (pv * gt).sum((1, 2)) / (pv + gt - pv * gt).sum((1, 2)).clamp_min(1)
        r = torch.where(both, z - depth[cut], 0.0)
        dep = (torch.sqrt(1 + (r / 0.003).square()) - 1).sum((1, 2)) / both.sum(
            (1, 2)
        ).clamp_min(1)
        return iou, dep, both, r

    snapshots = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        xyz, _, _ = decode(q)
        iou, dep, _, _ = terms(xyz, render, roi)
        cost = weights * (1 - iou) + dep + 0.2 * q.square().sum(1)
        if step % 5 == 0 or step == steps - 1:
            snapshots.append(q.detach().clone())
        cost.sum().backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            q.clamp_(-0.12, 0.12)
    best = None
    with torch.no_grad():
        for z in torch.cat(snapshots).split(12):
            xyz, M, t = decode(z)
            iou, dep, both, r = terms(xyz, full, np.s_[:, :])
            for i in range(len(z)):
                if float(iou[i]) < max(0.5, gate["before"]["iou"] - 0.001):
                    continue
                err = r[i][both[i]].abs()
                if err.numel() < 50:
                    continue
                mm = float(err.median() * 1000)
                if not np.isfinite(mm) or mm > ACCEPT["depth_median_mm"]:
                    continue
                score = float(4 * (1 - iou[i]) + dep[i] + 0.2 * z[i].square().sum())
                if not np.isfinite(score):
                    continue
                if best is None or score < best["score"]:
                    best = {
                        "score": score,
                        "linear": M[i].cpu().numpy().astype(float).tolist(),
                        "shift": t[i].cpu().numpy().astype(float).tolist(),
                        "after": {
                            "iou": float(iou[i]),
                            "depth_pixels": err.numel(),
                            "depth_median_mm": mm,
                        },
                    }
    return best


def anchor(mesh, parts):
    """Keep the measured support vertex in the closest convex part."""
    if not parts:
        raise ValueError("Missing collision parts")
    z = mesh.bounds[0, 2]
    points = np.asarray(mesh.vertices)
    zmin = min(p.bounds[0, 2] for p in parts)
    if abs(zmin - z) <= 1e-6:
        return parts
    limit = min(0.001, float(max(mesh.extents)) / 128)
    if abs(zmin - z) > limit:
        raise ValueError("support outside voxel")
    point = points[points[:, 2].argmin()]
    # Distance to the closest point of the real component, not its AABB.
    from trimesh.proximity import closest_point_naive

    nearest = []
    for p in parts:
        if p.bounds[0, 2] > z + limit:
            nearest.append(float("inf"))
            continue
        nearest.append(closest_point_naive(p, point[None])[1][0])
    if min(nearest) > limit:
        raise ValueError("no adjacent part")
    out = []
    for idx, p in enumerate(parts):
        if p.bounds[0, 2] < z or idx == np.argmin(nearest):
            v = np.array(p.vertices)
            v[:, 2] = np.maximum(v[:, 2], z)
            if idx == np.argmin(nearest):
                v = np.vstack((v, point))
            p = trimesh.convex.convex_hull(v)
            if not p.is_volume:
                raise ValueError("invalid anchor")
        out.append(p)
    return out


def transform(mesh, correction, destination):
    # Use the high-resolution solid and preserve its height above the support plane.
    bottom = mesh.bounds[0, 2]
    mesh.vertices = mesh.vertices @ np.asarray(correction["linear"]).T + correction["shift"]
    dz = bottom - mesh.bounds[0, 2]
    mesh.vertices[:, 2] += dz
    if not mesh.is_volume or mesh.volume <= 0:
        raise ValueError("Invalid adjusted solid")
    np.savez(
        destination,
        vertices=mesh.vertices,
        faces=mesh.faces,
        colors=mesh.visual.vertex_colors,
    )

    change = np.eye(4)
    change[:3, :3] = correction["linear"]
    change[:3, 3] = correction["shift"]
    change[2, 3] += dz
    return change


def stable(asset, scene, simulate):
    """Check a private copy using the CPU rest solver. Scene settling still runs later."""
    from copy import deepcopy
    from tempfile import TemporaryDirectory

    probe = {
        "objects": [deepcopy(asset)],
        "physics_material": scene["physics_material"],
        "table_observation": scene["table_observation"],
    }
    with TemporaryDirectory() as tmp:
        files = []
        for index, path in enumerate(asset["collision_parts"]):
            part = trimesh.load(path, force="mesh", process=False)
            dest = Path(tmp) / f"part-{index}.obj"
            part.export(
                dest,
                include_color=False,
                include_texture=False,
                include_normals=False,
                digits=12,
            )
            files.append(dest)
        simulate(probe, [files], propose=True)
        (after,) = simulate(probe, [files])
    delta = np.asarray(probe["objects"][0]["T_world_object"]) - np.asarray(
        asset["T_world_object"]
    )
    mesh = trimesh.load(asset["visual_mesh"], force="mesh", process=False)
    drift = np.linalg.norm(mesh.vertices @ delta[:3, :3].T + delta[:3, 3], axis=1)
    return bool(after["passed"] and drift.max() <= 0.003)


class CollisionTrial:
    """One solid, one decomposition budget. Check every changed collider before publishing."""

    def __init__(self, adjusted, screen, *, allow_short=True, partition=None, image_iou=0.0):
        self.partition = partition
        self.adjusted = adjusted
        self.screen = screen
        self.allow_short = allow_short
        self.image_iou = image_iou
        self.short = False
        self.repaired = False
        self.iterations = None

    def decompose(self, mesh):
        from .collision import decompose
        from .support_base import BASE_MARGIN, base_margin

        # A one-voxel footprint is only a budget heuristic. The exported
        # support plane and the static checks retain their original tolerances.
        band = min(0.001, max(mesh.extents) / 128)
        self.short = self.allow_short and (
            self.adjusted
            or base_margin([mesh], mesh.bounds[0, 2] + band)
            >= BASE_MARGIN + 0.05 * np.linalg.norm(mesh.extents)
        )
        # Strong silhouette agreement can reduce search on an unmodified
        # candidate. Keep the existing independent retry/probe decision.
        confident = self.allow_short and self.image_iou >= SHORT_SEARCH_IOU
        self.iterations = 10 if self.short or confident else 100
        search = self.partition.fast if self.partition is not None else decompose
        raw = search(mesh, mcts_iterations=self.iterations)
        parts = anchor(mesh, raw)
        self.repaired = parts is not raw
        return parts

    def admit(self, obj):
        if not (self.adjusted or self.repaired or self.short):
            if self.iterations is not None:
                obj["fit"]["coacd_iterations"] = self.iterations
            return
        if not self.screen(obj):
            raise ValueError("Local retry failed static check")
        obj["fit"].update(
            solid_retry_steps=RETRY_STEPS if self.adjusted else 0,
            support_repaired=self.repaired,
            coacd_iterations=self.iterations,
        )
