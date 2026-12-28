"""Estimate scale and pose from silhouette, visible extent, depth and support."""

import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def pose_seeds(points, plane, hollow):
    """Seed up to forty poses from table yaw and the observed footprint."""
    normal = plane[:3]
    base = Rotation.align_vectors([normal], [[0, 0, 1]])[0].as_matrix()
    footprint = (points @ base)[:, :2].astype(np.float32)
    angle = np.deg2rad(cv2.minAreaRect(footprint)[2])
    yaws = [*(np.arange(16) * 2 * np.pi / 16), *(angle + np.arange(4) * np.pi / 2)]
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0, 1)])
    seeds = []
    for yaw in yaws:
        for flip in (0, np.pi) if hollow else (0,):
            rotation = base @ (
                Rotation.from_euler("z", yaw).as_matrix()
                @ Rotation.from_euler("x", flip).as_matrix()
            )
            local = points @ rotation
            low, high = local.min(0), local.max(0)
            scale = np.maximum(high - low, 0.005)
            unit = normal / np.linalg.norm(normal)
            if abs(rotation[:, 2] @ unit) > 0.95:
                scale[2] = max(float((points @ unit + plane[3]).max()), 0.005)
            position = ((low + high) / 2 - [0, 0, scale[2] / 2]) @ rotation.T
            gap = ((corners * scale @ rotation.T + position) @ unit + plane[3]).min()
            position -= unit * gap
            seeds.append(
                (
                    scale,
                    position,
                    rotation,
                    0.5 * scale,
                    3 * scale,
                    position - 2 * scale,
                    position + 2 * scale,
                )
            )
    return seeds


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")


def rotation(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    return torch.matrix_exp(skew)


def expanded_bounds(x, low, high):
    fraction = (x - low) / (high - low).clamp_min(1e-8)
    hits = ((fraction < 0.02) | (fraction > 0.98)) & ((high - low) > 1e-8)
    hits[:, -3:] = False  # Never extend the axis-angle bounds.
    span = high - low
    return (
        hits,
        torch.where(hits & (fraction < 0.02), low - span, low),
        torch.where(hits & (fraction > 0.98), high + span, high),
    )


def scale_dof(shape_family):
    """Count independent metric dimensions of a unit template."""
    if shape_family == "cube":
        return 1
    if shape_family in ("cylinder", "round-hollow") or (shape_family or "").startswith(
        "regular-polygon-prism-"
    ):
        return 2
    return 3


def _log_dimensions(scale, dof):
    """Reduce the seed and its metric bounds using the same monotone map."""
    if dof == 1:
        return np.log([np.median(scale)])
    if dof == 2:
        return np.log([np.median(scale[:2]), scale[2]])
    return np.log(scale)


def metric_scale(log_dimensions):
    """Expand independent log dimensions to XYZ, including inside the loss."""
    values = log_dimensions.exp()
    if values.shape[-1] == 1:
        return values.expand(*values.shape[:-1], 3)
    if values.shape[-1] == 2:
        return torch.cat((values[..., :1], values), dim=-1)
    return values


class Optimizer:
    def __init__(self, mesh, obs, hollow, *, shape_family=None):
        from ..render import Renderer

        self.dof = scale_dof(shape_family)
        self.vertices = tensor(mesh.vertices)
        self.faces = np.asarray(mesh.faces)
        self.renderer = Renderer(obs.K, obs.mask.shape, np.linalg.inv(obs.world_from_camera))
        self.target = tensor(obs.mask)
        self.valid = torch.tensor(~obs.occluded, device="cuda")
        self.depth = tensor(np.nan_to_num(obs.depth))
        valid = np.isfinite(obs.depth) & (obs.depth > 0)
        if hollow:
            valid &= ~obs.table
        self.depth_valid = torch.tensor(valid, device="cuda")
        self.plane = tensor(obs.plane)
        self.plane /= torch.linalg.norm(self.plane[:3])
        self.points = tensor(obs.points)

    def geometry(self, x, initial):
        scaled = self.vertices[None] * metric_scale(x[:, None, :-6])
        R = rotation(x[:, -3:]) @ initial
        world = torch.einsum("bvi,bji->bvj", scaled, R) + x[:, None, -6:-3]
        return world, scaled, R

    def objective(self, x, initial):
        world, scaled, R = self.geometry(x, initial)
        silhouette, z, hard = self.renderer(world, self.faces)
        p, t = silhouette * self.valid, self.target * self.valid
        intersection = (p * t).sum((1, 2))
        union = (p + t - p * t).sum((1, 2))
        mask_loss = 1 - intersection / union.clamp_min(1)

        # Only penalize matter in front of the measured surface in this stage.
        valid = self.depth_valid[None] & self.valid[None] & (hard > 0)
        front = torch.relu(self.depth[None] - z) / 0.005
        residual = torch.where(valid, torch.sqrt(1 + front.square()) - 1, 0)
        depth = residual.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
        signed = world @ self.plane[:3] + self.plane[3]
        contact = (signed.amin(1) / 0.005).square() + torch.relu(-signed / 0.005).square().mean(
            1
        )
        local = torch.einsum("bpi,bij->bpj", self.points[None] - x[:, None, -6:-3], R)
        outside = torch.relu(scaled.amin(1)[:, None] - local) + torch.relu(
            local - scaled.amax(1)[:, None]
        )
        extent = (outside / 0.005).square().mean((1, 2))
        return mask_loss + depth + contact + extent

    def descend(self, x, initial, low, high):
        x = x.detach().requires_grad_(True)
        adam = torch.optim.Adam([x], lr=0.004)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, 500, eta_min=0.00005)
        best = x.new_full((len(x),), float("inf"))
        positions = x.detach().clone()

        def evaluate(q):
            loss = self.objective(q, initial)
            with torch.no_grad():
                better = loss < best
                best[better] = loss[better]
                positions[better] = q[better]
            loss.sum().backward()
            return loss.sum()

        for _ in range(500):
            adam.zero_grad()
            evaluate(x)
            adam.step()
            schedule.step()
            with torch.no_grad():
                x.clamp_(low, high)

        x = positions.clone().requires_grad_(True)
        polish = torch.optim.LBFGS(
            [x], lr=0.5, max_iter=80, history_size=20, line_search_fn="strong_wolfe"
        )

        def closure():
            polish.zero_grad()
            return evaluate(torch.maximum(torch.minimum(x, high), low))

        polish.step(closure)
        return positions, best

    @torch.no_grad()
    def polish(self, x, best, initial, low, high):
        """Refine the two most promising seeds with a bounded derivative-free search."""
        for i in np.argsort(best.cpu().numpy())[:2]:

            def loss(v, i=i):
                return float(self.objective(tensor(v[None]), initial[i : i + 1])[0])

            result = minimize(
                loss,
                x[i].cpu().numpy(),
                method="Powell",
                bounds=list(zip(low[i].cpu().numpy(), high[i].cpu().numpy(), strict=False)),
                options={"maxiter": 60, "maxfev": 3000, "ftol": 1e-6, "xtol": 1e-5},
            )
            if result.fun < float(best[i]):
                x[i] = tensor(result.x)
                best[i] = result.fun

    def fit(self, seeds, *, allow_expand=True):
        # All solvers operate on the same reduced dimensions followed by 6 pose values.
        def pack(scale, translation, angle):
            return np.r_[_log_dimensions(scale, self.dof), translation, [angle] * 3]

        start = tensor([pack(s, t, 0) for s, t, *_ in seeds])
        initial = tensor([seed[2] for seed in seeds])
        low = tensor([pack(s[3], s[5], -np.pi) for s in seeds])
        high = tensor([pack(s[4], s[6], np.pi) for s in seeds])
        x, best = self.descend(start, initial, low, high)
        hits, wider_low, wider_high = expanded_bounds(x, low, high)
        expanded = allow_expand and bool(hits.any())
        if expanded:
            old, low, high = x.clone(), wider_low, wider_high
            x, best = self.descend(x, initial, low, high)
            with torch.no_grad():
                previous = self.objective(old, initial)
                keep = previous < best
                x[keep], best[keep] = old[keep], previous[keep]

        self.polish(x, best, initial, low, high)
        # Powell can reach a previously untouched bound. Allow one expansion overall.
        hits, wider_low, wider_high = expanded_bounds(x, low, high)
        with torch.no_grad():
            _, _, R = self.geometry(x, initial)
            losses = self.objective(x, initial)
        if allow_expand and not expanded and hits.any():
            continuation = [
                (
                    metric_scale(q[:-6]).cpu().tolist(),
                    q[-6:-3].cpu().tolist(),
                    r.cpu().tolist(),
                    metric_scale(lo[:-6]).cpu().tolist(),
                    metric_scale(hi[:-6]).cpu().tolist(),
                    lo[-6:-3].cpu().tolist(),
                    hi[-6:-3].cpu().tolist(),
                )
                for q, r, lo, hi in zip(x, R, wider_low, wider_high, strict=False)
            ]
            extended = self.fit(continuation, allow_expand=False)
            if extended["loss"] < float(best.min()):
                return extended
        i = int(best.argmin())
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R[i].cpu(), x[i, -6:-3].cpu()
        return {
            "selected_seed": i,
            "T_world_object": pose.tolist(),
            "scale": metric_scale(x[i, :-6]).cpu().tolist(),
            "loss": float(losses[i]),
        }
