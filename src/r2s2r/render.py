"""Differentiable exact-triangle silhouettes and camera-Z depth, OpenCV axes."""

import numpy as np
import nvdiffrast.torch as dr
import torch


def shaded_preview(depth, mask, K, color):
    h, w = depth.shape
    v, u = np.indices((h, w))
    P = np.stack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth], -1)
    dx = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    dy = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    N = np.cross(dx, dy)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-10)
    light = np.array([-0.4, -0.5, 1.0])
    light /= np.linalg.norm(light)
    illumination = 0.35 + 0.65 * abs(N @ light)
    im = np.full((h, w, 3), 235, dtype="uint8")
    im[mask] = np.clip(np.asarray(color)[None] * illumination[mask, None], 0, 255).astype(
        "uint8"
    )
    return im


class Renderer:
    def __init__(self, K, resolution, T_camera_world, device="cuda"):
        self.K = torch.as_tensor(K, dtype=torch.float32, device=device)
        self.resolution = resolution
        self.T = torch.as_tensor(T_camera_world, dtype=torch.float32, device=device)
        self.ctx = dr.RasterizeCudaContext()
        self.device = device

    def __call__(self, vertices, faces):
        v = torch.as_tensor(vertices, dtype=torch.float32, device=self.device)
        f = torch.as_tensor(faces, dtype=torch.int32, device=self.device).contiguous()
        if v.ndim == 2:
            v = v[None]
        cam = v @ self.T[:3, :3].T + self.T[:3, 3]
        x, y, z = cam.unbind(-1)
        h, w = self.resolution
        K = self.K
        near = 0.01
        far = 10.0
        clip = torch.stack(
            [
                2 * K[0, 0] / w * x + (2 * (K[0, 2] + 0.5) / w - 1) * z,
                -2 * K[1, 1] / h * y + (1 - 2 * (K[1, 2] + 0.5) / h) * z,
                (far + near) / (far - near) * z - 2 * far * near / (far - near),
                z,
            ],
            -1,
        ).contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, f, resolution=self.resolution)
        hard = (rast[..., 3:] > 0).float()
        mask = dr.antialias(hard, rast, clip, f)[..., 0].flip(1)
        dep, _ = dr.interpolate(cam[..., 2:3].contiguous(), rast, f)
        return mask, dep[..., 0].flip(1), hard[..., 0].flip(1)

    def color(self, vertices, faces, colors, normals):
        v = torch.as_tensor(vertices, dtype=torch.float32, device=self.device)[None]
        f = torch.as_tensor(faces, dtype=torch.int32, device=self.device).contiguous()
        cam = v @ self.T[:3, :3].T + self.T[:3, 3]
        x, y, z = cam.unbind(-1)
        h, w = self.resolution
        K = self.K
        near = 0.01
        far = 10.0
        clip = torch.stack(
            [
                2 * K[0, 0] / w * x + (2 * (K[0, 2] + 0.5) / w - 1) * z,
                -2 * K[1, 1] / h * y + (1 - 2 * (K[1, 2] + 0.5) / h) * z,
                (far + near) / (far - near) * z - 2 * far * near / (far - near),
                z,
            ],
            -1,
        ).contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, f, resolution=self.resolution)
        c, _ = dr.interpolate(
            torch.as_tensor(colors, dtype=torch.float32, device=self.device)[
                None, :, :3
            ].contiguous()
            / 255.0,
            rast,
            f,
        )
        n, _ = dr.interpolate(
            (
                torch.as_tensor(normals, dtype=torch.float32, device=self.device)[None]
                @ self.T[:3, :3].T
            ).contiguous(),
            rast,
            f,
        )
        n = torch.nn.functional.normalize(n, dim=-1)
        light = torch.tensor([-0.3, -0.4, -1.0], device=self.device)
        light /= torch.linalg.norm(light)
        shade = 0.4 + 0.6 * abs(n @ light)
        color = torch.where((rast[..., 3] > 0)[..., None], c * shade[..., None], 0.92)
        return (color[0].flip(0).clamp(0, 1) * 255).byte().cpu().numpy()
