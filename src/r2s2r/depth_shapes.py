"""Tabletop primitive recovery from depth observations. No privileged models or labels."""

import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)

# Measurements in metres. Require both shape and position agreement.
MIN_AREA = 100
MIN_IOU = 0.90
MAX_MEDIAN = 0.002
COVER_TOL = 0.005
MIN_COVER = 0.90


def axes(theta):
    x, y = np.cos(theta), np.sin(theta)
    return np.array([[x, -y], [y, x]])


def fit_shapes(p, pix):
    """Extents on the support plane and azimuth from vertical faces."""
    # Remove isolated edge noise without selecting components by category.
    if len(p) < MIN_AREA:
        return
    r = max(0.0025, 3 * pix)
    p = p[cKDTree(p).query_ball_point(p, r, return_length=True) >= 4]
    if len(p) < MIN_AREA:
        return
    h = np.quantile(p[:, 2], 0.99)
    if h < 0.005:
        return
    # Side surfaces show both the cylinder centreline and the face normals.
    sides = p[(p[:, 2] < h - 0.002) & (p[:, 2] > 0.001), :2]
    xy = p[:, :2]
    a = np.deg2rad(cv2.minAreaRect(xy.astype(np.float32))[2])
    angles = [a]
    if len(sides) >= 30:
        q = sides[cKDTree(sides).query(sides, k=9)[1]]
        q -= q.mean(1, keepdims=True)
        ev, vec = np.linalg.eigh(q.transpose(0, 2, 1) @ q)
        dirs = vec[ev[:, 0] < 0.05 * ev[:, 1], :, 1]
        if len(dirs) >= 30:
            z = np.mean((dirs[:, 0] + 1j * dirs[:, 1]) ** 4)
            if abs(z) > 0.60:
                angles.append(np.angle(z) / 4)
    for angle in angles:
        rot = axes(angle)
        pts = xy @ rot
        low, high = np.quantile(pts, [0.001, 0.999], axis=0)
        # At a visible vertical face, the boundary itself is sampled. A
        # hidden back edge is sampled only to within half a pixel.
        eps = 0.5 * pix
        low -= (np.sum(abs(pts - low) < 0.0002, axis=0) < 0.02 * len(pts)) * eps
        high += (np.sum(abs(pts - high) < 0.0002, axis=0) < 0.02 * len(pts)) * eps
        wh = high - low
        if min(wh) < 0.004:
            continue
        centre = rot @ ((high + low) / 2)
        mesh = trimesh.creation.box(extents=[*wh, h])
        yield "box", mesh, centre, angle, h
    if len(sides) < 30:
        return
    centre, rad = cv2.minEnclosingCircle(xy.astype(np.float32))
    if rad < 0.003:
        return

    def signed(x):
        return np.linalg.norm(sides - x[:2], axis=1) - x[2]

    opt = least_squares(signed, np.r_[centre, rad], loss="soft_l1", f_scale=0.0005, max_nfev=40)
    u, v, R = opt.x
    if not 0.6 * rad < R < 1.4 * rad:
        return
    yield (
        "cylinder",
        trimesh.creation.cylinder(radius=R, height=h, sections=64),
        np.array([u, v]),
        0.0,
        h,
    )


class View:
    def __init__(self, obs, table):
        self.N = np.array(table["normal"], float)
        norm = np.linalg.norm(self.N)
        self.N /= norm
        self.origin = -table["offset_m"] * self.N / norm
        self.basis = Rotation.align_vectors([self.N], [[0.0, 0.0, 1.0]])[0].as_matrix()
        self.points = obs["world"]
        self.z = obs["rgb_depth"]
        self.K = obs["K"]
        self.D = obs["D"]
        self.c2w = obs["T_world_rgb"]
        self.eye = self.c2w[:3, 3]
        self.valid = np.isfinite(self.z) & (self.z > 0)

    def surface_mask(self, mask):
        p = (self.points[mask & self.valid] - self.origin) @ self.basis
        return p[np.isfinite(p).all(1) & (p[:, 2] > 0.001)]

    def render(self, mesh, T, mask):
        """Rasterize first intersections inside a conservative union image crop."""
        import open3d as o3d

        v = trimesh.transform_points(mesh.vertices, T)
        cam = (v - self.eye) @ self.c2w[:3, :3]
        if np.min(cam[:, 2]) <= 0:
            return None
        uv = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), self.K, self.D)[0][:, 0]
        y, x = np.nonzero(mask)
        x0, y0 = np.maximum(
            0, np.floor(np.minimum(uv.min(0), [x.min(), y.min()])).astype(int) - 2
        )
        x1, y1 = np.minimum(
            self.z.shape[::-1],
            np.ceil(np.maximum(uv.max(0), [x.max(), y.max()])).astype(int) + 3,
        )
        grid = np.mgrid[y0:y1, x0:x1].reshape(2, -1).T[:, ::-1].copy()
        xy = cv2.undistortPoints(grid.astype(float), self.K, self.D).reshape(-1, 2)
        rays = np.empty((len(xy), 6), np.float32)
        rays[:, :3] = self.eye
        rays[:, 3:] = np.c_[xy, np.ones(len(xy))] @ self.c2w[:3, :3].T
        scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(
            o3d.core.Tensor(np.asarray(v, np.float32)),
            o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)),
        )
        depths = scene.cast_rays(o3d.core.Tensor(rays), nthreads=1)["t_hit"].numpy()
        idx = (grid[:, 1], grid[:, 0])
        target = mask[idx]
        hit = np.isfinite(depths)
        iou = (hit & target).sum() / (hit | target).sum()
        valid = target & self.valid[idx]
        errors = np.abs(self.z[idx][valid] - depths[valid])
        med = np.median(np.minimum(errors, 1.0))
        cov = (errors < COVER_TOL).mean()
        loss = (1 - iou) + np.mean(np.minimum(errors / 0.01, 1))
        return {
            "iou": float(iou),
            "median": float(med),
            "coverage": float(cov),
            "loss": float(loss),
        }

    def choose(self, source_mask, previous=None):
        m = np.asarray(Image.open(source_mask)) > 0
        p = self.surface_mask(m)
        if len(p) < MIN_AREA:
            return None, []
        pitch = float(np.median(self.z[m & self.valid]) / self.K[0, 0])
        options = []
        for name, mesh, c, a, h in fit_shapes(p, pitch):
            T = np.eye(4)
            R = np.eye(3)
            R[:2, :2] = axes(a)
            T[:3, :3] = self.basis @ R
            T[:3, 3] = self.origin + self.basis @ np.r_[c, h / 2]
            report = self.render(mesh, T, m)
            if report:
                options.append((dict(name=name, **report), mesh, T))
        reports = [x[0] for x in options]
        feasible = [
            x
            for x in options
            if x[0]["iou"] >= MIN_IOU
            and x[0]["median"] <= MAX_MEDIAN
            and x[0]["coverage"] >= MIN_COVER
        ]
        if not feasible:
            return None, reports
        best = min(feasible, key=lambda x: x[0]["loss"])
        # Keep a previous prediction if it already explains the measured
        # silhouette and depth at least as well as the proposed solid.
        if previous is not None:
            visual = trimesh.load(previous["visual_mesh"], force="mesh", process=False)
            base = self.render(visual, np.array(previous["T_world_object"]), m)
            if base is not None:
                reports.append(dict(name="previous", **base))
                if best[0]["loss"] >= base["loss"]:
                    return None, reports
        return best, reports


def proposal(observations, object_id):
    """Offer the existing downstream primitive only for generated solids."""

    observations = Path(observations)
    obs = json.loads(observations.read_text())
    obj = next(x for x in obs["objects"] if x["id"] == object_id)
    if obj["category"] != "irregular":
        return None
    with np.load(observations.parent / "scene-observations.npz") as data:
        view = View(data, obs["table"])
    candidate, _ = view.choose(obj["mask"])
    if candidate is None:
        return None
    _, mesh, _ = candidate
    return candidate if mesh.is_volume and mesh.is_convex else None


def qualified(candidate, *, rejected=False):
    """Tighter than the normal 90%/2 mm/90% gate, even after image rejection."""
    if candidate is None:
        return False
    metrics = candidate[0]
    minimum, limit = (0.95, 0.001) if rejected else (0.98, 0.0005)
    return (
        metrics["iou"] >= minimum
        and metrics["coverage"] >= minimum
        and metrics["median"] <= limit
    )


def publish(candidate, frame, mask, object_id, destination):
    from .assets import DEFAULT_MATERIAL

    report, mesh, pose = candidate
    with np.load(frame) as data:
        rgb = data["rgb"]
    color = np.r_[np.median(rgb[np.asarray(Image.open(mask)) > 0], axis=0), 255].astype("uint8")
    mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
    out = Path(destination).resolve() / object_id
    out.mkdir(parents=True, exist_ok=True)
    visual, part = out / "visual.ply", out / "collision-000.ply"
    mesh.export(visual)
    mesh.export(part)
    final = trimesh.load(part, force="mesh", process=False)
    if not final.is_volume or not final.is_convex:
        raise ValueError("Invalid exported primitive")
    vol = float(final.volume)
    asset = {
        "id": object_id,
        "category": "irregular",
        "geometry_family": report["name"],
        "visual_mesh": str(visual),
        "collision_parts": [str(part)],
        "mass_kg": vol * DEFAULT_MATERIAL["density_kg_m3"],
        "mesh_volume_m3": vol,
        "collision_parts_volume_sum_m3": vol,
        "T_world_object": pose.tolist(),
        "source_mask": str(mask),
        "material": DEFAULT_MATERIAL,
        "coordinates": "metres; local z-up",
        "local_bbox_dimensions_m": final.extents.tolist(),
        "collision_status": "complete",
        "fit": dict(method="visible metric primitive", **report),
    }
    (out / "asset.json").write_text(json.dumps(asset, allow_nan=False))
    return asset
