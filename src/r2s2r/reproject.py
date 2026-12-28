"""Check proposed rest poses against calibrated sensor observations on the CPU."""

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .settings import ACCEPT
from .templates.observation import read_observation


def _project(mesh, view, poses):
    """Render the exported surface at each pose using the same axial depth rays."""
    import open3d as o3d

    # The rectified intrinsics use integer pixel centers. The unnormalized rays
    # have z=1 in camera space, so t_hit measures axial depth in metres.
    y, x = np.indices(view.mask.shape, dtype=np.float32)
    rays = np.zeros((*view.mask.shape, 6), dtype=np.float32)
    rays[..., 3:] = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(view.K).T
    rays = o3d.core.Tensor(rays)
    faces = o3d.core.Tensor(np.asarray(mesh.faces, np.uint32))
    camera_from_world = np.linalg.inv(view.world_from_camera)
    for pose in poses:
        vertices = trimesh.transform_points(mesh.vertices, camera_from_world @ pose)
        if not np.isfinite(vertices).all() or vertices[:, 2].min() <= 0:
            raise ValueError("Visual mesh outside camera depth range")
        scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), faces)
        yield scene.cast_rays(rays, nthreads=1)["t_hit"].numpy()


def compare(view, before, proposed):
    """Compare with the same visible mask and measured pixels in both projections."""
    valid = np.isfinite(view.depth) & (view.depth > 0)
    target = view.mask & ~view.occluded
    measured = target & valid
    common = measured & np.isfinite(before) & np.isfinite(proposed)
    n = int(common.sum())
    limit = ACCEPT["depth_median_mm"]

    def score(z):
        # A hit behind another object is hidden. A hit clearly in front
        # of its measured surface would obscure that object, so penalize it.
        in_front = valid & (z < view.depth - limit / 1000)
        visible = np.isfinite(z) & (~view.occluded | in_front)
        return {
            "iou": float((visible & target).sum() / max((visible | target).sum(), 1)),
            "depth_coverage": float((visible & measured).sum() / max(measured.sum(), 1)),
            "depth_median_mm": float(np.median(abs(z[common] - view.depth[common])) * 1000)
            if n
            else None,
        }

    old, new = score(before), score(proposed)
    # Use the full-view tolerances in solid_retry.refine. A noisy input already
    # above the nominal depth limit can still admit an improving correction.
    reasons = []
    if n < 50:
        reasons.append("insufficient_common_depth")
    if new["iou"] < max(0.5, old["iou"] - 0.001):
        reasons.append("silhouette")
    if new["depth_coverage"] < old["depth_coverage"] - 0.001:
        reasons.append("depth_coverage")
    if n and new["depth_median_mm"] > max(limit, old["depth_median_mm"]):
        reasons.append("depth")
    return {
        "before": old,
        "proposed": new,
        "common_depth_pixels": n,
        "accepted": not reasons,
        "reasons": reasons,
    }


def review_poses(objects, poses, observations):
    """Keep original transforms if a correction fails or cannot be checked."""
    report = {}
    for obj in objects:
        oid = obj["id"]
        original = np.asarray(obj["T_world_object"])
        if np.array_equal(original, poses.get(oid)):
            continue
        try:
            candidate = np.asarray(poses[oid])
            delta = candidate[:3, :3] @ original[:3, :3].T
            view = read_observation(observations, oid, initial=False)
            mesh = trimesh.load(obj["visual_mesh"], force="mesh", process=False)
            check = compare(view, *_project(mesh, view, (original, candidate)))
            check.update(
                rotation_deg=float(np.degrees(Rotation.from_matrix(delta).magnitude())),
                shift_mm=float(1000 * np.linalg.norm(candidate[:3, 3] - original[:3, 3])),
            )
        except Exception as exc:  # noqa: BLE001 - fail closed per object, preserving the error.
            check = {"accepted": False, "reasons": ["unavailable"], "error": repr(exc)}
        report[oid] = check
        if check["accepted"]:
            obj["T_world_object"] = poses[oid]
    return report
