"""Use fast RGB-D alignment on isolated masks, independently of the segmentation frontend."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import QhullError

from .collision_plan import Partition, normalized_frame, volume_consistent


def _support_frame(table):
    """Map local table axes to world axes, leaving their common origin fixed."""
    from scipy.spatial.transform import Rotation

    n = np.asarray(table["normal"], dtype=float)
    length = np.linalg.norm(n)
    rotation = Rotation.align_vectors([n / length], [[0.0, 0.0, 1.0]])[0].as_matrix()
    return rotation, -float(table["offset_m"]) / length


def solve(frame, mask_path, mesh_path, table):
    """Fit in the observed support frame; store both transforms in world coordinates."""
    from .fit_irregular import MAX_AXIS_RATIO, align, read_mesh, sam_camera_rotation
    from .reconstruct import crop, unproject
    from .render import Renderer

    with np.load(frame) as data:
        depth, K, T = [data[k] for k in ("depth", "K", "T_world_cam")]
    mask = np.asarray(Image.open(mask_path)) > 0
    basis, table_z = _support_frame(table)
    table_from_camera = T.copy()
    table_from_camera[:3] = basis.T @ T[:3]
    table_points = unproject(depth, K, table_from_camera)
    good = (depth > 0) & np.isfinite(depth)
    valid = mask & good & (table_points[:, :, 2] > table_z + 0.003)
    pts = table_points[valid]
    if len(pts) < 3:
        raise ValueError("No usable points above table")
    lo, hi = np.quantile(pts, [0.002, 0.998], axis=0)
    pts = pts[((pts >= lo) & (pts <= hi)).all(1)]
    roi = crop(mask, 32)
    K[:2, 2] -= [roi[1].start, roi[0].start]
    render = Renderer(K, mask[roi].shape, np.linalg.inv(table_from_camera))
    prediction = None
    metadata = Path(mesh_path).with_name("generation.json")
    if metadata.is_file():
        pose = json.loads(metadata.read_text()).get("sam_pose", {})
        rotation = sam_camera_rotation(pose.get("rotation_wxyz"))
        if rotation is not None:
            prediction = table_from_camera[:3, :3] @ rotation
    visual = read_mesh(mesh_path)
    proxy = (
        visual.simplify_quadric_decimation(face_count=6000)
        if len(visual.faces) > 6000
        else visual.copy()
    )
    matrix, idx, loss, initial = align(
        proxy,
        pts,
        table_z,
        render,
        mask[roi],
        depth[roi],
        valid[roi],
        240,
        predicted_rotation=prediction,
        return_initial=True,
    )
    matrix[:3] = basis @ matrix[:3]
    initial[:3] = basis @ initial[:3]
    if (
        not np.isfinite(loss)
        or not np.isfinite(matrix).all()
        or np.linalg.det(matrix[:3, :3]) <= 0
    ):
        raise ValueError("Invalid fast fit")
    axis_ratio = float(np.linalg.cond(matrix[:3, :3]))
    if axis_ratio > MAX_AXIS_RATIO + 1e-5:
        raise ValueError("Exceeded the allowed relative axis stretch")
    return {
        "matrix": matrix.tolist(),
        "initial": initial.tolist(),
        "candidate": idx,
        "seed_source": "sam3d" if idx == 24 else "oriented_bounds",
        "orientations": 24 + int(prediction is not None),
        "axis_ratio": axis_ratio,
        "max_axis_ratio": MAX_AXIS_RATIO,
        "loss": loss,
        "steps": 240,
        "table_z": table_z,
    }


def solidify_candidate(mesh_path, solution, table, dest):
    """Recover a solid from the original closed mesh, not the optimizer's proxy."""
    from .assets import load_sam_mesh
    from .solidify import solid_mesh

    mesh = load_sam_mesh(mesh_path)
    basis, table_z = _support_frame(table)
    off, n = -table_z, basis[:, 2]
    matrix = np.asarray(solution["matrix"])
    raw_bounds = mesh.bounds.copy()
    mesh.apply_transform(matrix)
    center = mesh.bounds.mean(0)
    mesh.vertices = (mesh.vertices - center) @ basis
    body = solid_mesh(mesh, 128)
    if not body.is_volume or body.volume <= 0:
        raise ValueError("Invalid solid")
    # Save an unquantized copy until the engine hulls have been produced.
    np.savez(dest, vertices=body.vertices, faces=body.faces, colors=body.visual.vertex_colors)
    pose = np.eye(4)
    pose[:3, :3] = basis
    pose[:3, 3] = center - n * (center @ n + off + body.bounds[0, 2])
    start = np.asarray(solution["initial"]) @ np.linalg.inv(matrix)
    original = np.eye(4)
    original[:3, :3] = basis
    original[:3, 3] = center
    return {
        "pose": pose.tolist(),
        "fit": {k: v for k, v in solution.items() if k not in {"matrix", "initial"}},
        "normalized_to_fast": normalized_frame(raw_bounds, matrix, center, basis).tolist(),
        "seed": (start @ original).tolist(),
        "offset": off,
        "volume": float(body.volume),
    }


def read_body(path):
    import trimesh

    with np.load(path) as a:
        return trimesh.Trimesh(
            a["vertices"], a["faces"], vertex_colors=a["colors"], process=False
        )


def validate_fit(path, body, obs_path, object_id, *, retry=None):
    """Use the full image and the original depth/IoU tolerances after solidification."""
    import torch

    from .render import Renderer
    from .settings import ACCEPT, TABLE_BAND

    obs_path = Path(obs_path)
    observations = json.loads(obs_path.read_text())

    def mask(path):
        return np.asarray(Image.open(path)) > 0

    obj = next(o for o in observations["objects"] if o["id"] == object_id)
    target = mask(obj["mask"])
    other = np.zeros_like(target)
    for o in observations["objects"]:
        if o["id"] != object_id:
            other |= mask(o["mask"])
    robot = json.loads(Path(observations["source_manifest"]).read_text()).get("robot_mask")
    if robot:
        other |= mask(robot)
    with np.load(obs_path.parent / "scene-observations.npz") as sc:
        if sc["D"].any():
            raise ValueError("Fast path requires undistorted RGB-D")
        K, Tw = sc["K"], sc["T_world_rgb"]
    with np.load(obj["observation_file"]) as frame:
        depth = frame["rgb_depth"].astype(np.float32)
    from .reconstruct import unproject

    normal = np.asarray(body["pose"])[:3, 2]
    with np.errstate(invalid="ignore"):
        above = unproject(depth, K, Tw) @ normal + body["offset"] > TABLE_BAND
    valid = torch.as_tensor(~other, device="cuda")
    measured = (
        torch.as_tensor(target & above & np.isfinite(depth) & (depth > 0), device="cuda")
        & valid
    )
    dt = torch.as_tensor(depth, device="cuda")
    tv = torch.as_tensor(target, device="cuda").float() * valid
    mesh = read_body(path)
    if len(mesh.faces) > 10000:
        mesh = mesh.simplify_quadric_decimation(face_count=10000)
    if retry is not None:
        from .solid_retry import refine

        return refine(mesh, body, retry, K, Tw, target, valid, measured, dt)
    renderer = Renderer(K, target.shape, np.linalg.inv(Tw))

    def score(transform):
        T = np.asarray(transform)
        v = mesh.vertices @ T[:3, :3].T + T[:3, 3]
        pred, z, hard = renderer(v, mesh.faces)
        pv = pred[0] * valid
        iou = (pv * tv).sum() / (pv + tv - pv * tv).sum().clamp_min(1)
        residual = (z[0] - dt)[measured & (hard[0] > 0)]
        return {
            "iou": float(iou),
            "depth_pixels": residual.numel(),
            "depth_median_mm": float(residual.abs().median() * 1000)
            if residual.numel()
            else None,
        }

    with torch.no_grad():
        before, after = score(body["seed"]), score(body["pose"])
    err = after["depth_median_mm"]
    passes = (
        after["iou"] >= before["iou"] - 0.001
        and err is not None
        and err <= ACCEPT["depth_median_mm"]
    )
    return {"passes": passes, "before": before, "after": after}


def export_body(
    path,
    body,
    gate,
    object_id,
    mask_path,
    out,
    *,
    check_base=False,
    decompose_fn=None,
    admit=None,
):
    """Only publish complete, supported assets."""
    import trimesh

    from .assets import export_asset
    from .support_base import BASE_MARGIN, supported_collision

    if not gate.get("passes"):
        raise ValueError("Fit rejected")
    mesh, parts, cut, margin, ratio = supported_collision(
        read_body(path), check_base=check_base, decompose_fn=decompose_fn
    )
    if not parts or not mesh.is_volume:
        raise ValueError("Incomplete physical asset")
    bottom = min(p.bounds[0, 2] for p in parts)
    if abs(bottom - mesh.bounds[0, 2]) > 1e-6:
        raise ValueError("Collision and visual support differ")
    pose = np.asarray(body["pose"])
    n = pose[:3, 2]
    pose[:3, 3] -= n * (pose[:3, 3] @ n + body["offset"] + bottom)
    output = Path(out) / object_id
    obj = export_asset(mesh, parts, output, pose, "irregular", mask_path)
    # The common exporter writes a draft. Publish the final record only after round-trip checks.
    (output / "asset.json").unlink()
    for filename in obj["collision_parts"]:
        q = trimesh.load(filename, force="mesh", process=False)
        if not q.is_volume or not q.is_convex:
            raise ValueError("Invalid exported collision component")
    if not trimesh.load(obj["visual_mesh"], force="mesh", process=False).is_volume:
        raise ValueError("Invalid exported solid")
    obj.update(
        geometry_family="sam3d",
        collision_status="complete",
        local_bbox_dimensions_m=mesh.extents.tolist(),
        fit={"method": "fast RGB-D joint fit", **body["fit"]},
        depth_fit={
            "before": gate["before"],
            "after": gate["after"],
            "flat_base_mm": cut,
            "dims_mm": (mesh.extents * 1000).tolist(),
            "needs_natural_settling": margin < BASE_MARGIN,
            "engine_base_margin_mm": margin * 1000 if margin != -1 else None,
        },
        solidified={
            "voxels_across": 128,
            "solid_over_hull": ratio,
            "collision": "CoACD" if ratio < 0.9 else "single convex hull",
        },
    )
    if admit is not None:
        admit(obj)
    (output / "asset.json").write_text(json.dumps(obj, allow_nan=False))
    return {"asset": obj}


def reconstruct(
    frame,
    observations,
    object_id,
    raw_mesh,
    workdir,
    *,
    admit_retry=None,
    collision_search,
    candidate,
):
    """Retain unaccepted SAM geometry as diagnostic evidence only."""
    directory = Path(workdir)
    directory.mkdir(parents=True, exist_ok=False)
    obs = json.loads(Path(observations).read_text())
    target = next(o for o in obs["objects"] if o["id"] == object_id)
    if target["category"] != "irregular":
        raise ValueError("Fast fitting requires an irregular object")
    mask = target["mask"]
    from .depth_shapes import publish, qualified

    stage = "solve"
    try:
        solution = solve(frame, mask, raw_mesh, obs["table"])
        (directory / "fit.json").write_text(json.dumps(solution, allow_nan=False))
        stage = "solid"
        path = directory / "body.npz"
        body = solidify_candidate(raw_mesh, solution, obs["table"], path)
        stage = "validation"
        check = validate_fit(path, body, observations, object_id)
        from .solid_retry import MIN_RETRY_IOU, CollisionTrial, transform

        plan = Partition(collision_search)

        adjusted = False
        if not check["passes"]:
            if qualified(candidate, rejected=True):
                return publish(candidate, frame, mask, object_id, directory / "primitive")
            if admit_retry is None:
                raise ValueError("Full-frame RGB-D acceptance failed")
            stage = "solid retry"
            correction = validate_fit(path, body, observations, object_id, retry=check)
            if not correction or not correction["after"]["iou"] >= MIN_RETRY_IOU:
                raise ValueError("Adjusted solid failed RGB-D acceptance")
            original = read_body(path)
            path = directory / "adjusted.npz"
            transform(original, correction, path)
            check = {
                "passes": True,
                "before": check["before"],
                "after": correction["after"],
            }
            adjusted = True

        stage = "collision"
        if admit_retry is None or check["after"]["iou"] < MIN_RETRY_IOU:

            def checked_partition(mesh, *, check_base):
                # Only test cavity fill for ambiguous multi-part candidates.
                if check["after"]["iou"] < MIN_RETRY_IOU and not volume_consistent(
                    raw_mesh, body
                ):
                    raise ValueError("Inconsistent filled volume at low silhouette overlap")
                return plan.fast(mesh, check_base=check_base)

            result = export_body(
                path,
                body,
                check,
                object_id,
                mask,
                directory / "export",
                check_base=True,
                decompose_fn=checked_partition,
            )
        else:
            trial = CollisionTrial(
                adjusted, admit_retry, partition=plan, image_iou=check["after"]["iou"]
            )
            result = export_body(
                path,
                body,
                check,
                object_id,
                mask,
                directory / "export",
                decompose_fn=trial.decompose,
                admit=trial.admit,
            )
    except (ValueError, ArithmeticError, QhullError) as exc:
        # Runtime and infrastructure errors must stay visible to the caller.
        rejection = {"stage": stage, "reason": str(exc), "raw_mesh": str(raw_mesh)}
        fit = directory / "fit.json"
        if fit.exists():
            # fit.json maps the original unscaled mesh into the world, before solidification.
            rejection["raw_mesh_fit"] = str(fit)
        (directory / "rejection.json").write_text(json.dumps(rejection))
        raise
    return result["asset"]
