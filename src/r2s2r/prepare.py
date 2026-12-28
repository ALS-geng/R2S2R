"""Adapt a rectified RGB-D frame and predicted instances to reconstruction jobs."""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .shapes import validate_family, validate_size_group

KINDS = {"thin", "regular_solid", "regular_container", "irregular"}


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError(f"Unsafe scene or instance identifier: {value!r}")
    return value


def _read_frame(path):
    with np.load(path, allow_pickle=False) as src:
        rgb, depth = src["rgb"], src["depth"]
        K, T = src["K"].astype(float), src["T_world_cam"].astype(float)
        if np.any(src.get("D", 0)):
            raise ValueError("Rectify and register RGB-D and masks before reconstruction")
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 HxWx3 RGB registered to HxW axial depth")
    if not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Depth must be floating point in metres")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    if not np.allclose(K[2], [0, 0, 1]) or not np.allclose([K[0, 1], K[1, 0]], 0):
        raise ValueError("Expected zero-skew pinhole intrinsics")
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Invalid T_world_cam")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0:
        raise ValueError("Expected a proper camera rotation")
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("No valid depth samples")
    depth[~valid] = 0
    y, x = np.indices(depth.shape)
    rays = np.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)), -1)
    world = (rays * depth[..., None]) @ R.T + T[:3, 3]
    world[~valid] = np.nan
    return rgb, depth, K, T, world


def _estimate_plane(points):
    """Find the dominant support with seeded RANSAC and robust inlier refinement."""
    if len(points) < 50:
        raise ValueError("Insufficient depth for plane estimation")
    rng = np.random.default_rng(2026)
    sample = points[rng.choice(len(points), min(12_000, len(points)), replace=False)]
    best = 0
    for _ in range(300):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9 or abs(normal[2]) < np.cos(np.pi / 4) * length:
            continue
        normal /= length
        inside = np.abs(sample @ normal - a @ normal) < 0.006
        if inside.sum() > best:
            best, rows = int(inside.sum()), sample[inside]
    if best < 50:
        raise ValueError("No well-supported tabletop plane")
    for _ in range(3):
        normal = np.linalg.svd(rows - rows.mean(0), full_matrices=False)[2][-1]
        if normal[2] < 0:
            normal = -normal
        offset = -float(np.median(rows @ normal))
        threshold = max(0.00015, 4 * float(np.median(np.abs(rows @ normal + offset))))
        rows = sample[np.abs(sample @ normal + offset) < threshold]
        if len(rows) < 50:
            break
    return {"normal": normal, "offset_m": offset, "rise_threshold_m": threshold}


def _plane(spec, world):
    if spec is None:
        spec = _estimate_plane(world[np.isfinite(world).all(axis=2)])
    n = np.asarray(spec["normal"], dtype=float)
    length = np.linalg.norm(n)
    offset = float(spec["offset_m"])
    if n.shape != (3,) or not np.isfinite([length, offset]).all() or length == 0:
        raise ValueError("Invalid support plane")
    if n[2] / length < 0.9999:
        raise ValueError("The static check requires a near-horizontal, Z-up table")
    table = {"normal": (n / length).tolist(), "offset_m": offset / length}
    if "rise_threshold_m" in spec:
        rise = float(spec["rise_threshold_m"])
        if not np.isfinite(rise) or rise < 0:
            raise ValueError("Invalid rise_threshold_m")
        table["rise_threshold_m"] = rise
    return table


def _mask(base, name, shape):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("Mask paths must be relative to the inventory")
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Mask outside inventory directory")
    with Image.open(path) as image:
        mask = np.asarray(image) > 0
    if mask.shape != shape or not mask.any():
        raise ValueError(f"Expected a non-empty, single-channel mask of shape {shape}: {name}")
    return mask


def prepare(frame: Path, inventory: Path, out: Path) -> tuple[list[dict], list[dict]]:
    """Write one fresh observation directory and return jobs and a one-scene list."""
    inventory, out = Path(inventory).resolve(), Path(out).resolve()
    spec = json.loads(inventory.read_text(encoding="utf-8"))
    key = _identifier(spec.get("key", "scene"))
    rgb, depth, K, T, world = _read_frame(frame)
    plane = _plane(spec.get("table"), world)
    on_table = np.abs(world @ plane["normal"] + plane["offset_m"]) < 0.008
    masks = {}
    group_families = {}
    if not isinstance(spec.get("objects"), list):
        raise TypeError("Expected an objects array in the inventory")
    for obj in spec["objects"]:
        oid = _identifier(obj["id"])
        if oid in masks:
            raise ValueError(f"Duplicate instance identifier: {oid}")
        if obj["kind"] not in KINDS:
            raise ValueError(f"Unsupported kind for {oid}: {obj['kind']}")
        validate_family(obj["kind"], obj.get("shape_family"))
        validate_size_group(obj, group_families)
        if "is_container" in obj and type(obj["is_container"]) is not bool:
            raise ValueError(f"Invalid container flag for {oid}")
        if obj.get("is_container") and obj["kind"] in {"thin", "regular_solid"}:
            raise ValueError(f"Conflicting solid and vessel classification for {oid}")
        masks[oid] = _mask(inventory.parent, obj["mask"], depth.shape)
    robot = None
    if spec.get("robot_mask"):
        robot = _mask(inventory.parent, spec["robot_mask"], depth.shape)

    out.mkdir(parents=True, exist_ok=False)
    frame_path = out / "frame.npz"
    np.savez(frame_path, rgb=rgb, depth=depth, K=K, T_world_cam=T)
    np.savez(
        out / "scene-observations.npz",
        world=world,
        rgb_depth=depth,
        K=K,
        D=np.zeros(5),
        T_world_rgb=T,
        table=on_table,
    )
    source = out / "manifest.json"
    obs = str(out / "observations.json")
    manifest = {"objects": []}
    if robot is not None:
        Image.fromarray(robot).save(out / "robot.png")
        manifest["robot_mask"] = str(out / "robot.png")
    jobs, observations = [], []
    for obj in spec["objects"]:
        oid, kind = obj["id"], obj["kind"]
        folder = out / "instances" / oid
        folder.mkdir(parents=True)
        mask = masks[oid]
        mask_path = str(folder / "mask.png")
        Image.fromarray(mask).save(mask_path)
        points = world[mask & (depth > 0) & ~on_table]
        file = folder / "observation.npz"
        np.savez(file, points_world=points, rgb_depth=depth, table=on_table, mask=mask)
        vessel = kind == "regular_container" or obj.get("is_container", False)
        item = {"id": oid, "mask": mask_path, "is_container": vessel}
        if obj.get("shape_family") is not None:
            item["shape_family"] = obj["shape_family"]
        if obj.get("size_group"):
            item["size_group"] = obj["size_group"]
        row = dict(item, category=kind)
        manifest["objects"].append(row)
        observations.append(dict(**row, observation_file=str(file)))
        jobs.append(
            {
                "key": key,
                **item,
                "kind": kind,
                "frame": str(frame_path),
                "obs": obs,
                "depth": obs,
                "run": str(out),
            }
        )
    source.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    data = {"source_manifest": str(source), "table": plane, "objects": observations}
    Path(obs).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    return jobs, [{"key": key, "observations": obs, "ids": list(masks)}]
