"""Calibrated observations for the template search and its depth refinement."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _mask(path):
    with Image.open(path) as image:
        return np.asarray(image) > 0


@dataclass(frozen=True)
class Observation:
    K: np.ndarray
    world_from_camera: np.ndarray
    plane: np.ndarray
    mask: np.ndarray
    occluded: np.ndarray
    depth: np.ndarray
    # The initial fit also needs the raw mask, visible object points and table pixels.
    source: Path
    points: np.ndarray | None = None
    table: np.ndarray | None = None


def read_observation(path, object_id, *, initial):
    path = Path(path)
    scene = json.loads(path.read_text())
    objects = {obj["id"]: obj for obj in scene["objects"]}
    obj = objects[object_id]
    source = path.parent / obj["mask"]
    target = _mask(source)
    h, w = target.shape
    other = np.zeros_like(target)
    if scene.get("source_manifest"):
        manifest = path.parent / scene["source_manifest"]
        robot = json.loads(manifest.read_text()).get("robot_mask")
        if robot:
            other |= _mask(manifest.parent / robot)
    for key, item in objects.items():
        if key != object_id:
            other |= _mask(path.parent / item["mask"])

    normal = np.array(scene["table"]["normal"], dtype=float)
    normal /= np.linalg.norm(normal)
    plane = np.r_[normal, scene["table"]["offset_m"]]
    with np.load(path.parent / "scene-observations.npz") as data:
        K, D, Tw = data["K"], data["D"], data["T_world_rgb"]
    maps = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)

    def rectify(mask):
        return cv2.remap(mask.astype(np.uint8), *maps, cv2.INTER_NEAREST) > 0

    points = table = None
    with np.load(path.parent / obj["observation_file"]) as data:
        depth = cv2.remap(
            data["rgb_depth"].astype(np.float32),
            *maps,
            cv2.INTER_NEAREST,
            borderValue=np.nan if initial else 0,
        )
        if initial:
            points = data["points_world"]
            if len(points) < 50:
                raise ValueError(f"{object_id} has fewer than 50 non-table depth points")
            low, high = np.quantile(points, [0.01, 0.99], axis=0)
            points = points[((points >= low) & (points <= high)).all(axis=1)]
            if not len(points):
                raise ValueError(f"{object_id} has no depth points after trimming")
            table = rectify(data["table"])
    return Observation(
        K, Tw, plane, rectify(target), rectify(other), depth, source, points, table
    )
