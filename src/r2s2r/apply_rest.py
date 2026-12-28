"""Standalone CPU check for a tabletop physics manifest. Does not read labels."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .rest import rest_pose

try:
    import sapien
except ModuleNotFoundError as exc:
    if exc.name != "sapien" or not os.environ.get("R2S2R_PHYSX_SITE"):
        raise
    # Allow a matching Python ABI in a second environment, without shadowing
    # the model environment's CUDA libraries, torch or numpy.
    sys.path.append(os.environ["R2S2R_PHYSX_SITE"])
    import sapien
from sapien import physx as px


def material(m):
    return px.PhysxMaterial(m["static_friction"], m["dynamic_friction"], m["restitution"])


def attach(scene, body, pose, name):
    e = sapien.Entity()
    e.name = name
    e.add_component(body)
    e.pose = sapien.Pose(np.asarray(pose, dtype=np.float32))
    scene.add_entity(e)
    return e


def simulate(data, files, hz=240, seconds=2, propose=False):
    table = data["table_observation"]
    n = np.array(table["normal"], dtype=float)
    z = -table["offset_m"] / np.linalg.norm(n)
    n /= np.linalg.norm(n)
    if n[2] < 0.9999:
        raise ValueError("Only near-horizontal tables supported")
    scene = sapien.Scene([px.PhysxCpuSystem()])
    scene.set_timestep(1 / hz)
    base = np.eye(4)
    base[:3, :3] = Rotation.align_vectors([n], [[0, 0, 1]])[0].as_matrix()
    base[:3, 3] = (z - 0.025) * n
    support = px.PhysxRigidStaticComponent()
    support.attach(
        px.PhysxCollisionShapeBox([2.0, 2.0, 0.025], material(data["physics_material"]))
    )
    attach(scene, support, base, "support")
    items = []
    for obj, paths in zip(data["objects"], files, strict=True):
        body = px.PhysxRigidDynamicComponent()
        mat = material(obj["material"])
        for path in paths:
            body.attach(px.PhysxCollisionShapeConvexMesh(str(path), np.ones(3), mat))
        mass = float(obj["mass_kg"])
        if not paths or not mass > 0 or not body.mass > 0:
            raise ValueError("Invalid collision body")
        inertia = body.inertia.copy() * (mass / body.mass)
        body.mass = mass
        body.inertia = inertia
        T = np.array(obj["T_world_object"], float)
        e = attach(scene, body, T, obj["id"])
        items.append((obj, e, body, T))
    # Recreate compound COM in body coordinates before stepping.
    geometry = []
    if propose:
        for _, _, b, _ in items:
            geometry.append(
                (
                    np.vstack([s.vertices for s in b.collision_shapes]).astype(float),
                    b.cmass_local_pose.p.astype(float),
                )
            )
    peak = np.zeros((len(items), 2))
    for j in range(seconds * hz):
        scene.step()
        if j >= 1.5 * hz:
            for i, (_, _, b, _) in enumerate(items):
                peak[i] = np.maximum(
                    peak[i],
                    [
                        np.linalg.norm(b.linear_velocity),
                        np.linalg.norm(b.angular_velocity),
                    ],
                )
    checks = []
    for i, (obj, e, _, T) in enumerate(items):
        end = e.pose.to_transformation_matrix()
        mm = np.linalg.norm(end[:3, 3] - T[:3, 3]) * 1000.0
        deg = np.degrees(Rotation.from_matrix(end[:3, :3] @ T[:3, :3].T).magnitude())
        passed = bool(mm <= 5 and deg <= 5 and peak[i, 0] <= 0.01 and peak[i, 1] <= 0.05)
        checks.append(
            {
                "id": obj["id"],
                "passed": passed,
                "mm": float(mm),
                "deg": float(deg),
                "peak_mps": float(peak[i, 0]),
                "peak_radps": float(peak[i, 1]),
                "end_pose": end.tolist(),
            }
        )
        if propose and not passed:
            candidate = rest_pose(*geometry[i], T, n, z)
            if candidate is not None:
                obj["T_world_object"] = candidate.tolist()
    return checks


def process(source, dest):
    data = json.loads(Path(source).read_text())
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    files = []
    with TemporaryDirectory() as tmp:
        for i, obj in enumerate(data["objects"]):
            files.append([])
            for j, src in enumerate(obj["collision_parts"]):
                path = Path(tmp) / f"{i}-{j}.obj"
                mesh = trimesh.load(src, force="mesh", process=False)
                mesh.export(
                    path,
                    include_color=False,
                    include_texture=False,
                    include_normals=False,
                    digits=12,
                )
                files[-1].append(path)
        checks = {}
        if files:
            checks["before"] = simulate(data, files, propose=True)
            checks["after"] = simulate(data, files)
            checks["hz250"] = simulate(data, files, hz=250)
            checks["long"] = simulate(data, files, seconds=5)
    passed = bool(files) and all(
        o["passed"] for k, group in checks.items() if k != "before" for o in group
    )
    report = {
        "source": str(Path(source).resolve()),
        "all_exported_bodies_held": passed,
        "checks": checks,
    }
    (dest / "checks.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    # A candidate sidecar, never a replacement for the original observation or a claim of task completion.
    poses = {o["id"]: o["T_world_object"] for o in data["objects"]}
    (dest / ("poses.json" if passed else "unverified.json")).write_text(
        json.dumps(poses, indent=2, allow_nan=False)
    )
    return passed
