"""Scene validation. A failed local cover can request one conventional decomposition."""

import time

import coacd
import numpy as np
import trimesh
from threadpoolctl import threadpool_limits

from .apply_rest import process
from .assets import DEFAULT_MATERIAL
from .collision import decompose
from .io import read, save
from .reproject import review_poses
from .solid_retry import anchor


def checked_part(src, destination):
    q = trimesh.load(src, force="mesh", process=False)
    if q.is_volume and q.is_convex:
        return src, float(q.volume)
    # A float32 file can collapse an edge. Do not fuse with adjacent cells.
    h = trimesh.convex.convex_hull(np.unique(np.asarray(q.vertices), axis=0))
    destination.parent.mkdir(parents=True, exist_ok=True)
    h.export(destination)
    fixed = trimesh.load(destination, force="mesh", process=False)
    if (
        not fixed.is_volume
        or not fixed.is_convex
        or not np.allclose(fixed.bounds, q.bounds, atol=1e-7, rtol=0)
    ):
        raise ValueError(f"Could not restore component without changing its support: {src}")
    return str(destination), float(fixed.volume)


def failed(checks):
    return {
        x["id"]
        for key, v in checks["checks"].items()
        if key != "before"
        for x in v
        if not x["passed"]
    }


def replace(a, d):
    mesh = trimesh.load(a["visual_mesh"], force="mesh", process=False)
    coacd.set_log_level("error")
    with threadpool_limits(limits=3, user_api="openmp"):
        parts = anchor(mesh, decompose(mesh))
    d.mkdir(parents=True)
    paths = []
    for index, h in enumerate(parts):
        p = d / f"{index}.ply"
        h.export(p)
        m = trimesh.load(p, force="mesh", process=False)
        if not (m.is_convex and m.is_volume):
            raise ValueError("Failed backup export")
        paths.append(str(p))
    return dict(
        a,
        solidified=dict(a["solidified"], collision="CoACD"),
        collision_parts=paths,
        collision_parts_volume_sum_m3=sum(h.volume for h in parts),
    )


def validate(d, scene, results):
    t = time.monotonic()
    records = [results[i] for i in scene["ids"]]
    data = {
        "objects": [x["asset"] for x in records if "asset" in x and "error" not in x],
        "table_observation": read(scene["observations"])["table"],
        "physics_material": DEFAULT_MATERIAL,
    }

    def check(base, m):
        save(base / "before.json", m)
        passed = process(base / "before.json", base / "checks")
        return passed, failed(read(base / "checks/checks.json"))

    ok, bad = check(d, data)
    first = ok
    used = False
    retry_error = None
    retried = []
    if bad:
        try:
            bodies = []
            for a in data["objects"]:
                i = a["id"]
                if i in bad and a.get("solidified", {}).get("collision") == "local-hulls":
                    retried.append(i)
                    a = replace(a, d / "backup" / i)
                bodies.append(a)
            if retried:
                new = dict(data, objects=bodies)
                second, still = check(d / "backup", new)
                if second or still < bad:
                    data = new
                    ok = second
                    used = True
        except Exception as exc:  # noqa: BLE001 - preserve the failed primary check and the retry error
            retry_error = repr(exc)
    base = d / "backup" if used else d
    poses = read(base / "checks" / ("poses.json" if ok else "unverified.json"))
    review = review_poses(data["objects"], poses, scene["observations"])
    rejected = [oid for oid, row in review.items() if not row["accepted"]]
    save(d / "reprojection.json", review)
    missing = [i for i in scene["ids"] if "asset" not in results[i] or "error" in results[i]]
    # PhysX tested the proposed poses. A rollback invalidates that scene-level result.
    ok = bool(data["objects"]) and ok and not missing and not rejected
    data.update(verified=ok, missing_ids=missing, rejected_rest_ids=rejected)
    save(d / "physics-manifest.json", data)
    return {
        "held": ok,
        "rejected_rest_ids": rejected,
        "first": first,
        "used": used,
        "retried": retried,
        "validation_s": time.monotonic() - t,
        "retry_error": retry_error,
        "n": len(data["objects"]),
    }


def check_export(asset, destination):
    """Validate the files that the engine will read, repairing only a part's own hull."""
    mass = asset["mass_kg"]
    if not np.isfinite(mass) or mass <= 0 or not asset["collision_parts"]:
        raise ValueError("Missing mass or collision parts")
    visual = trimesh.load(asset["visual_mesh"], force="mesh", process=False)
    if not visual.is_volume:
        raise ValueError("Invalid visual solid")
    total = 0.0
    for n, part in enumerate(asset["collision_parts"]):
        filename, volume = checked_part(part, destination / f"{n:03d}.ply")
        asset["collision_parts"][n] = filename
        total += volume
    asset["collision_parts_volume_sum_m3"] = total
