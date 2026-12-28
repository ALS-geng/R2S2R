"""Fit regular solids and hollow containers to an observed instance."""

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from ..assets import cavity_mesh, container, export_asset, rectangular_container
from ..shapes import validate_family
from .observation import read_observation


def candidates(kind, shape_family=None):
    """Construct only the requested family. Legacy inventories omit the family."""
    validate_family(kind, shape_family)
    if kind == "regular_solid":
        if shape_family in (None, "box", "cube"):
            box = trimesh.creation.box()
            box.vertices[:, 2] += 0.5
            yield shape_family or "box", box, [box.copy()], None
        for sides in (48, 3, *range(5, 13)):
            name = "cylinder" if sides == 48 else f"regular-polygon-prism-{sides}"
            if shape_family not in (None, name):
                continue
            mesh = trimesh.creation.cylinder(radius=0.5, height=1.0, sections=sides)
            mesh.vertices[:, 2] += 0.5
            yield name, mesh, [mesh.copy()], None
    elif kind == "regular_container":
        for taper in (0.55, 0.75, 1.0):
            if shape_family in (None, "round-hollow"):
                args = (0.5 * taper, 0.5, 1.0, 0.02, 0.025)
                mesh, parts = container(*args)
                yield f"round-hollow-{taper}", mesh, parts, cavity_mesh(*args)
            if shape_family in (None, "rectangular-hollow"):
                yield (
                    f"rectangular-hollow-{taper}",
                    *rectangular_container([taper, taper], [1.0, 1.0], 1.0, 0.02, 0.025),
                )
    else:
        raise ValueError(f"Unsupported template category {kind!r}")


def _estimate(j):
    """Fit each permitted template before resolving a shared physical size."""
    from .optimizer import Optimizer, pose_seeds

    kind, object_id = j["kind"], j["id"]
    obs = read_observation(j["obs"], object_id, initial=True)
    hollow = kind == "regular_container"
    seeds = pose_seeds(obs.points, obs.plane, hollow)
    models = {}
    for name, mesh, parts, cavity in candidates(kind, j.get("shape_family")):
        report = Optimizer(mesh, obs, hollow, shape_family=j.get("shape_family")).fit(seeds)
        if not np.isfinite(report["loss"]):
            raise ValueError(f"Non-finite loss for {object_id}/{name}")
        models[name] = (mesh, parts, cavity, report)
    return obs, models


def solve_group(jobs):
    """Select one taper for matching vessels and fit one set of metric dimensions."""
    from .metric import fit_dimensions

    successful, errors = {}, {}
    family = jobs[0]["shape_family"]
    for j in jobs:
        if any(j.get(k) != jobs[0].get(k) for k in ("key", "shape_family", "size_group")):
            raise ValueError("Inconsistent shared dimension request")
        try:
            successful[j["id"]] = _estimate(j)
        except (ValueError, ArithmeticError) as exc:
            errors[j["id"]] = str(exc)
    if not successful:
        return {}, errors

    observations, models = zip(*successful.values(), strict=True)
    name = min(models[0], key=lambda k: sum(m[k][-1]["loss"] for m in models))
    initial = [m[name][-1] for m in models]
    reports = fit_dimensions(family, models[0][name][0], observations, initial)
    plans = {}
    for oid, report in zip(successful, reports, strict=True):
        report["size_members"] = list(successful)
        plans[oid] = (*successful[oid], name, report)
    return plans, errors


def fit_template(j: dict, out: Path, *, plan=None) -> dict:
    """Scale visual, collision and cavity meshes identically before deriving mass."""
    kind, object_id = j["kind"], j["id"]
    family = j.get("shape_family")
    if plan is None and family and family not in ("box", "rectangular-hollow"):
        plans, errors = solve_group([j])
        if errors:
            raise ValueError(errors[object_id])
        plan = plans[object_id]
    if plan is not None:
        obs, models, name, report = plan
    else:
        obs, models = _estimate(j)
        name = min(models, key=lambda k: models[k][-1]["loss"])
        report = models[name][-1]

    mesh, parts, cavity, _ = models[name]
    scale = np.asarray(report["scale"])
    for body in [mesh, *parts]:
        body.vertices *= scale
    with Image.open(obs.source) as mask, np.load(j["frame"]) as frame:
        color = np.median(frame["rgb"][np.asarray(mask) > 0], axis=0)
    mesh.visual.vertex_colors = np.tile(
        np.r_[color, 255].astype(np.uint8), (len(mesh.vertices), 1)
    )

    dest = Path(out) / "template" / object_id
    asset = export_asset(mesh, parts, dest, report["T_world_object"], kind, obs.source)
    asset.update(
        geometry_family=name,
        fit=report,
        collision_status="complete",
        local_bbox_dimensions_m=mesh.extents.tolist(),
        tested_family_losses={k: float(m[-1]["loss"]) for k, m in models.items()},
    )
    if cavity is not None:
        cavity.vertices *= scale
        cavity.export(dest / "containment.ply")
        asset["containment_mesh"] = str(dest / "containment.ply")

    if plan is None:
        from .refine import refine_asset

        view = read_observation(j.get("depth") or j["obs"], object_id, initial=False)
        asset = refine_asset(asset, view, dest / "refined")
    if j.get("size_group"):
        asset["size_group"] = j["size_group"]
    (dest / "asset.json").write_text(json.dumps(asset, allow_nan=False))
    return asset
