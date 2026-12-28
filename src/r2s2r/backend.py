"""Construct one instance using only its observations and the shared generation model."""

import gc
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from . import assets, fast_geometry, solid_retry, thin_solid
from . import depth_shapes as ds
from .apply_rest import simulate
from .generate import generate
from .io import read, save
from .screen import Search


def planar(j, out, plane):
    with np.load(Path(j["obs"]).parent / "scene-observations.npz") as sc:
        mask = np.asarray(Image.open(j["mask"])) > 0
        g = thin_solid.reconstruct(sc["world"], mask, plane)
    with np.load(j["frame"]) as frame:
        color = np.r_[np.median(frame["rgb"][mask], axis=0), 255].astype("uint8")
    g.mesh.visual.vertex_colors = np.tile(color, (len(g.mesh.vertices), 1))
    dest = out / "thin" / j["id"]
    a = assets.export_asset(
        g.mesh, [g.mesh.copy()], dest, g.transform, "regular_solid", j["mask"]
    )
    for path in [a["visual_mesh"], *a["collision_parts"]]:
        m = trimesh.load(path, force="mesh", process=False)
        if not (m.is_volume and m.is_convex):
            raise ValueError("Invalid exported prism")
    a.update(
        collision_status="complete",
        geometry_family="thin-prism",
        fit=g.evidence,
        local_bbox_dimensions_m=g.mesh.extents.tolist(),
    )
    save(dest / "asset.json", a)
    return a


class Instance:
    def __init__(self, job, out, model, *, template_plan=None):
        self.j = job
        self.i = job["id"]
        self.out = out
        self.model = model
        self.template_plan = template_plan
        self.plane = read(job["obs"])["table"]
        self.proposal = None
        self.search = Search()
        self.generated = False

    def thin(self):
        return planar(self.j, self.out, self.plane)

    def template(self):
        from .templates import fit_template

        return fit_template(self.j, self.out, plan=self.template_plan)

    def view(self):
        with np.load(Path(self.j["obs"]).parent / "scene-observations.npz") as inputs:
            return ds.View(inputs, self.plane)

    def publish(self, candidate, subdir):
        a = ds.publish(candidate, self.j["frame"], self.j["mask"], self.i, self.out / subdir)
        a["category"] = self.j["kind"]
        save(self.out / subdir / self.i / "asset.json", a)
        return a

    def primitive(self, previous=None):
        if self.j.get("is_container"):
            return None
        best, _ = self.view().choose(self.j["mask"], previous)
        if best is not None and best[1].is_volume and best[1].is_convex:
            return self.publish(best, "primitive")

    def early(self):
        if self.j.get("is_container"):
            return None
        self.proposal = ds.proposal(self.j["obs"], self.i)
        if ds.qualified(self.proposal):
            return self.publish(self.proposal, "primitive")

    def fast(self):
        self.generated = True
        generate(self.model, self.j, self.out / "sam")
        torch.cuda.synchronize()
        gc.collect()
        env = {"table_observation": self.plane, "physics_material": assets.DEFAULT_MATERIAL}
        a = fast_geometry.reconstruct(
            self.j["frame"],
            self.j["obs"],
            self.i,
            self.out / "sam/zup-unscaled.ply",
            self.out / "fast",
            admit_retry=lambda asset: solid_retry.stable(asset, env, simulate),
            collision_search=self.search,
            candidate=self.proposal,
        )
        if a["geometry_family"] == "sam3d" and self.search.info.get("grid"):
            a["solidified"]["collision"] = "local-hulls"
            a["fit"].pop("coacd_iterations", None)
            save(Path(a["visual_mesh"]).parent / "asset.json", a)
        return a
