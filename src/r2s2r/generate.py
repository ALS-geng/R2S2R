"""Run SAM 3D once per selected mask and convert the result to local Z-up axes."""

import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

from .assets import SAM_TO_ZUP
from .sam_boundary import guard_boundary


def _pose_output(result):
    """Record the prediction from this same crop. Only rotation seeds the fit."""

    def vector(name, size):
        v = result.get(name)
        if v is None:
            return None
        if isinstance(v, torch.Tensor):
            v = v.detach().float().cpu().numpy()
        v = np.asarray(v, dtype=float).ravel()
        return v.tolist() if v.size == size and np.isfinite(v).all() else None

    return {
        "rotation_wxyz": vector("rotation", 4),
        "translation": vector("translation", 3),
        "scale": vector("scale", 3),
        "frame": "SAM 3D crop, PyTorch3D local-to-camera, row vectors",
    }


def _crop_intrinsics(K, bounds, side):
    """PIL's pixel centres move by a half pixel under resize, including padding."""
    x0, y0, x1, y1 = bounds
    sx, sy = side / (x1 - x0), side / (y1 - y0)
    pixels = np.array(
        [
            [sx, 0, (0.5 - x0) * sx - 0.5],
            [0, sy, (0.5 - y0) * sy - 0.5],
            [0, 0, 1],
        ]
    )
    return pixels @ K


def load(pipeline, moge):
    """Instantiate a trusted user-supplied SAM 3D Objects config."""
    from unittest.mock import patch

    cfg = OmegaConf.load(pipeline)
    cfg.rendering_engine = "pytorch3d"
    cfg.compile_model = False
    cfg.workspace_dir = str(Path(pipeline).parent)
    cfg.depth_model.model.pretrained_model_name_or_path = str(moge)
    # Honour a local DINOv2 cache during instantiation. Restore torch.hub afterwards.
    local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    load_source = torch.hub.load

    def hub_load(repo_or_dir, model, *args, **kwargs):
        if (
            str(repo_or_dir).split(":")[0] == "facebookresearch/dinov2"
            and (local / "hubconf.py").is_file()
        ):
            repo_or_dir = str(local)
            kwargs["source"] = "local"
            kwargs.pop("trust_repo", None)
            kwargs.pop("skip_validation", None)
        return load_source(repo_or_dir, model, *args, **kwargs)

    with patch.object(torch.hub, "load", hub_load):
        return instantiate(cfg)


def generate(pipe, job, out):
    start = time.monotonic()
    out.mkdir(parents=True)
    with np.load(job["frame"]) as frame:
        im = frame["rgb"]
        K = frame["K"]
    mask = np.array(Image.open(job["mask"])) > 0
    if mask.shape != im.shape[:2] or not mask.any():
        raise ValueError("Expected a nonempty mask aligned to RGB")
    # Pad a square crop with half an instance width of context.
    v, u = np.nonzero(mask)
    cx, cy = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    half = max(np.ptp(u), np.ptp(v)) * 1.0 + 8
    H, W = mask.shape
    x0, y0, x1, y1 = [round(q) for q in (cx - half, cy - half, cx + half, cy + half)]
    pad = ((max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W)))
    im = np.pad(im, pad + ((0, 0),), mode="edge")[
        y0 + pad[0][0] : y1 + pad[0][0], x0 + pad[1][0] : x1 + pad[1][0]
    ]
    mask = np.pad(mask, pad)[y0 + pad[0][0] : y1 + pad[0][0], x0 + pad[1][0] : x1 + pad[1][0]]
    side = 512
    im = np.array(Image.fromarray(im).resize((side, side), Image.BICUBIC))
    mask = (
        np.array(
            Image.fromarray(mask.astype("uint8") * 255).resize((side, side), Image.NEAREST)
        )
        > 0
    )
    rgba = np.concatenate([im, mask[..., None].astype("uint8") * 255], -1)
    with guard_boundary(pipe) as boundary:
        result = pipe.run(
            rgba,
            None,
            0,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=False,
            use_vertex_color=True,
            stage1_inference_steps=None,
        )
    torch.cuda.synchronize()
    mesh = result["glb"]
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry()
    mesh.vertices = np.asarray(mesh.vertices) @ SAM_TO_ZUP.T
    mesh.export(out / "zup-unscaled.ply")
    report = {
        "id": job["id"],
        "category": job["kind"],
        "source_mask": job["mask"],
        "fresh_inference": True,
        "input": "instance crop, square, upsampled",
        "crop_side_px": int(mask.shape[0]),
        "crop_xyxy_exclusive": [x0, y0, x1, y1],
        "crop_K": _crop_intrinsics(K, (x0, y0, x1, y1), side).tolist(),
        "sam_pose": _pose_output(result),
        "native_axis": "y-up",
        "converted_axis": "z-up",
        "transform_determinant": float(np.linalg.det(SAM_TO_ZUP)),
        "metric_scale_fitted": False,
        "mesh": str(out / "zup-unscaled.ply"),
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "mesh_boundary": boundary,
        "seconds": time.monotonic() - start,
    }
    (out / "generation.json").write_text(json.dumps(report, indent=2))
