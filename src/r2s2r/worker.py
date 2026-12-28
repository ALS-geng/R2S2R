"""One model per visible GPU, reused across scene requests."""

import os
import time

from .io import read, save
from .routes import reconstruct

_model = None


def initialize(device, pipeline, moge):
    # This child sees exactly one device, including for Warp and nvdiffrast.
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[k] = "1"
    for key, val in {
        "LIDRA_SKIP_INIT": "true",
        "ATTN_BACKEND": "sdpa",
        "SPARSE_ATTN_BACKEND": "sdpa",
    }.items():
        os.environ.setdefault(key, val)
    import coacd
    import cv2
    import torch
    from threadpoolctl import ThreadpoolController

    from .backend import Instance  # noqa: F401
    from .generate import load

    global _model
    coacd.set_log_level("error")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ThreadpoolController().limit(limits=1)
    _model = load(pipeline, moge)
    torch.cuda.synchronize()


def ready():
    return os.environ["CUDA_VISIBLE_DEVICES"]


def build_group(jobs, root):
    """Keep the joint fit in memory and preserve per-object errors and independent poses."""
    if len(jobs) == 1:
        j = jobs[0]
        return {j["id"]: build(j, root / j["id"])}
    from .templates import solve_group

    start = time.perf_counter()
    try:
        plans, errors = solve_group(jobs)
    except Exception as exc:  # noqa: BLE001 - A failed shared fit cannot be replaced by guessed dimensions.
        plans = {}
        errors = {j["id"]: f"{type(exc).__name__}: {exc}" for j in jobs}
    elapsed = time.perf_counter() - start
    results = {}
    for j in jobs:
        oid = j["id"]
        results[oid] = build(
            j, root / oid, plan=plans.get(oid), error=errors.get(oid), group_seconds=elapsed
        )
    return results


def build(job, out, *, plan=None, error=None, group_seconds=None):
    import torch

    from .backend import Instance
    from .validate import check_export

    start = time.perf_counter()
    record = {"id": job["id"], "device": ready(), "generated": False}
    family = job.get("shape_family")
    if family is not None:
        record["shape_family"] = family
    if job.get("size_group"):
        record["size_group"] = job["size_group"]
    if group_seconds is not None:
        record["group_fit_seconds"] = group_seconds
    builder = None
    out.mkdir(parents=True)
    try:
        if error is not None:
            raise ValueError(error)
        if group_seconds is not None and plan is None:
            raise ValueError("Missing shared fit")
        builder = Instance(job, out, _model, template_plan=plan)
        route, asset = reconstruct(job["kind"], builder, shape_family=family)
        if asset["id"] != job["id"]:
            raise ValueError("Mismatched output ID")
        record["route"] = route
        if family is not None:
            asset["shape_family"] = family
        asset["is_container"] = bool(
            job.get("is_container") or job["kind"] == "regular_container"
        )
        check_export(asset, out / "repaired")
        torch.cuda.synchronize()
        record["asset"] = asset
    except Exception as exc:  # noqa: BLE001 - keep per-instance failures in the inventory
        record["error"] = f"{type(exc).__name__}: {exc}"
    if builder is not None:
        record["generation_attempted"] = builder.generated
        record["collision"] = builder.search.info
    record["generated"] = (out / "sam" / "generation.json").is_file()
    log = out / "fast" / "rejection.json"
    if log.is_file():
        record["rejection"] = read(log)
    record["seconds"] = time.perf_counter() - start
    save(out / "result.json", record)
    return record
