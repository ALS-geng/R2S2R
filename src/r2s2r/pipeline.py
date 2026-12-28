"""Orchestrate scene requests in input order, parallelizing objects within each scene."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context

from . import worker
from .io import save


def devices():
    import torch

    count = torch.cuda.device_count()
    if not count:
        raise RuntimeError("Reconstruction requires a CUDA GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = visible.split(",") if visible else list(map(str, range(count)))
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError("CUDA_VISIBLE_DEVICES must list distinct, accessible devices")
    return [s.strip() for s in ids]


def scene_request(scene, jobs, root, pools, validate):
    start = time.perf_counter()
    key = scene["key"]
    path = root / "scenes" / key
    # A shared dimension is estimated inside one worker. Other groups can run in parallel.
    groups = {}
    for oid in scene["ids"]:
        j = jobs[oid]
        token = ("group", j["size_group"]) if j.get("size_group") else ("object", oid)
        groups.setdefault(token, []).append(j)
    pending = [
        pools[n % len(pools)].submit(worker.build_group, members, root / "objects" / key)
        for n, members in enumerate(groups.values())
    ]
    results = {oid: record for future in pending for oid, record in future.result().items()}
    stats = validate(path, scene, results)
    stats.update(
        key=key,
        seconds=time.perf_counter() - start,
        errors={oid: r["error"] for oid, r in results.items() if "error" in r},
    )
    save(path / "timing.json", stats)
    return stats


def run(scenes, by_scene, out, pipeline, moge):
    start = time.perf_counter()
    from .validate import validate

    stats = []
    with ExitStack() as stack:
        pools = [
            stack.enter_context(
                ProcessPoolExecutor(
                    1,
                    mp_context=get_context("spawn"),
                    initializer=worker.initialize,
                    initargs=(device, pipeline, moge),
                )
            )
            for device in devices()
        ]
        futures = [p.submit(worker.ready) for p in pools]
        gpu_ids = [f.result() for f in futures]
        ready = time.perf_counter()
        for scene in scenes:
            key = scene["key"]
            try:
                item = scene_request(scene, by_scene[key], out, pools, validate)
            except Exception as exc:
                # A failed scene must remain visible to the caller and to evaluation.
                save(out / "scenes" / key / "error.json", {"error": repr(exc)})
                raise
            stats.append(item)
            print(f"{key} {item['seconds']:.2f}s verified={item['held']}", flush=True)
    return {
        "devices": gpu_ids,
        "startup_s": ready - start,
        "backend_wall_s": time.perf_counter() - start,
        "requests": stats,
        "verified": sum(r["held"] for r in stats),
    }
