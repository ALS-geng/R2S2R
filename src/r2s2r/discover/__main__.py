"""Detect tabletop instances with a single full-frame query to a local Qwen server."""

import argparse
from pathlib import Path
from time import perf_counter

from PIL import Image

from ..io import save
from ..prepare import _identifier, _plane, _read_frame
from .masks import select
from .models import QWEN, REV, SAM, ask_once, load_segmenter, parse_boxes


def discover(frame, out, key, ask, predict, timing, *, scope=None):
    """Save only measured inputs, predicted instances and diagnostic records."""
    if scope is not None and not scope.strip():
        raise ValueError("Expected a nonempty reconstruction scope")
    timing.update(scope=scope, depth_recovery=scope is None)
    rgb, depth, _, _, world = _read_frame(frame)
    table = _plane(None, world)
    height = world @ table["normal"] + table["offset_m"]
    image = Image.fromarray(rgb)
    t0 = perf_counter()
    timing["vlm_calls"] = 1
    items, timing["usage"] = ask(image) if scope is None else ask(image, scope=scope)
    timing["qwen_s"] = perf_counter() - t0
    save(
        out / "qwen.json",
        {
            "requested_model": timing.get("model"),
            "response_model": timing.get("response_model"),
            "scope": scope,
            "usage": timing["usage"],
            "objects": items,
        },
    )
    boxes, invalid = parse_boxes(items, image.size)
    t1 = perf_counter()
    selected = select(
        image, boxes, predict, depth, height, table["rise_threshold_m"], recover=scope is None
    )
    timing["segmentation_and_recovery_s"] = perf_counter() - t1
    objects = []
    for row, mask in selected:
        path = out / (row["id"] + ".png")
        Image.fromarray(mask).save(path)
        obj = {
            "id": row["id"],
            "kind": row["kind"],
            "mask": path.name,
            "is_container": row["is_container"],
        }
        for field in ("shape_family", "size_group"):
            if field in row:
                obj[field] = row[field]
        objects.append(obj)
    save(
        out / "detections.json",
        {"boxes": boxes, "invalid": invalid, "accepted": [row for row, _ in selected]},
    )
    save(
        out / "inventory.json",
        {"key": key, "table": table, "scope": scope, "objects": objects},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key", type=_identifier, default="scene")
    parser.add_argument("--port", type=int, default=8123, help="Loopback vLLM port")
    parser.add_argument("--model", default=QWEN, help="Local vLLM served model name")
    parser.add_argument(
        "--scope",
        type=str.strip,
        help="Describe the items to include or exclude. Disables unlabelled depth proposals.",
    )
    parser.add_argument(
        "--sam2", type=Path, help="Local SAM2.1 Hiera Small checkpoint directory"
    )
    args = parser.parse_args()
    if args.scope == "":
        parser.error("--scope must contain a nonempty description")
    if args.sam2 is not None and not args.sam2.is_dir():
        parser.error("--sam2 requires a local Transformers model directory")
    args.output.mkdir(parents=True, exist_ok=False)
    timing = {
        "model": args.model,
        "scope": args.scope,
        "sam2": str(args.sam2 or f"{SAM}@{REV}"),
        "vlm_calls": 0,
    }
    start = perf_counter()
    try:
        predict = load_segmenter(args.sam2)
        timing["sam2_load_s"] = perf_counter() - start

        def ask(image, *, scope=None):
            return ask_once(image, args.port, args.model, scope=scope, metadata=timing)

        discover(args.frame, args.output, args.key, ask, predict, timing, scope=args.scope)
    except Exception as exc:
        timing["error"] = str(exc)
        raise
    finally:
        timing["elapsed_s"] = perf_counter() - start
        save(args.output / "timing.json", timing)


if __name__ == "__main__":
    main()
