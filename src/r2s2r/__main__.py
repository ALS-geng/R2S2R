"""CLI for calibrated RGB-D and for repeated calls with precomputed observations."""

import time
from argparse import ArgumentParser
from pathlib import Path

from . import batch
from .io import save
from .prepare import prepare


def arguments():
    parser = ArgumentParser(prog="r2s2r", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="Check a prepared batch without loading CUDA or a model"
    )
    check.add_argument("batch", type=Path)
    for command in ("prepare", "build"):
        p = commands.add_parser(command)
        p.add_argument("--output", required=True, type=Path)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--frame", type=Path)
        p.add_argument("--inventory", type=Path)
        if command == "build":
            source.add_argument("--batch", type=Path)
            p.add_argument("--sam-pipeline", type=Path, required=True)
            p.add_argument("--moge", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "check" and bool(args.frame) != bool(args.inventory):
        parser.error("--frame and --inventory must be specified together")
    return args


def main():
    args = arguments()
    if args.command == "check":
        jobs, scenes = batch.load(args.batch)
        batch.index(jobs, scenes)
        print(f"Valid batch index: {len(scenes)} scenes and {len(jobs)} instances")
        return 0
    if args.command == "build":
        for f in (args.sam_pipeline, args.moge):
            if not f.is_file():
                raise FileNotFoundError(f)
    start = time.perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.frame:
        jobs, scenes = prepare(args.frame, args.inventory, out / "prepared")
    else:
        jobs, scenes = batch.load(args.batch)
    by_scene = batch.index(jobs, scenes)
    save(out / "jobs.json", jobs)
    save(out / "scenes.json", scenes)
    if args.command == "prepare":
        return 0
    from .pipeline import run

    preparation = time.perf_counter() - start
    report = run(scenes, by_scene, out, args.sam_pipeline.resolve(), args.moge.resolve())
    report.update(
        input_s=preparation,
        wall_s=time.perf_counter() - start,
        input_mode="rgbd_and_masks" if args.frame else "prepared_batch",
    )
    save(out / "times.json", report)
    print(f"Verified against predictions: {report['verified']}/{len(scenes)}")
    return 0 if report["verified"] == len(scenes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
