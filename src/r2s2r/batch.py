"""Validate the prepared observation contract before loading any model."""

from pathlib import Path

from .io import read
from .prepare import KINDS, _identifier
from .shapes import validate_family, validate_size_group


def _file(path):
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Prepared inputs require an existing absolute file: {path}")
    return path


def _check_instance(j, path):
    obs = read(_file(path))
    _file(Path(path).parent / "scene-observations.npz")
    matches = [row for row in obs["objects"] if row["id"] == j["id"]]
    # Older inventories kept planar regions outside the volumetric object array.
    if j["kind"] == "thin" and not matches:
        return
    if len(matches) != 1 or matches[0]["category"] != j["kind"]:
        raise ValueError(f"Invalid observation identity for {j['key']}/{j['id']}")
    target = matches[0]
    if target.get("shape_family") != j.get("shape_family"):
        raise ValueError(f"Inconsistent shape_family for {j['key']}/{j['id']}")
    if target.get("size_group", "") != j.get("size_group", ""):
        raise ValueError(f"Inconsistent size_group for {j['key']}/{j['id']}")
    if not _file(target["mask"]).samefile(j["mask"]):
        raise ValueError(f"Inconsistent masks for {j['key']}/{j['id']}")
    _file(target["observation_file"])
    _file(obs["source_manifest"])


def index(jobs, scenes):
    if not scenes:
        raise ValueError("An empty batch has no scene requests")
    by_scene = {}
    group_families = {}
    expected = set()
    for row in scenes:
        key = _identifier(row["key"])
        if key in by_scene:
            raise ValueError(f"Duplicate scene {key}")
        _file(row["observations"])
        by_scene[key] = {}
        group_families[key] = {}
        for oid in row["ids"]:
            pair = key, _identifier(oid)
            if pair in expected:
                raise ValueError(f"Duplicate instance: {pair}")
            expected.add(pair)
    for j in jobs:
        pair = j["key"], j["id"]
        if pair not in expected:
            raise ValueError(f"Unexpected or duplicate job: {pair}")
        expected.remove(pair)
        if j["kind"] not in KINDS:
            raise ValueError(f"Unknown kind: {j['kind']}")
        validate_family(j["kind"], j.get("shape_family"))
        validate_size_group(j, group_families[j["key"]])
        for k in ("obs", "mask", "frame"):
            _file(j[k])
        _check_instance(j, j["obs"])
        if j["kind"] in ("regular_solid", "regular_container"):
            _check_instance(j, j["depth"])
        by_scene[j["key"]][j["id"]] = j
    if expected:
        raise ValueError(f"Missing jobs: {sorted(expected)}")
    return by_scene


def load(directory):
    return read(directory / "jobs.json"), read(directory / "scenes.json")
