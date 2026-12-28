# Single-frame input

Start with one rectified, registered RGB-D frame. The [optional local discovery frontend](discovery.md) produces the inventory below. You can also supply masks and shape categories from your own segmenter. Object names, task labels, reference poses and CAD models are unnecessary.

## Camera archive

Save these arrays with `numpy.savez` in `frame.npz`.

| Key | Type and shape | Meaning |
|---|---|---|
| `rgb` | uint8 H × W × 3 | RGB channel order |
| `depth` | floating point H × W | Optical-axis Z in metres registered to RGB. Nonpositive and nonfinite values denote missing depth. |
| `K` | 3 × 3 | Rectified OpenCV intrinsics in pixels, zero skew, integer pixel centres |
| `T_world_cam` | 4 × 4 | Rigid transform from OpenCV camera coordinates (right, down, forward) to a Z-up world frame, translation in metres |

Rectify the RGB image, registered depth and masks together. If present, the distortion vector `D` must be zero. The table should occupy the dominant horizontal plane of the frame.

## Inventory

Save a JSON file alongside the masks. Each mask must be a nonempty, single-channel image matching the depth resolution. Positive values denote foreground. Paths must be relative to the JSON file and stay under its directory.

```json
{
  "key": "scene01",
  "table": {"normal": [0, 0, 1], "offset_m": -0.72},
  "objects": [
    {"id": "a", "kind": "regular_container", "shape_family": "round-hollow", "mask": "masks/a.png"},
    {"id": "b", "kind": "regular_solid", "shape_family": "box", "mask": "masks/b.png"}
  ]
}
```

- Use unique conservative file identifiers matching `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`. The optional scene key defaults to `scene`.
- Select `thin` for low planar regions, `regular_solid` for solid primitives, `regular_container` for open containers and `irregular` for other shapes. Keep the segmenter's complete prediction list, including empty scenes.
- The bundled frontend maps Qwen's `geometry` to `shape_family` and derives `kind` from [FAMILY_KIND](../src/r2s2r/shapes.py). Supplying a family locks the reconstruction to that family. Omitting it retains the older coarse-category policy. Preparation and batch checks reject unknown or inconsistent choices.
- Optional `size_group` values are scoped to one scene. Use the same short identifier, such as `g1`, only for matching dimensions of one explicit regular family. An identifier starts with an ASCII letter or digit, followed by up to 31 ASCII letters, digits, underscores or hyphens. Omit it or use an empty string for independent sizing. Shared vessels also use the same taper. The backend records the contributing IDs in `fit.size_members` and the XYZ template scale in metres in `fit.scale`.
- Mark a complex open vessel as `irregular` with `"is_container": true` to skip solid primitive substitutions. The flag is implicit for `regular_container`. The flag alone cannot verify the interior.
- The optional plane satisfies `normal · world_point + offset_m = 0` with unit upward normal. In this example the table is 0.72 m above the origin. Omitting `table` enables deterministic support estimation. Static validation requires a normalized Z component of at least 0.9999.
- An optional top-level `robot_mask` uses the same file convention to mark robot occlusions.

## Convert detector output

Skip this conversion for the bundled frontend. For external predictions with supported `decision.category` values and a separate `planar_regions` list, this example keeps every prediction. Resolve any unknown categories before conversion.

```python
import json
from pathlib import Path

folder = Path("predictions")
pred = json.loads((folder / "inventory.json").read_text())
objects = [
    {"id": p["id"], "mask": p["mask"], "kind": p["decision"]["category"]}
    for p in pred["objects"]
]
objects.extend(
    {"id": p["id"], "mask": p["mask"], "kind": "thin"}
    for p in pred.get("planar_regions", [])
)
scene = {"key": "scene01", "objects": objects}
if (folder / "support.json").is_file():
    scene["table"] = json.loads((folder / "support.json").read_text())
(folder / "scene.json").write_text(json.dumps(scene, indent=2))
```

## Check the input independently

```python
from pathlib import Path
from r2s2r.prepare import prepare

jobs, scenes = prepare(Path("frame.npz"), Path("predictions/scene.json"), Path("prepared"))
print(len(jobs), scenes[0]["ids"])
```

Use a new output directory. This call checks calibration and masks, unprojects registered depth into world coordinates, and writes the per-instance observations. The returned records reference absolute paths in that directory. Distribute the frame, inventory and masks together and rerun preparation on the target machine.

## Prepared batches

The CLI writes `jobs.json` and `scenes.json` next to the prepared observations. Each is a JSON array. To combine single-scene directories, give each inventory a unique key before preparation, concatenate each array in the same scene order and retain the referenced directories. The following example writes only the two indices.

```python
from pathlib import Path
from r2s2r.batch import index, load
from r2s2r.io import save

jobs, scenes = [], []
for path in sorted(Path("inputs").iterdir()):
    items, requests = load(path)
    jobs.extend(items)
    scenes.extend(requests)
index(jobs, scenes)
out = Path("batch")
out.mkdir()
save(out / "jobs.json", jobs)
save(out / "scenes.json", scenes)
```
