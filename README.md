# R2S2R reconstruction

English · [简体中文](README.zh-CN.md)

Build a rigid tabletop scene from a single calibrated RGB-D view. Each exported body includes a visual mesh, convex collision parts, metric pose, material and mass. A CPU PhysX check verifies the assembled scene at rest.

**0.1.0rc2.** This candidate uses Qwen4 for local discovery. It limits nonuniform scaling in generated shapes and rechecks any proposed rest-pose changes against the input image and depth. Results from the earlier release do not transfer to this version.

## Pipeline overview

1. **Identify objects.** Supply an inventory and masks, or run [discovery](docs/discovery.md). Qwen predicts boxes and shape families, SAM2 segments each instance, and depth can reveal missed regions.
2. **Recover metric observations.** [Preparation](src/r2s2r/prepare.py) uses camera calibration to turn depth pixels into 3D points in world coordinates. It reads or estimates the tabletop plane and extracts each object's points using its mask.
3. **Reconstruct each object.** [Routing](src/r2s2r/routes.py) selects a method by shape. For example, a box gets a fitted cuboid, an open bowl gets a hollow template, and an irregular toy gets a SAM 3D mesh aligned to the measured depth and silhouette.
4. **Assemble and verify.** Each object gets a visual mesh and convex collision parts. [Scene validation](src/r2s2r/validate.py) checks stability in PhysX and projects proposed pose changes back into the camera view to compare them with the original masks and depth. Read the final poses and verification status from `scenes/<key>/physics-manifest.json`.

## Start here

1. Use a registered, rectified [RGB-D frame](docs/input.md) and predicted instance masks. The optional [discovery stage](docs/discovery.md) uses one full-frame query to a local Qwen server, SAM2 and depth-based recovery. Discovery and reconstruction can run in separate environments.
2. [Install the geometry dependencies](docs/setup.md). Supply a local SAM 3D Objects configuration and MoGe checkpoint. The backend uses one persistent model per visible CUDA device.
3. Use a new directory for each output.

```sh
# Optional if you have an inventory already. Requires the local service.
python -m r2s2r.discover --frame frame.npz --output detected

# In the geometry environment
r2s2r build --frame frame.npz --inventory detected/inventory.json \
  --sam-pipeline "$SAM_PIPELINE" --moge "$MOGE" --output runs/scene
```

For repeated comparisons, prepare the observations once and keep the same masks.

```sh
r2s2r prepare --frame frame.npz --inventory detected/inventory.json --output runs/input
r2s2r check runs/input
r2s2r build --batch runs/input --sam-pipeline "$SAM_PIPELINE" --moge "$MOGE" --output runs/batch
```

The [input guide](docs/input.md) specifies the file format and batch index. The check command validates file references and instance identity without loading a model. Use only trusted model configurations and prepared inputs.

## One routing policy

Read [routes.py](src/r2s2r/routes.py) for the full decision tree and [backend.py](src/r2s2r/backend.py) for the corresponding operations. Task names, ground truth, asset IDs and benchmark selection flags are absent from the decision tree.

| Predicted geometry | Reconstruction |
|---|---|
| Thin | Extrude the measured footprint to its estimated support. |
| Regular solid | Fit a cube with one edge length, a cuboid with three dimensions, or a cylinder or regular prism with a diameter and height. |
| Regular container | Fit the selected hollow rim family with a separate cavity. Compare three tapers within that family. |
| Irregular | Generate once with SAM 3D. Compare the model orientation, when available, with 24 geometric hypotheses in the same support frame. Refine the solid and check its collider. |

Qwen selects the shape family in the same request as detection. The table applies to predictions with an explicit `shape_family`. Depth constrains the fit and can reject an instance. Only older inventories and recovered proposals without a family retain the previous primitive shortcuts and template search. See the [family vocabulary](src/r2s2r/shapes.py).

Qwen can assign a scene-local `size_group` to matching instances. Each group uses one set of metric dimensions estimated from RGB-D. Each object keeps an independent pose, mask and color. The backend aligns interchangeable box axes and initializes the shared dimensions with the per-axis medians of the individual fits. A joint fit updates one size vector and separate tabletop translations and headings. The whole group retains the common seed if any member fails the depth or silhouette update checks. See [metric fitting](src/r2s2r/templates/metric.py). Incorrect visual grouping can bias all members.

The initial fit of a generated mesh uses one metric scale. Per-axis scales for a generated mesh must stay within a max/min ratio of 1.10. The local retry uses uniform scaling. The solver never extrudes a partial depth cloud into a convex visual substitute. On rejection, retain the raw mesh, the fit transform if available and the reason in `fast/rejection.json`. These files are diagnostic and the instance is missing from the physical scene.

## Outputs

- `scenes/<key>/physics-manifest.json` is authoritative. Keep the referenced files with it. Each asset has a local-to-world transform `T_world_object`. Coordinates are Z-up, in metres. Material and uniform density are defaults.
- `verified` requires a nonempty inventory, an export for every supplied prediction and three independent rest checks after a support-pose proposal. These run at 240 Hz for 2 s, 250 Hz for 2 s and 240 Hz for 5 s. Limits are 5 mm of displacement, 5 degrees of rotation and peak speeds after 1.5 s of 0.01 m/s and 0.05 rad/s. The support is a near-horizontal plane represented by a 4 m square slab. A proposed pose also needs visual approval. See `reprojection.json` for the before and after comparison. Refused proposals revert to their original transforms and invalidate the whole scene check.
- `verified` cannot detect a missed object or false positive. To measure completeness, compare the predictions with independent references. Static stability does not establish grasp success, dynamic fidelity or a match to real material properties.
- `objects/<key>/<id>/result.json` records each route, failure and timing. The per-object pose precedes final scene validation. `scenes/<key>/timing.json` records retries and elapsed time. `times.json` includes cold startup, requests, shutdown and total time from input processing. Discovery has its own timer.
- A size group runs in one worker. Its members report the same `group_fit_seconds`, counted once per group. Their individual `seconds` cover subsequent export and checking. Use the scene timer for elapsed time.
- A completed batch with any unverified scene exits with status 1 and retains the full report. A fatal configuration or process error can stop the batch without a final report. Only evaluate completed batches.
