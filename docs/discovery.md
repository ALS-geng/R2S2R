# Optional local instance discovery

This step accepts the [rectified frame archive](input.md) and writes a directly usable inventory. You can skip it when masks and geometry classes are already available.

## Setup

Use CUDA and two environments on the same machine. Install the discovery client with `pip install -e '.[discovery]'` in an environment with compatible CUDA builds of PyTorch and torchvision. Keep vLLM in its own environment. Prepare local copies of Qwen4-35B-A3B or its official FP8 variant and SAM2.1 Hiera Small under their respective model licenses.

Start the Qwen service in the vLLM environment. Use a version with Qwen4 support such as vLLM 0.36.0. Assign visible GPUs to the server and client separately as needed.

```sh
vllm serve "$QWEN_DIR" --served-model-name Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 8123 --max-model-len 32768 --max-num-seqs 1 \
  --gpu-memory-utilization 0.92 --enforce-eager --reasoning-parser qwen4 --trust-remote-code
```

In the client environment, set `SAM2_DIR` to a local Transformers model directory. The reference model is `facebook/sam2.1-hiera-small`, revision `ee5bba1d82bb8749febdf90f45e84b687142ba03`. Omitting `--sam2` looks up that revision in the local Hugging Face cache.

```sh
python -m r2s2r.discover --frame frame.npz --output detected --sam2 "$SAM2_DIR"
r2s2r prepare --frame frame.npz --inventory detected/inventory.json --output batch
r2s2r check batch
```

Use fresh output directories. The client sends one full RGB image and a fixed prompt to the service on `127.0.0.1`. Use `--port` and `--model` to change the port and served name. There is no remote provider fallback or automatic retry.

Only enable remote code after inspecting and pinning the local model files. For FP8, set the same `Qwen/Qwen4-35B-A3B-FP8` name on both `--served-model-name` and `--model`. The discovery client requests reasoning effort off.

Pass `--scope "Include movable workpieces and receptacles. Exclude mounted equipment and cables."` for a scoped request. This disables recovery of unlabelled depth components that could reintroduce excluded items. The model interprets the scope, so inspect `qwen.json` for its original proposals and actual model ID. The `is_container` property is independent of shape complexity.

## Outputs and limits

The response includes `geometry` and `size_group` for each detection. Qwen can choose `cube` when all three edges appear equal and `box` for other cuboids or uncertain aspect ratios. It may group matching regular objects across different colors or poses. An empty group means independent sizing. The model supplies no lengths. A cube can be independent, and grouped objects need not be cubes.

Inspect `qwen.json` for the original decision and `detections.json` for conflicts. Incompatible families, malformed group identifiers and groups with fewer than two accepted instances do not activate sharing. A missed or mistaken size match remains possible from a single view. The physical checks only test stability.

- Qwen returns a bounding box and a concrete geometry family per object. SAM2 segments the boxes in a batch. Height checks can reject unsupported detections. They preserve the predicted family even for shallow objects. A simultaneous solid or thin prediction and vessel flag is recorded as a conflict and sent to the irregular vessel route. A hollow geometry always carries a vessel flag.
- The selected `shape_family` passes through preparation, each job and the scene manifest. For explicit solid families, `tested_family_losses` contains only the single chosen template. Hollow templates still fit three tapers of the chosen rim shape. If the selected fit fails, no other family takes its place.
- Unscoped discovery can prompt a second SAM2 pass for uncovered depth components without another Qwen call. A clipped component is eligible for direct depth recovery when evidence of table support exceeds edge clipping. Such proposals have no explicit family.
- `inventory.json` contains the estimated support plane and one record per retained mask. Relative PNG paths are valid inside the output directory. An empty prediction remains an empty inventory. `detections.json` records the parsed boxes, invalid boxes and accepted mask scores. The prefixes `c`, `d` and `u` indicate Qwen boxes, depth-prompted masks and direct depth recovery.
- `timing.json` includes the service-reported token usage when available, request count, SAM2 initialization, query time, segmentation and recovery time, and total elapsed time in seconds. Total time excludes server startup and subsequent reconstruction. This single-frame command initializes SAM2 on every invocation.

The method assumes a dominant, near-horizontal tabletop. Occlusion, transparent surfaces and clipped objects can still produce missing or extra instances. Preserve the full prediction list when comparing reconstruction methods.
