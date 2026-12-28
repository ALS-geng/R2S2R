# Environment

Use Python 3.11 on Linux. The base package supports input preparation and inventory validation. Install it with `python -m pip install -e .` from the project root.

## Geometry environment

Start with a CUDA environment that can run [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) mesh inference. Install its inference dependencies, including PyTorch3D, MoGe and the native sparse operators, using that project's instructions. Make sure [nvdiffrast](https://github.com/NVlabs/nvdiffrast) can compile against the installed PyTorch and CUDA toolkit. The Python extras below do not install these native model dependencies.

```sh
python -m pip install -e '.[geometry]'
export SAM_PIPELINE=/path/to/checkpoints/pipeline.yaml
export MOGE=/path/to/moge/model.pt
export CUDA_VISIBLE_DEVICES=0
python -c 'import r2s2r.backend, r2s2r.templates.refine, nvdiffrast.torch, sam3d_objects'
```

Use trusted checkpoints. Keep all paths referenced by the SAM configuration in its checkpoint directory. Have the DINOv2 code and weights available to the SAM model. The loader recognizes a cached `facebookresearch_dinov2_main` checkout under the PyTorch Hub directory. For offline use, provision dependencies and model caches before starting.

The development geometry environment used Python 3.11, torch 2.8.0, torchvision 0.23.0, PyTorch3D 0.7.8, nvdiffrast 0.4.0, NumPy 1.26.4, SciPy 1.15.3, trimesh 4.6.8 and SAPIEN 3.0.0b1. These are recorded versions, not a freshly validated installation matrix. When SAPIEN already lives in a second environment with the same Python ABI, `R2S2R_PHYSX_SITE` can point to that environment's site-packages as a fallback. Prefer a single environment when installing from scratch.

The reconstruction command starts one process per visible GPU and processes scenes in order, distributing instances within each scene. Each visible device needs space for a full model and fitting. Use `CUDA_VISIBLE_DEVICES` to limit the set. The local discovery server, SAM2 client and geometry environment may require different versions of Transformers. See [discovery](discovery.md).

## Distribution boundary

Obtain SAM 3D Objects, MoGe, DINOv2, Qwen, SAM2, optional simulators and evaluation assets from their respective providers. Their code, checkpoints and datasets retain their own licenses. This source candidate does not grant redistribution rights to those materials.
