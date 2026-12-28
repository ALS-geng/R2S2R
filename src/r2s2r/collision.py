import numpy as np
import trimesh


def decomposition_mesh(mesh):
    if not mesh.is_watertight:
        raise ValueError("CoACD input must have a closed volume; repair and validate it first")
    proxy = mesh
    if len(mesh.faces) > 10000:
        candidate = mesh.simplify_quadric_decimation(face_count=10000)
        candidate.fix_normals()
        if (
            candidate.is_watertight
            and candidate.volume > 0
            and abs(candidate.volume / mesh.volume - 1) < 0.05
        ):
            proxy = candidate
    return proxy


def decompose(mesh, seed=2026, *, check_base=False, mcts_iterations=100):
    import coacd

    proxy = decomposition_mesh(mesh)
    if check_base and abs(proxy.bounds[0, 2] - mesh.bounds[0, 2]) > 1.0e-6:
        raise ValueError("Simplified collision mesh changed the support plane")
    result = coacd.run_coacd(
        coacd.Mesh(np.asarray(proxy.vertices), np.asarray(proxy.faces)),
        threshold=0.05,
        preprocess_mode="auto",
        resolution=2000,
        mcts_iterations=mcts_iterations,
        seed=seed,
    )
    parts = []
    for index, (v, f) in enumerate(result):
        p = trimesh.Trimesh(vertices=v, faces=f, process=True)
        p.fix_normals()
        if not p.is_convex or not p.is_watertight or p.volume <= 0:
            print(
                "COACD_PART_CHECK",
                index,
                {
                    "convex": bool(p.is_convex),
                    "closed": bool(p.is_watertight),
                    "volume": float(p.volume),
                    "vertices": len(p.vertices),
                },
                flush=True,
            )
            # Each decomposition output is already intended to be a convex component.
            # Rebuild its hull from those component vertices, never from the whole object.
            p = p.convex_hull
        if not p.is_convex or not p.is_watertight or p.volume <= 0:
            raise ValueError("Invalid convex collision component " + str(index))
        parts.append(p)
    return parts
