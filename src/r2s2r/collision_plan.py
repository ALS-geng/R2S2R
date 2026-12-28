"""One collision search for the fast solver."""

import numpy as np
import trimesh


def normalized_frame(bounds, matrix, center, basis):
    """Map fit_inventory's bottom-centred, unit-sized SAM coordinates to the fast solid."""
    lo, hi = bounds
    source = np.eye(4)
    source[:3, :3] *= max(hi - lo)
    source[:3, 3] = np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]
    local = np.eye(4)
    local[:3, :3] = basis.T
    local[:3, 3] = -basis.T @ center
    return local @ matrix @ source


def volume_consistent(raw_mesh, body):
    """Detect large changes in filled cavities before committing to a weak fit."""
    from .surface_voxels import filled_grid

    m = trimesh.load(raw_mesh, force="mesh", process=False)
    low, high = m.bounds
    m.vertices -= np.r_[(low[:2] + high[:2]) / 2, low[2]]
    m.vertices /= max(high - low)
    solid, _ = filled_grid(m, 1 / 128)
    base = solid.sum() / 128**3
    expected = base * np.linalg.det(np.array(body["normalized_to_fast"])[:3, :3])
    return 0.5 * expected <= body["volume"] <= 2 * expected


class Partition:
    def __init__(self, search):
        self.search = search

    def fast(self, mesh, *, check_base=False, mcts_iterations=100):
        parts = self.search(mesh, mcts_iterations=mcts_iterations)
        if not parts:
            raise ValueError("Missing convex parts")
        if check_base and abs(min(p.bounds[0, 2] for p in parts) - mesh.bounds[0, 2]) > 1e-6:
            raise ValueError("Collision mesh changed the support plane")
        return parts
