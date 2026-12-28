"""Bounded bottom flattening in table-aligned coordinates."""

import cv2
import numpy as np
import trimesh

HULL_VERTS, BASE_VERTS, BASE_MARGIN = (
    64,
    4,
    0.002,
)  # PhysX GPU hull vertex limit; PCM convex-convex manifold keeps <= 4 contacts


def engine_hull(part, zbase):
    """Convex hull of part with at most HULL_VERTS vertices; vertices on the flat base (z <= zbase) are seeded first
    (base polygon simplified to <= BASE_VERTS), the rest added greedily by largest distance outside the current hull."""
    from scipy.spatial import ConvexHull

    H = part.convex_hull
    V = H.vertices
    on = np.flatnonzero(V[:, 2] <= zbase + 1e-6)
    if len(V) <= HULL_VERTS and len(on) <= BASE_VERTS:
        return H
    idx = []
    if len(on) >= 3:
        ring = on[cv2.convexHull(V[on, :2].astype(np.float32), returnPoints=False).ravel()]
        eps = 1e-4
        while True:
            keep = cv2.approxPolyDP(
                V[ring, :2].astype(np.float32).reshape(-1, 1, 2), eps, True
            ).reshape(-1, 2)
            if len(keep) <= BASE_VERTS:
                break
            eps *= 1.5
        idx = [int(ring[np.argmin(np.linalg.norm(V[ring, :2] - k, axis=1))]) for k in keep]
    banned = (
        np.isin(np.arange(len(V)), np.setdiff1d(on, idx)) if idx else np.zeros(len(V), bool)
    )  # other base vertices stay out: the base is exactly the seeded polygon
    idx = list(
        dict.fromkeys(
            idx
            + [
                int(f(np.where(banned, np.nan, V[:, k])))
                for k in range(3)
                for f in (np.nanargmin, np.nanargmax)
            ]
        )
    )
    while len(idx) < 4:
        available = ~np.isin(np.arange(len(V)), idx) & ~banned
        if not available.any():
            raise ValueError("Contact hull cannot form a solid")
        idx.append(
            int(
                np.argmax(np.where(available, np.linalg.norm(V - V[idx].mean(0), axis=1), -1.0))
            )
        )
    while len(idx) < HULL_VERTS:
        h = ConvexHull(V[idx], qhull_options="QJ")
        d = (V @ h.equations[:, :3].T + h.equations[:, 3]).max(1)
        d[banned] = -np.inf
        d[idx] = -np.inf
        j = int(np.argmax(d))
        if d[j] <= 1e-7:
            break
        idx.append(j)
    return trimesh.convex.convex_hull(V[idx])


def base_margin(parts, zbase):
    """Signed distance (m) of the collision centre of mass from the edge of the base polygon (z <= zbase)."""
    vol = np.array([q.volume for q in parts])
    com = (np.array([q.center_mass for q in parts]) * vol[:, None]).sum(0) / vol.sum()
    P = np.vstack([q.vertices for q in parts])
    b = P[P[:, 2] <= zbase + 1e-6][:, :2]
    if len(b) < 3:
        return -1.0
    return float(
        cv2.pointPolygonTest(
            cv2.convexHull(b.astype(np.float32)).reshape(-1, 2),
            (float(com[0]), float(com[1])),
            True,
        )
    )


MAX_CUT_MM = 1.0


def supported_collision(mesh, max_cut_mm=MAX_CUT_MM, *, check_base=False, decompose_fn=None):
    """Return aligned visual and engine hulls; never force a deep support patch."""
    if not np.isfinite(max_cut_mm) or not 0 <= max_cut_mm <= MAX_CUT_MM:
        raise ValueError("Invalid maximum base cut")
    bottom = float(mesh.vertices[:, 2].min())
    hull = mesh.convex_hull
    ratio = float(mesh.volume / hull.volume) if mesh.is_watertight and mesh.volume > 0 else 0.0
    if ratio < 0.9:
        from .collision import decompose

        if decompose_fn is not None:
            decompose = decompose_fn
        components = decompose(mesh, check_base=True) if check_base else decompose(mesh)
        parts = [engine_hull(q, bottom) for q in components]
        margin = base_margin(parts, bottom)
        return mesh, parts, 0.0, margin, ratio
    # A no-cut fallback preserves measured geometry and lets the physics solver
    # settle the object rather than sculpting a large artificial contact patch.
    fallback = None
    for depth in np.unique(np.r_[np.arange(0, max_cut_mm, 0.25), max_cut_mm]):
        z = bottom + depth / 1000
        if z >= mesh.bounds[1, 2] - 1e-6:
            break
        candidate = mesh
        if depth:
            candidate = mesh.copy()
            verts = candidate.vertices.copy()
            verts[:, 2] = np.maximum(verts[:, 2], z)
            candidate.vertices = verts
        parts = [engine_hull(candidate, z)]
        margin = base_margin(parts, z)
        result = (
            candidate,
            parts,
            float(depth),
            margin,
            float(candidate.volume / candidate.convex_hull.volume),
        )
        if margin >= BASE_MARGIN:
            return result
        if not depth:
            fallback = result
    if fallback is None:
        raise ValueError("Degenerate mesh")
    return fallback
