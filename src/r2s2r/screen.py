"""Choose a convex cover on shape evidence only, before simulation."""

import time

from threadpoolctl import threadpool_limits

from .collision import decompose
from .local_hulls import ConvexHull, QhullError, local_parts, np, occupancy, wp


@wp.kernel
def test(
    pts: wp.array(dtype=wp.vec3),
    planes: wp.array(dtype=wp.vec4),
    loc: wp.array(dtype=wp.int32),
    lo: wp.array(dtype=wp.vec3),
    hi: wp.array(dtype=wp.vec3),
    n: int,
    mask: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    x = pts[i]
    for j in range(n):
        a = lo[j]
        b = hi[j]
        if (
            x[0] < a[0]
            or x[1] < a[1]
            or x[2] < a[2]
            or x[0] > b[0]
            or x[1] > b[1]
            or x[2] > b[2]
        ):
            continue
        valid = bool(True)  # noqa: UP018 - Warp mutable variable inside dynamic loop
        for k in range(loc[j], loc[j + 1]):
            eq = planes[k]
            if x[0] * eq[0] + x[1] * eq[1] + x[2] * eq[2] + eq[3] > 0.0000001:
                valid = False
                break
        if valid:
            mask[i] = 1
            break


def union(files, p):
    dev = "cuda:0"
    xyz = wp.array(p, dtype=wp.vec3, device=dev)
    cloud = [np.asarray(f.vertices, dtype="f").astype(float) for f in files]
    eq = [ConvexHull(v).equations for v in cloud]
    params = [
        wp.array(z, dtype=t, device=dev)
        for z, t in [
            (np.vstack(eq), wp.vec4),
            (np.r_[0, np.cumsum(list(map(len, eq)))], wp.int32),
            (np.stack([v.min(0) for v in cloud]), wp.vec3),
            (np.stack([v.max(0) for v in cloud]), wp.vec3),
        ]
    ]
    mask = wp.zeros(len(p), dtype=wp.int32, device=dev)
    wp.launch(test, dim=len(p), inputs=[xyz, *params, len(eq), mask], device=dev)
    return mask.numpy().astype(bool)


class Search:
    def __init__(self):
        self.info = {"attempts": []}

    def cover(self, m, levels=(4, 9)):
        start = time.monotonic()
        points = np.random.default_rng(2026).uniform(*m.bounds, size=(65536, 3)).astype("f")
        ref = occupancy(m, points)
        for n in levels:
            cut = 0.90 if n == 4 else 0.80
            item = {"grid": n}
            self.info["attempts"].append(item)
            try:
                parts = local_parts(m, n)
                if any(not h.is_convex or not h.is_volume for h in parts):
                    raise ValueError("invalid hull")
                pred = union(parts, points)
                iou = float((ref & pred).sum() / max(1, (ref | pred).sum()))
                miss = float((ref & ~pred).sum() / max(1, ref.sum()))
                item.update(iou=iou, miss=miss, parts=len(parts))
                if ref.any() and iou >= cut and miss <= 0.05:
                    self.info.update(grid=n, seconds=time.monotonic() - start)
                    return parts
            except (ValueError, QhullError) as exc:
                item.update(reason=str(exc)[:120])
        self.info.update(grid=0, seconds=time.monotonic() - start)
        return None

    def __call__(self, m, *, mcts_iterations=100):
        parts = self.cover(m)
        if parts is not None:
            return parts
        t = time.monotonic()
        with threadpool_limits(limits=3, user_api="openmp"):
            parts = decompose(m, mcts_iterations=mcts_iterations)
        self.info.update(cpu_s=time.monotonic() - t)
        return parts
