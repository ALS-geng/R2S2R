"""Calibrated camera utilities."""

import numpy as np


def unproject(depth, K, T):
    y, x = np.indices(depth.shape)
    ray = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(depth)], -1)
    return (ray * depth[..., None]) @ T[:3, :3].T + T[:3, 3]


def crop(mask, pad=24):
    # Local fragments keep native resolution and the full 24 hypotheses in GPU memory.
    y, x = np.nonzero(mask)

    def limits(t, size):
        lo = max(0, (t.min() - pad) // 8 * 8)
        hi = min(size, ((t.max() + 1 + pad + 7) // 8) * 8)
        return slice(lo, hi)

    return limits(y, mask.shape[0]), limits(x, mask.shape[1])
