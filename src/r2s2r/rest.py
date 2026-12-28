"""Nearest stable orientation on a horizontal table. All distances are in metres."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def rest_pose(vertices, center, pose, normal, height, max_angle=25.0, max_gap=0.004):
    """Use cooked local collision vertices and local center of mass. Return None on abstention."""
    R, t = pose[:3, :3], pose[:3, 3]
    com = R @ center + t
    p = (vertices - center) @ R.T
    if abs(min(p @ normal) + com @ normal - height) > max_gap:
        return None
    hull = ConvexHull(p)
    # For a supporting triangle, the perpendicular foot of the COM must
    # lie between all three edges. Their signed areas must agree.
    up = -hull.equations[:, :3]
    tri = p[hull.simplices]
    side = np.einsum("ijk,ik->ij", np.cross(tri, np.roll(tri, -1, axis=1)), up)
    stable = (side.min(axis=1) >= -1.0e-14) | (side.max(axis=1) <= 1.0e-14)
    cos = up @ normal
    if not stable.any():
        return None
    j = np.where(stable, cos, -np.inf).argmax()
    if cos[j] < np.cos(np.radians(max_angle)):
        return None
    axis = np.cross(up[j], normal)
    sine = np.linalg.norm(axis)
    Q = Rotation.from_rotvec(axis * (np.arctan2(sine, cos[j]) / max(sine, 1.0e-15))).as_matrix()
    # Keep the horizontal COM fixed and lower the selected face onto the table.
    out = pose.copy()
    out[:3, :3] = Q @ R
    dz = height - com @ normal - (p @ up[j]).min()
    out[:3, 3] = com + dz * normal - out[:3, :3] @ center
    return out
