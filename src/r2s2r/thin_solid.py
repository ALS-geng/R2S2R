"""Single-view thin object reconstruction. Lengths are in metres.

Only a candidate already segmented by the discovery stage is considered. The
visible top is extruded to its estimated local support, assuming table contact
and locally constant thickness. A single view does not establish movability,
the underside shape, or hidden geometry beyond the image.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import trimesh


@dataclass
class ThinSolid:
    mesh: trimesh.Trimesh
    transform: np.ndarray
    evidence: dict


class Reject(ValueError):
    """No independent, thin, locally raised footprint can be confirmed."""


def _prism(ring, height):
    """Two copies of a CCW convex polygon with consistent side winding."""
    n = len(ring)
    vertices = np.vstack([np.c_[ring, np.full(n, z)] for z in (-height / 2, height / 2)])
    faces = []
    for i in range(1, n - 1):
        faces.extend([(0, i + 1, i), (n, i + n, i + 1 + n)])
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(i, j, j + n), (i, j + n, i + n)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not mesh.is_volume or not mesh.is_convex:
        raise Reject("invalid extrusion")
    return mesh


def reconstruct(world, mask, table, band=0.008, min_pixels=50):
    """Return geometry in a local frame, a world pose and observation diagnostics.

    'band' is the support rejection width used by the original RGB-D front end.
    The method may also recover gentle relief below this width. Disconnected
    or strongly concave masks, and candidates with no observed floor are omitted.
    """
    mask = np.asarray(mask, bool)
    if world.shape != mask.shape + (3,) or mask.sum() < min_pixels:
        raise Reject("mask or depth shape")
    normal = np.array(table["normal"], dtype=float)
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm <= 0:
        raise Reject("invalid table plane")
    normal /= norm
    offset = float(table["offset_m"]) / norm
    height = world @ normal + offset
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~mask
    nearby = height[ring & np.isfinite(height) & (np.abs(height) < band)]
    if len(nearby) < min_pixels:
        raise Reject("too little support visible")
    floor = float(np.median(nearby))
    mad = float(np.median(np.abs(nearby - floor)))
    rise = max(float(table.get("rise_threshold_m", 0.00015)), 4 * mad)
    if abs(floor) > rise:
        raise Reject("local floor inconsistent with table")
    relative = height - floor
    valid = mask & np.isfinite(relative)
    if valid.sum() < min_pixels or valid.sum() < 0.7 * mask.sum():
        raise Reject("too few depth samples")
    median = float(np.median(relative[valid]))
    if not rise < median <= band:
        raise Reject("no distinct thin elevation")
    # Keep a single substantial positive component, rejecting off-mask support
    # and stray high samples from adjacent items.
    raised = valid & (relative > rise) & (relative <= 2 * median)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raised.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        raise Reject("missing raised pixels")
    sel = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if sel.sum() < min_pixels or sel.sum() < 0.7 * mask.sum():
        raise Reject("disconnected or low coverage")
    contour = cv2.convexHull(cv2.findNonZero(sel.astype(np.uint8)))
    filled = cv2.fillConvexPoly(np.zeros_like(labels), contour, 1)
    occupancy = float(sel.sum() / filled.sum())
    if occupancy < 0.75:
        raise Reject("poorly supported footprint")
    # Reject visible through-holes. A convex prism must not cover a clear void.
    holes, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if (
        len(holes) > 1
        and sum(sorted((cv2.contourArea(h) for h in holes), reverse=True)[1:])
        > 0.05 * sel.sum()
    ):
        raise Reject("hollow footprint")
    lift = float(np.median(relative[sel]))
    if not rise < lift <= band:
        raise Reject("thin height outside support band")
    axis = np.cross([0.0, 1.0, 0.0], normal)
    if np.linalg.norm(axis) < 1e-6:
        axis = np.cross([1.0, 0.0, 0.0], normal)
    axis /= np.linalg.norm(axis)
    basis = np.column_stack((axis, np.cross(normal, axis)))
    xy = np.ascontiguousarray(world[sel] @ basis, dtype=np.float32)
    hull = cv2.convexHull(xy)
    area = cv2.contourArea(hull)
    center, (w, h), angle = cv2.minAreaRect(hull)
    pitch = np.sqrt(area / len(xy))
    if min(w, h) <= 0 or area <= 0 or min(w, h) < 3 * pitch:
        raise Reject("underresolved footprint")
    clipped = bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())
    rectangularity = area / (w * h)
    if not clipped and rectangularity >= 0.98:
        polygon = cv2.boxPoints((center, (w, h), angle))
    else:
        polygon = cv2.approxPolyDP(hull, 0.25 * pitch, True)
    polygon = cv2.convexHull(polygon, clockwise=False).reshape(-1, 2)
    if len(polygon) < 3:
        raise Reject("degenerate footprint")
    # Use the same world normal and offset as the existing metric pipeline.
    # A local floor estimate is used only for thickness and confidence.
    theta = np.deg2rad(angle)
    axes = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    tr = np.eye(4)
    tr[:3, :2] = basis @ axes
    tr[:3, 2] = normal
    tr[:3, 3] = basis @ center + normal * (lift / 2 - offset)
    mesh = _prism((polygon - center) @ axes, lift)
    residual = np.abs(relative[sel] - lift)
    evidence = {
        "method": "visible thin footprint",
        "thickness_m": lift,
        "mask_pixels": int(mask.sum()),
        "depth_samples": int(sel.sum()),
        "footprint_occupancy": occupancy,
        "visible_rectangularity": float(rectangularity),
        "clipped": clipped,
        "top_residual_median_mm": float(1000 * np.median(residual)),
        "top_residual_p90_mm": float(1000 * np.quantile(residual, 0.9)),
        "pixel_pitch_mm": float(1000 * pitch),
        "support_points": len(nearby),
        "support_mad_mm": mad * 1000,
        "polygon_vertices": len(polygon),
    }
    return ThinSolid(mesh, tr, evidence)
