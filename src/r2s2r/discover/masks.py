"""Verify SAM2 masks and classify unlabelled depth proposals separately."""

import cv2
import numpy as np

MIN_POINTS = 50
MIN_RISE = 0.00015
TABLE_BAND = 0.008


def iou(a, b):
    return int((a & b).sum()) / max(1, int((a | b).sum()))


def low_surface(mask, height):
    """Measure local relief without assuming a rectangular footprint or material thickness."""
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~mask
    base = height[ring & (np.abs(height) < TABLE_BAND)]
    top = height[mask & np.isfinite(height)]
    if len(base) < MIN_POINTS or len(top) < MIN_POINTS:
        return None
    floor = np.median(base)
    noise = np.median(np.abs(base - floor))
    lift = np.median(top) - floor
    if not max(MIN_RISE, 4 * noise) < lift < TABLE_BAND:
        return None
    if np.mean(np.abs(top - floor - lift) < max(MIN_RISE, 4 * noise, 0.35 * lift)) < 0.75:
        return None
    return {"height_above_support_m": float(lift), "local_mad_m": float(noise)}


def surfaces(mask, depth, jump_m=0.02):
    # Image-adjacent regions at very different depths (e.g. hovering
    # fingers and a bottle cap) must not form a single object.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ids = np.full(mask.shape, -1, dtype=int)
    ids[mask] = np.arange(mask.sum())
    edges = []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        dst = np.roll(ids, (-dy, -dx), axis=(0, 1))
        valid = (
            mask & (dst >= 0) & (abs(depth - np.roll(depth, (-dy, -dx), axis=(0, 1))) < jump_m)
        )
        if dy:
            valid[-1] = False
        if dx:
            valid[:, -1 if dx > 0 else 0] = False
        edges.append(np.array([ids[valid], dst[valid]]))
    a, b = np.hstack(edges)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(mask.sum(), mask.sum()))
    _, labels = connected_components(graph, directed=False)
    for i in np.flatnonzero(np.bincount(labels) >= MIN_POINTS):
        result = np.zeros_like(mask)
        result[mask] = labels == i
        yield result


def components(height, depth, threshold, covered):
    """Group by depth continuity. A region entering from outside is ambiguous."""
    elevated = np.isfinite(height) & (height > threshold)
    table = np.abs(height) <= threshold
    # Check connection to the field-of-view boundary before splitting at depth jumps.
    # This also catches disconnected depth fragments of an arm entering the image.
    _, labels = cv2.connectedComponents(elevated.astype(np.uint8))
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    nearby_table = cv2.dilate(table.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    foot = nearby_table & (height <= threshold + TABLE_BAND)
    for i, mask in enumerate(surfaces(elevated, depth)):
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        covered_fraction = float(covered[mask].mean())
        support_px = int(np.count_nonzero(foot & mask))
        boundary = bool(labels[mask][0] in border)
        if covered_fraction >= 0.5:
            status = "already_covered"
        elif boundary:
            status = "uncertain_boundary"
        elif not support_px:
            status = "uncertain_support"
        else:
            status = "propose"
        yield (
            mask,
            {
                "id": f"d{i:04d}",
                "bbox_xyxy": [x, y, x + w, y + h],
                "component_pixels": int(mask.sum()),
                "covered_fraction": covered_fraction,
                "boundary_connected": boundary,
                "support_pixels": support_px,
                "status": status,
            },
        )


def _kind(mask, height):
    if low_surface(mask, height) is not None:
        return "thin"
    above = (mask & (height >= TABLE_BAND)).sum()
    return "irregular" if above >= max(MIN_POINTS, 0.1 * mask.sum()) else None


def select(image, boxes, predict, depth, height, threshold, *, recover=True):
    """Only the original boxes come from Qwen. Subsequent proposals use depth."""
    valid = np.isfinite(height)
    covered = np.zeros_like(valid)
    accepted = []

    def add(oid, kind, mask, score=None, is_container=False, shape_family=None):
        row = {"id": oid, "kind": kind, "sam_score": score, "is_container": is_container}
        if shape_family is not None:
            row["shape_family"] = shape_family
        accepted.append((row, mask))
        covered[mask] = True

    for row, (mask, score) in zip(boxes, predict(image, boxes), strict=True):
        if (mask & valid).sum() < MIN_POINTS:
            continue
        if (mask & (height > threshold)).sum() < MIN_POINTS and low_surface(
            mask, height
        ) is None:
            continue
        if any(iou(mask, previous) >= 0.8 for _, previous in accepted):
            continue
        decision = row["decision"]
        # Height verifies a measured surface without overriding Qwen's choice.
        add(
            row["id"],
            decision["category"],
            mask,
            score,
            decision["is_container"],
            decision["shape_family"],
        )

    # Duplicate or unsupported masks can leave a lone member of a proposed group.
    retained = {row["id"]: row for row, _ in accepted}
    groups = {}
    for box in boxes:
        group = box["decision"].get("size_group")
        if group:
            groups.setdefault(group, []).append(box)
    for group, members in groups.items():
        rows = [retained[m["id"]] for m in members if m["id"] in retained]
        if len(rows) < 2:
            for member in members:
                decision = member["decision"]
                decision.pop("size_group")
                decision["size_group_conflict"] = "fewer than two accepted masks"
            continue
        for row in rows:
            row["size_group"] = group

    if not recover:
        # Depth alone cannot tell whether an unlabelled component is in scope.
        return accepted

    # Batch the independently supported, uncovered components in a second SAM2 pass.
    regions, boundary = [], []
    for region, row in components(height, depth, threshold, covered):
        if row["status"] == "propose":
            regions.append((region, row))
        elif row["status"] == "uncertain_boundary" and row["support_pixels"]:
            boundary.append((region, row))
    if regions:
        masks = predict(image, [row for _, row in regions])
        for (region, row), (mask, score) in zip(regions, masks, strict=True):
            if (mask & valid).sum() < MIN_POINTS or iou(mask & valid, region) < 0.5:
                continue
            if covered[mask].mean() >= 0.5:
                continue
            kind = _kind(mask, height)
            if kind:
                add(row["id"], kind, mask, score)

    # A clipped component may still have stronger evidence of support than clipping.
    edge = np.zeros_like(valid)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    for mask, row in boundary:
        if row["support_pixels"] <= (mask & edge).sum() or covered[mask].mean() >= 0.1:
            continue
        if (mask & (height >= TABLE_BAND)).sum() >= max(MIN_POINTS, 0.1 * mask.sum()):
            add("u" + row["id"][1:], "irregular", mask)
    return accepted
