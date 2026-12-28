"""Metre/z-up assets. Container collision pieces preserve the cavity."""

import json
from pathlib import Path

import numpy as np
import trimesh

DEFAULT_MATERIAL = {
    "density_kg_m3": 1000.0,
    "static_friction": 0.5,
    "dynamic_friction": 0.5,
    "restitution": 0.0,
    "assumption": "uniform engine engineering defaults, not inferred material identity",
    "sources": [
        "https://nvidia-omniverse.github.io/PhysX/ovphysx/latest/simulation_setup/rigid_bodies.html",
        "https://nvidia-omniverse.github.io/PhysX/ovphysx/latest/building_scenes/colliders_and_materials.html",
    ],
}
SAM_TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def load_sam_mesh(path):
    """Clean seam welds without deleting small but valid triangles."""
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices()
    # Welding may turn [a, b, c] into [a, a, c]. Such faces make an edge
    # appear to have more than two neighbours, which hole filling cannot fix.
    a, b, c = mesh.faces.T
    keep = (a != b) & (b != c) & (c != a)
    if not keep.all():
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(mesh)
    mesh.fix_normals()
    if not mesh.is_watertight:
        counts = np.bincount(mesh.edges_unique_inverse)
        raise ValueError(
            "SAM mesh is not closed after seam merge and small-hole repair; "
            f"boundary_edges={int((counts == 1).sum())}, "
            f"nonmanifold_edges={int((counts > 2).sum())}; volume/mass unavailable"
        )
    if not mesh.is_volume:
        raise ValueError(
            "Closed SAM mesh does not define a valid positive volume; mass unavailable"
        )
    return mesh


def container(r_bottom, r_top, height, wall, base, segments=48):
    if (
        min(r_bottom, r_top, height, wall, base) <= 0
        or wall >= min(r_bottom, r_top)
        or base >= height
    ):
        raise ValueError("invalid hollow geometry")
    # One closed cross section swept around the rim: bottom, outer wall, rim, inner wall.
    rings = [
        (r_bottom, 0),
        (r_top, height),
        (r_top - wall, height),
        (r_bottom - wall, base),
        (0.0, base),
        (0.0, 0),
    ]
    verts = []
    for radius, z in rings:
        theta = np.arange(segments) * 2 * np.pi / segments
        verts.extend(
            np.c_[radius * np.cos(theta), radius * np.sin(theta), np.full(segments, z)]
        )
    faces = []
    for j in range(len(rings)):
        k = (j + 1) % len(rings)
        for i in range(segments):
            n = (i + 1) % segments
            a = j * segments + i
            b = j * segments + n
            c = k * segments + n
            d = k * segments + i
            faces.extend([[a, b, c], [a, c, d]])
    visual = trimesh.creation.revolve(np.array(rings + [rings[0]]), sections=segments)
    visual.fix_normals()
    # Convex angular wedges plus a separate bottom. No overall convex hull.
    pieces = []
    bottom = trimesh.creation.cylinder(radius=r_bottom, height=base, sections=segments)
    bottom.apply_translation([0, 0, base / 2])
    pieces.append(bottom)
    for i in range(segments):
        angles = np.array([i, i + 1]) * 2 * np.pi / segments
        v = []
        for radius, z in [
            (r_bottom - wall, base),
            (r_bottom, base),
            (r_top - wall, height),
            (r_top, height),
        ]:
            v.extend(np.c_[radius * np.cos(angles), radius * np.sin(angles), np.full(2, z)])
        pieces.append(trimesh.Trimesh(vertices=v, faces=[]).convex_hull)
    return visual, pieces


def load_sam(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.vertices = np.asarray(mesh.vertices) @ SAM_TO_ZUP.T
    assert np.linalg.det(SAM_TO_ZUP) > 0
    return mesh


def cavity_mesh(r_bottom, r_top, height, wall, base, segments=48):
    profile = np.array(
        [
            (0.0, base),
            (r_bottom - wall, base),
            (r_top - wall, height),
            (0.0, height),
            (0.0, base),
        ]
    )
    mesh = trimesh.creation.revolve(profile, sections=segments)
    mesh.fix_normals()
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("Invalid containment volume")
    return mesh


def rectangular_container(bottom_xy, top_xy, height, wall, base):
    rb = np.asarray(bottom_xy) / 2
    rt = np.asarray(top_xy) / 2
    if min(*rb, *rt, height, wall, base) <= 0 or wall >= min(*rb, *rt) or base >= height:
        raise ValueError("Invalid rectangular cavity")
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])

    def ring(r, z):
        return np.c_[signs * r, np.full(4, z)]

    rings = [
        ring(rb, 0),
        ring(rt, height),
        ring(rt - wall, height),
        ring(rb - wall, base),
    ]
    vertices = np.vstack([*rings, [0, 0, 0], [0, 0, base]])
    faces = []
    for j in range(3):
        for i in range(4):
            n = (i + 1) % 4
            a = j * 4 + i
            b = j * 4 + n
            c = (j + 1) * 4 + n
            d = (j + 1) * 4 + i
            faces.extend([[a, b, c], [a, c, d]])
    for i in range(4):
        n = (i + 1) % 4
        faces.extend([[12 + i, 12 + n, 17], [n, i, 16]])
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    mesh.fix_normals()
    outer_low = ring(rb + (rt - rb) * base / height, base)
    inner_low = rings[3]
    outer_top = rings[1]
    inner_top = rings[2]
    bottom = trimesh.Trimesh(vertices=np.vstack([rings[0], outer_low]), faces=[]).convex_hull
    parts = [bottom]
    for i in range(4):
        ids = [i, (i + 1) % 4]
        points = np.vstack([r[ids] for r in [outer_low, inner_low, outer_top, inner_top]])
        parts.append(trimesh.Trimesh(vertices=points, faces=[]).convex_hull)
    cavity = trimesh.Trimesh(vertices=np.vstack([inner_low, inner_top]), faces=[]).convex_hull
    return mesh, parts, cavity


def export_asset(mesh, parts, output, transform, category, source_mask):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError(
            "mass requires closed positive-volume visual mesh; do not substitute bbox volume"
        )
    visual = output / "visual.ply"
    mesh.export(visual)
    paths = []
    for i, p in enumerate(parts):
        path = output / f"collision-{i:03d}.ply"
        p.export(path)
        paths.append(str(path))
    result = {
        "id": output.name,
        "category": category,
        "visual_mesh": str(visual),
        "collision_parts": paths,
        "mass_kg": float(mesh.volume * DEFAULT_MATERIAL["density_kg_m3"]),
        "mesh_volume_m3": float(mesh.volume),
        "collision_parts_volume_sum_m3": float(sum(p.volume for p in parts)),
        "T_world_object": np.asarray(transform).tolist(),
        "source_mask": str(source_mask),
        "material": DEFAULT_MATERIAL,
        "coordinates": "metres; local z-up",
    }
    (output / "asset.json").write_text(json.dumps(result, indent=2))
    return result
