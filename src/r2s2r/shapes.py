"""Shared vocabulary for the VLM, prepared jobs and geometry selection."""

import re

FAMILY_KIND = {
    "cube": "regular_solid",
    "box": "regular_solid",
    "cylinder": "regular_solid",
    **{f"regular-polygon-prism-{n}": "regular_solid" for n in (3, *range(5, 13))},
    "round-hollow": "regular_container",
    "rectangular-hollow": "regular_container",
    "thin": "thin",
    "irregular": "irregular",
}


def validate_family(kind, shape_family):
    """Legacy coarse inventories and unlabelled depth proposals have no family."""
    if shape_family is None:
        return
    if not isinstance(shape_family, str) or FAMILY_KIND.get(shape_family) != kind:
        raise ValueError(f"Invalid shape_family {shape_family!r} for {kind!r}")


def is_groupable(family):
    return isinstance(family, str) and FAMILY_KIND.get(family) in (
        "regular_solid",
        "regular_container",
    )


def valid_group_id(value):
    pattern = r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}"
    return isinstance(value, str) and bool(re.fullmatch(pattern, value))


def validate_size_group(item, families):
    """Collect one family per group in a scene. An empty string means independent."""
    group = item.get("size_group", "")
    if group == "":
        return
    family = item.get("shape_family")
    if not valid_group_id(group) or not is_groupable(family):
        raise ValueError(f"Invalid size_group {group!r} for shape_family {family!r}")
    if families.setdefault(group, family) != family:
        raise ValueError(f"Conflicting shape families in size_group {group!r}")
