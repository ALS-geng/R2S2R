"""The only routing policy. No task IDs, scores, reference geometry or cached decisions."""

from typing import Protocol

from .shapes import validate_family


class Builder(Protocol):
    def thin(self) -> dict: ...
    def primitive(self, previous: dict | None = None) -> dict | None: ...
    def template(self) -> dict: ...
    def early(self) -> dict | None: ...
    def fast(self) -> dict: ...


def reconstruct(
    kind: str, builder: Builder, *, shape_family: str | None = None
) -> tuple[str, dict]:
    """An explicit family takes precedence over every geometry substitution."""
    validate_family(kind, shape_family)
    if kind == "thin":
        return "thin", builder.thin()
    if kind == "regular_container" or (kind == "regular_solid" and shape_family):
        return "template", builder.template()
    if kind == "irregular" and shape_family:
        # No early(), so fast() has no primitive candidate on fit rejection either.
        return "fast", builder.fast()

    # Coarse-only inventories and proposals recovered without a VLM decision.
    if kind == "regular_solid":
        simple = builder.primitive()
        if simple is not None:
            return "regular", simple
        return "template", builder.template()
    if kind != "irregular":
        raise ValueError(f"Unsupported kind {kind!r}")

    early = builder.early()
    if early is not None:
        return "early", early

    asset = builder.fast()
    if asset["geometry_family"] == "sam3d":
        alternative = builder.primitive(previous=asset)
        if alternative is not None:
            return "post-fast", alternative
        return "fast", asset
    return "measured-primitive", asset
