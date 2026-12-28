"""One loopback vLLM request and a local SAM2 box segmenter."""

import base64
import json
from http.client import HTTPConnection
from io import BytesIO

from ..shapes import FAMILY_KIND, is_groupable, valid_group_id

QWEN = "Qwen/Qwen4-35B-A3B"
SAM = "facebook/sam2.1-hiera-small"
REV = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
PROMPT = """Locate each movable tabletop item within the requested scope in the full image.
Include thin flat items, partially visible items and each separate instance of repeated objects.
Give one tight bounding box around the whole visible extent of each item. Do not count its parts separately.
Exclude the table, fixed fixtures, robot hardware, shadows, reflections and background.
Return JSON with an objects array. Each item has bbox_2d [xmin,ymin,xmax,ymax] as integers
normalized to 0-1000 relative to full image width and height, a short label, geometry, is_container
and size_group. Do not output metric measurements.
Choose geometry from the object's physical 3D shape. Account for perspective, small rounded edges
and decoration. A projected outline may show more corners than a single end face.
Use cube for a solid cuboid whose three physical edge lengths appear equal. Use box for other
solid cuboids or when equality is uncertain. Use cylinder for a solid circular cylinder and thin
for a flat sheet.
Use regular-polygon-prism-N only for a straight solid prism with a visibly regular N-sided end face.
Replace N with 3 or 5 through 12. Count edges on one end face only.
Use round-hollow or rectangular-hollow for a simple open vessel with that rim and a flat bottom.
Use irregular for complex profiles, handles, perforations, protrusions or uncertain shapes.
Set is_container to true for any open vessel with an interior, even if irregular. Otherwise use false.
Compare all objects before answering. Assign the same short size_group ID (g1, g2, ...) to
repeated instances of the same geometry and physical dimensions, including matching vessels.
Allow differences in color, rotation, perspective and distance. Compare proportions, design
and scale relative to the scene. A common category alone is insufficient. Use a different ID
for each distinct shared size. Set size_group to "" for singletons, uncertain matches, thin
and irregular items. Keep a separate bounding box and label for each instance.
Return {"objects":[]} if no requested items are visible."""
SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "label": {"type": "string"},
                    "is_container": {"type": "boolean"},
                    "geometry": {
                        "type": "string",
                        "enum": list(FAMILY_KIND),
                    },
                    "size_group": {"type": "string"},
                },
                "required": ["bbox_2d", "label", "geometry", "is_container", "size_group"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["objects"],
    "additionalProperties": False,
}


def request_body(image, model=QWEN, *, scope=None):
    png = BytesIO()
    image.save(png, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": PROMPT + "\nRequested scope: " + (scope or "all items")},
    ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 2048,
        "chat_template_kwargs": {"reasoning_effort": "off"},
        "structured_outputs": {"json": SCHEMA},
    }


def ask_once(image, port, model=QWEN, *, scope=None, metadata=None):
    """No redirects, external endpoints, retries or alternative models."""
    server = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        server.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(request_body(image, model, scope=scope)),
            headers={"Content-Type": "application/json"},
        )
        response = server.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local Qwen service returned HTTP {response.status}")
        answer = json.load(response)
    finally:
        server.close()
    if metadata is not None:
        metadata["response_model"] = answer.get("model")
    choice = answer["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Incomplete discovery response at the token limit")
    items = json.loads(choice["message"]["content"])["objects"]
    if not isinstance(items, list):
        raise TypeError("Expected a list of objects from Qwen")
    return items, answer.get("usage")


def _assign_size_groups(items, rows):
    """Only propagate complete, consistent groups. qwen.json retains the raw response."""
    decisions = {row["id"]: row["decision"] for row in rows}
    groups = {}
    for i, item in enumerate(items):
        group = item.get("size_group", "")
        if group == "":
            continue
        decision = decisions.get(f"c{i:04d}")
        if not valid_group_id(group):
            if decision is not None:
                decision["size_group_conflict"] = "invalid group ID"
            continue
        groups.setdefault(group, []).append(decision)

    for group, members in groups.items():
        valid = [d for d in members if d is not None]
        if len(valid) != len(members):
            reason = "invalid bounding box in group"
        elif any("conflict" in d or not is_groupable(d["shape_family"]) for d in valid):
            reason = "conflicting or unsupported geometry in group"
        elif len({d["shape_family"] for d in valid}) != 1:
            reason = "mixed geometry families"
        elif len(valid) < 2:
            reason = "singleton group"
        else:
            for decision in valid:
                decision["size_group"] = group
            continue
        for decision in valid:
            decision["size_group_conflict"] = reason


def parse_boxes(items, size):
    width, height = size
    rows, invalid = [], []
    for i, item in enumerate(items):
        bbox = item["bbox_2d"]
        cid = f"c{i:04d}"
        if (
            len(bbox) != 4
            or any(type(q) is not int for q in bbox)
            or not (0 <= bbox[0] < bbox[2] <= 1000 and 0 <= bbox[1] < bbox[3] <= 1000)
        ):
            invalid.append({"id": cid, "raw": item, "reason": "invalid normalized box"})
            continue
        box = [q * scale / 1000 for q, scale in zip(bbox, [width, height, width, height])]
        family = item["geometry"]
        if not isinstance(family, str) or family not in FAMILY_KIND:
            raise ValueError(f"Unsupported Qwen geometry for {cid}: {family!r}")
        flag = item["is_container"]
        if type(flag) is not bool:
            raise TypeError("is_container must be a JSON boolean")
        kind = FAMILY_KIND[family]
        decision = {
            "shape": item["label"],
            "shape_family": family,
            "category": kind,
            "is_container": flag or kind == "regular_container",
            "role": "proposal",
        }
        # Never fill a reported cavity by committing to a solid or thin template.
        if flag and kind in ("regular_solid", "thin"):
            decision.update(
                shape_family="irregular",
                category="irregular",
                conflict=f"container flagged with geometry {family}",
            )
        elif not flag and kind == "regular_container":
            decision["conflict"] = "hollow geometry implies a container"
        rows.append(
            {
                "id": cid,
                "source": "Qwen + SAM2",
                "bbox_xyxy": box,
                "bbox_2d": bbox,
                "decision": decision,
            }
        )
    _assign_size_groups(items, rows)
    return rows, invalid


def load_segmenter(checkpoint=None):
    """Load only local weights and return a callable for both mask passes."""
    import torch
    from transformers import Sam2Model, Sam2Processor

    weights = checkpoint if checkpoint is not None else SAM
    options = {"local_files_only": True}
    if checkpoint is None:
        options["revision"] = REV
    processor = Sam2Processor.from_pretrained(weights, **options)
    model = Sam2Model.from_pretrained(weights, **options).to("cuda").eval()
    torch.cuda.synchronize()

    @torch.inference_mode()
    def segment(im, rows):
        if not rows:
            return []
        boxes = [row["bbox_xyxy"] for row in rows]
        inputs = processor(images=im, input_boxes=[boxes], return_tensors="pt").to("cuda")
        result = model(**inputs, multimask_output=True)
        masks = (
            processor.post_process_masks(
                result.pred_masks.cpu(), inputs["original_sizes"].cpu()
            )[0].numpy()
            > 0
        )
        quality = result.iou_scores[0].cpu().numpy()
        if masks.shape[:2] != quality.shape or len(quality) != len(rows):
            raise ValueError("SAM2 output size disagrees with input box count")
        best = quality.argmax(1)
        return [(masks[i, k], float(quality[i, k])) for i, k in enumerate(best)]

    return segment
