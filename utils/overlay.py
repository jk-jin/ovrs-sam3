"""Shared, model-independent overlay contract (NumPy + Pillow only).

Baseline callers use the same manifest and renderer as ReCA-SAM3. Remapping
applies to exported visualization labels, never to a model's native protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

SPEC_PATH = Path(__file__).resolve().parents[1] / "configs/visualization/datasets.json"


def load_spec(path=SPEC_PATH):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec["schema_version"] != 1:
        raise ValueError("Unsupported overlay specification version")
    return spec


def dataset_profile(dataset, spec=None):
    spec = load_spec() if spec is None else spec
    key = str(dataset).lower()
    if key not in spec["datasets"]:
        raise ValueError(f"Unsupported overlay dataset: {dataset}")
    return spec, spec["datasets"][key]


def _normalize(name):
    return re.sub(r"\s+", " ", str(name).lower().replace("_", " ").replace("-", " ")).strip()


def class_mapping(dataset, source_classes, spec=None):
    """Map declared source IDs by exact names/aliases; never guess by position."""
    _, profile = dataset_profile(dataset, spec)
    lookup = {}
    for target, entry in enumerate(profile["classes"]):
        for alias in [entry["name"], *entry["name"].split(","), *entry["aliases"]]:
            key = _normalize(alias)
            if key in lookup and lookup[key] != target:
                raise ValueError(f"Ambiguous canonical alias: {alias}")
            lookup[key] = target
    mapping = {}
    for position, item in enumerate(source_classes):
        source_id = int(item.get("id", position)) if isinstance(item, dict) else position
        name = item["name"] if isinstance(item, dict) else str(item)
        if source_id < 0 or source_id in mapping:
            raise ValueError(f"Invalid/duplicate source class ID: {source_id}")
        candidates = {lookup[x] for x in [_normalize(name), *map(_normalize, name.split(","))] if x in lookup}
        if len(candidates) != 1:
            raise ValueError(f"Unknown or ambiguous {dataset} class {name!r}; supply an explicit canonical name in source classes")
        mapping[source_id] = candidates.pop()
    if not mapping:
        raise ValueError("Source classes must not be empty")
    return mapping


def matching_profile(names):
    """Recognize the eight datasets in the existing validation visualizer."""
    for dataset in load_spec()["datasets"]:
        try:
            mapping = class_mapping(dataset, names)
        except ValueError:
            continue
        if len(mapping) == len(set(mapping.values())) and len(mapping) == len(dataset_profile(dataset)[1]["classes"]):
            return dataset
        if dataset == "isaid" and len(mapping) == 15 and set(mapping.values()) == set(range(1, 16)):
            return dataset
    return None


def remap_labels(labels, mapping, source_ignore_id=255, ignore_id=255):
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Prediction must be a two-dimensional integer ID image, not RGB")
    result = np.full(labels.shape, ignore_id, dtype=np.uint8)
    allowed = set(mapping)
    if source_ignore_id is not None:
        if source_ignore_id in allowed:
            raise ValueError("Source ignore ID overlaps a declared class")
        allowed.add(source_ignore_id)
    unknown = set(map(int, np.unique(labels))) - allowed
    if unknown:
        raise ValueError(f"Undeclared prediction IDs: {sorted(unknown)}")
    for source, target in mapping.items():
        result[labels == source] = target
    return result


def colorize(labels, profile, ignore_id=255):
    labels = np.asarray(labels)
    valid = labels != ignore_id
    if valid.any() and (labels[valid].min() < 0 or labels[valid].max() >= len(profile["classes"])):
        raise ValueError("Labels outside canonical class range")
    color = np.zeros((*labels.shape, 3), dtype=np.uint8)
    palette = np.asarray([x["color"] for x in profile["classes"]], dtype=np.uint8)
    color[valid] = palette[labels[valid]]
    return color


def blend(image, labels, profile, alpha=0.4, ignore_id=255):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0,1]")
    base = np.asarray(image.convert("RGB"))
    if labels.shape != base.shape[:2]:
        raise ValueError("Overlay image and label dimensions must match")
    mask = colorize(labels, profile, ignore_id)
    result = base.copy()
    valid = labels != ignore_id
    result[valid] = np.rint((1-alpha)*base[valid].astype(np.float32) + alpha*mask[valid]).astype(np.uint8)
    return Image.fromarray(result)


def save_overlay(image, prediction, dataset, source_classes, output_dir, *, alpha=None,
                 output_size=None, source_ignore_id=255, spec_path=SPEC_PATH, metadata=None):
    """Write source/canonical labels and a common RGB overlay. Size is (W,H).

    A None size restores the original image size. Only ID images are resized,
    using nearest-neighbor; no model logits or protocol thresholds are changed.
    """
    spec = load_spec(spec_path)
    spec, profile = dataset_profile(dataset, spec)
    alpha = float(spec["alpha"] if alpha is None else alpha)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0,1]")
    image = image.convert("RGB")
    original_size = image.size
    mapping = class_mapping(dataset, source_classes, spec)
    prediction = np.asarray(prediction)
    labels = remap_labels(prediction, mapping, source_ignore_id, spec["ignore_id"])
    size = original_size if output_size is None else tuple(output_size)
    if len(size) != 2 or any(not isinstance(x, int) or x <= 0 for x in size):
        raise ValueError("output_size must contain positive integer width and height")
    labels = np.asarray(Image.fromarray(labels).resize(size, Image.Resampling.NEAREST))
    shown = image.resize(size, Image.Resampling.BILINEAR) if size != image.size else image
    overlay = blend(shown, labels, profile, alpha, spec["ignore_id"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    image.save(out / "original.png")
    shown.save(out / "input.png")
    # Preserve the native model ID space and size as well as the common display IDs.
    if prediction.min() < 0 or prediction.max() > 65535:
        raise ValueError("Source prediction IDs cannot be stored losslessly as PNG")
    Image.fromarray(prediction.astype(np.uint16 if prediction.max() > 255 else np.uint8)).save(out / "prediction_native.png")
    Image.fromarray(labels).save(out / "prediction.png")
    Image.fromarray(colorize(labels, profile, spec["ignore_id"])).save(out / "color_mask.png")
    overlay.save(out / "overlay.png")
    classes = dict(dataset=dataset, schema_version=spec["schema_version"], ignore_id=spec["ignore_id"],
                   source_ignore_id=source_ignore_id, source_classes=source_classes,
                   source_to_canonical=mapping, classes=[dict(id=i, **x) for i,x in enumerate(profile["classes"])])
    (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    info = dict(metadata or {})
    info.update(dataset=dataset, alpha=alpha, original_size=list(original_size), output_size=list(size),
                native_prediction_size=list(prediction.shape[::-1]), label_resize="nearest", image_resize="bilinear",
                spec_sha256=hashlib.sha256(Path(spec_path).read_bytes()).hexdigest(), source_to_canonical=mapping)
    (out / "visualization.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info
