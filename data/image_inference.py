"""Build the normal semantic model input from an image, without annotations."""
from __future__ import annotations

import torch

from .class_prompts import expand_class_prompts
from .dataset import _build_transform_from_cfg
from ..models.data_misc import BatchedDatapoint, BatchedInferenceMetadata, FindStage


def build_image_batch(image, dataset_cfg, device, image_id=0):
    device = torch.device(device)
    transform = _build_transform_from_cfg(dataset_cfg["transforms"])
    sample = transform({"image": image.copy(), "raw_image": image.copy()})
    tensor = sample["image"]
    if tuple(tensor.shape) != (3, 1008, 1008):
        raise ValueError("ReCA-SAM3 inference requires the normal 3x1008x1008 preprocessed input")
    names = list(dataset_cfg["classes"])
    prompts, indices = expand_class_prompts(names)
    bg = dataset_cfg.get("background_cfg", {})
    metadata = BatchedInferenceMetadata(
        original_image_id=torch.tensor([image_id], device=device),
        original_size=torch.tensor([[image.height, image.width]], device=device),
        num_classes=len(names), class_names=names, num_prompts=len(prompts), prompt_names=prompts,
        prompt_to_class_id=torch.tensor(indices, dtype=torch.long, device=device),
        eval_num_classes=len(names), eval_class_names=names,
        background_enabled=bg.get("enabled", False), background_class_id=bg.get("class_id", 0),
        background_class_name=bg.get("class_name"),
    )
    geometry = FindStage(
        input_boxes=torch.zeros((0, 0, 4), device=device),
        input_boxes_mask=torch.zeros((0, 0), dtype=torch.bool, device=device),
        input_boxes_label=torch.zeros((0, 0), dtype=torch.long, device=device),
        input_points=torch.zeros((0, 0, 2), device=device),
        input_points_mask=torch.zeros((0, 0), dtype=torch.bool, device=device),
    )
    return BatchedDatapoint(
        img_batch=tensor.unsqueeze(0).to(device), find_text_batch=prompts,
        find_inputs=[geometry], find_targets=[], find_metadatas=[metadata],
        raw_images=[sample["raw_image"]], raw_images_original=[image.copy()],
    )
