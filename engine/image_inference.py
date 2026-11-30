"""Image-only inference; no evaluator, fake labels, optimizer, or training."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch

from .config import Config, apply_cfg_options, build_effective_config, finalize_config, to_builtin
from .evaluator import build_eval_semantic_pred, inference_with_tta
from ..data.image_inference import build_image_batch
from ..models.task_modes import OUTPUT_KEYS
from ..utils.overlay import dataset_profile, save_overlay

ROOT = Path(__file__).resolve().parents[1]


def inference_config(checkpoint, dataset, *, config=None, device="cuda", cfg_options=None,
                     isaid_protocol="16_bg"):
    source = Path(config) if config else Path(checkpoint).resolve().parent / "config.json"
    if not source.is_file():
        raise FileNotFoundError("Provide the matching --config or config.json next to the checkpoint")
    if source.suffix == ".json":
        raw = json.loads(source.read_text(encoding="utf-8"))
        raw.pop("meta", None)
    else:
        raw = dict(Config.fromfile(source))
    cfg = finalize_config(raw)
    _, profile = dataset_profile(dataset)
    target = profile["config"]
    if dataset == "isaid":
        target = f"configs/test/isaid_{isaid_protocol}.py"
    test_cfg, _ = build_effective_config(ROOT / target)
    # Restore trained structure; replace only the explicitly requested inference data/protocol.
    cfg = copy.deepcopy(cfg)
    cfg["val_dataloader"] = test_cfg["val_dataloader"]
    cfg["evaluation"] = test_cfg["evaluation"]
    cfg = apply_cfg_options(cfg, cfg_options)
    cfg["runtime"]["device"] = device
    cfg["model"]["eval_mode"] = True
    return finalize_config(cfg), source.resolve()


class ImageOverlayPredictor:
    def __init__(self, checkpoint, dataset, *, config=None, device="cuda", cfg_options=None,
                 isaid_protocol="16_bg"):
        # Import the heavy model factory only for genuine model inference.
        from ..model_builder import ReCASAM3ModelBuilder

        self.cfg, self.config_path = inference_config(
            checkpoint, dataset, config=config, device=device, cfg_options=cfg_options,
            isaid_protocol=isaid_protocol,
        )
        self.dataset = dataset
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no implicit CPU fallback")
        build_cfg = ReCASAM3ModelBuilder.build_config_from_root(self.cfg)
        self.model = ReCASAM3ModelBuilder.build_segmentor(build_cfg)
        self.checkpoint = Path(checkpoint).resolve()
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("model", payload.get("state_dict", payload))
        if not isinstance(state, dict) or not state:
            raise ValueError("Checkpoint contains no model state")
        if all(k.startswith("module.") for k in state):
            state = {k[7:]:v for k,v in state.items()}
        # Old/partial/architecturally incompatible checkpoints must fail here.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        del payload, state

    @torch.inference_mode()
    def predict(self, image, output_dir, *, alpha=None, output_size=None, image_id=0, input_path=None):
        image = image.convert("RGB")
        batch = build_image_batch(image, self.cfg["val_dataloader"]["dataset"], self.device, image_id)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.autocast(device_type=self.device.type,
                            enabled=self.cfg["runtime"]["use_amp"] and self.device.type == "cuda"):
            outputs = inference_with_tta(self.model, batch, self.cfg["evaluation"]["tta"])
        scores = outputs.get(OUTPUT_KEYS.final_score_map)
        if scores is None or not torch.isfinite(scores).all():
            raise ValueError("Model did not produce finite semantic scores")
        if scores.device.type != self.device.type:
            raise RuntimeError("Prediction was not computed on the requested device")
        pred, _, names = build_eval_semantic_pred(
            outputs, batch.find_metadatas[0],
            background_prob_threshold=self.cfg["evaluation"]["background_prob_threshold"],
            ignore_index=self.cfg["evaluation"]["ignore_index"],
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        info = dict(model="ReCA-SAM3", checkpoint=str(self.checkpoint), config=str(self.config_path),
                    input_path=str(input_path) if input_path else None, device=str(self.device),
                    inference_seconds=elapsed, input_hw=list(batch.img_batch.shape[-2:]),
                    protocol_id=self.cfg["evaluation"]["protocol_id"],
                    prediction_prob_threshold=self.cfg["evaluation"]["postprocess"]["prediction_prob_threshold"],
                    background_prob_threshold=self.cfg["evaluation"]["background_prob_threshold"],
                    evaluation_run=False, ground_truth_used=False)
        if self.device.type == "cuda":
            info["peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        # Rendering remaps IDs only after the exact normal model post-processing.
        result = save_overlay(image, pred[0].cpu().numpy(), self.dataset, names, output_dir,
                              alpha=alpha, output_size=output_size, metadata=info)
        (Path(output_dir) / "inference_config.json").write_text(
            json.dumps(to_builtin(self.cfg), ensure_ascii=False, indent=2), encoding="utf-8")
        return result
