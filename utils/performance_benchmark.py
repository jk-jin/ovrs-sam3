"""Plan image-only benchmarks without importing torch; run each model in isolation."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..engine.config import Config, apply_cfg_options, build_effective_config, finalize_config
from ..data.class_prompts import expand_class_prompts

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("semantic_only", "semantic_instance", "no_intra", "no_inter", "full")


def resolve(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def variant_config(args, variant):
    """Restore Full's saved structure before changing exactly one attention factor."""
    source = resolve(args.config) if args.config else resolve(args.checkpoint).parent / "config.json"
    if variant.startswith("semantic_"):
        raw = dict(Config.fromfile(ROOT / f"configs/baselines/{variant}.py"))
    elif source.is_file():
        raw = (json.loads(source.read_text(encoding="utf-8")) if source.suffix == ".json"
               else dict(Config.fromfile(source)))
        raw.pop("meta", None)
    elif args.dry_run and not args.config:
        raw = dict(Config.fromfile(ROOT / "configs/experiments/main/dlrsd_loveda_full.py"))
    else:
        raise FileNotFoundError(f"Matching Full config required: {source}; use --config if needed")
    cfg = finalize_config(raw)
    target, _ = build_effective_config(ROOT / f"configs/test/{args.dataset}.py")
    cfg["val_dataloader"] = target["val_dataloader"]
    cfg["evaluation"] = target["evaluation"]
    cfg = apply_cfg_options(cfg, args.cfg_options)
    if not variant.startswith("semantic_"):
        model = cfg["model"]
        aggregation = model["aggregation"]
        if (model["pipeline"] != "reca" or not model["remoteclip"]["enabled"]
                or not aggregation["use_remoteclip_guidance"]
                or not aggregation["intra_class_enabled"] or not aggregation["inter_class_enabled"]):
            raise ValueError("--checkpoint/--config must describe Full with RemoteCLIP and both attention types")
        aggregation["intra_class_enabled"] = variant != "no_intra"
        aggregation["inter_class_enabled"] = variant != "no_inter"
    cfg["model"].update(eval_mode=True, compile=False, prompt_chunk_size=args.prompt_chunk_size,
                         checkpoint_path=str(resolve(args.sam3_checkpoint)), load_from_hf=False)
    cfg["evaluation"]["tta"]["enabled"] = False
    cfg["runtime"].update(device=args.device, seed=args.seed, use_amp=args.precision != "fp32")
    cfg["visualization"]["enabled"] = False
    cfg["logging"]["wandb"]["enabled"] = False
    cfg["val_dataloader"]["batch_size"] = 1
    return finalize_config(cfg)


def select_images(dataset_cfg, count, seed):
    directory = resolve(dataset_cfg["img_dir"])
    images = sorted(p for p in directory.glob(f"*{dataset_cfg['img_suffix']}") if p.is_file())
    if not images:
        raise FileNotFoundError(f"No benchmark images in {directory}")
    if count > len(images):
        raise ValueError(f"Requested {count} images, but only {len(images)} exist in {directory}")
    return random.Random(seed).sample(images, count)


def removed_attention_key(key, variant):
    """Only Full -> no_intra/no_inter removals are allowed; all retained weights must match."""
    if not key.startswith("core.feature_aggregation.blocks."):
        return False
    parts = key.split(".")
    modules = {"no_intra": {"window_update"},
               "no_inter": {"cross_attention", "cross_norm_feature", "cross_norm_semantic"}}
    return len(parts) > 4 and parts[4] in modules.get(variant, set())


def load_variant_weights(model, path, variant, from_full):
    from ..engine.checkpoint import load_checkpoint_file

    payload = load_checkpoint_file(path)
    state = payload.get("model", payload.get("state_dict", payload))
    if not isinstance(state, dict) or not state:
        raise ValueError(f"No state dict in {path}")
    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    removed = []
    if from_full:
        removed = [k for k in state if removed_attention_key(k, variant)]
        state = {k: v for k, v in state.items() if k not in removed}
    model.load_state_dict(state, strict=True)
    del payload, state
    return removed


def run_worker(job, args):
    import torch
    import numpy as np
    from PIL import Image
    from ..data.image_inference import build_image_batch
    from ..engine.evaluator import build_eval_semantic_pred
    from ..model_builder import ReCASAM3ModelBuilder

    cfg, variant = job["config"], job["variant"]
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Performance measurement requires CUDA; --dry-run works without a GPU")
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16; explicitly select --precision fp16 or fp32")
    model = ReCASAM3ModelBuilder.build_segmentor(ReCASAM3ModelBuilder.build_config_from_root(cfg))
    removed = []
    if job["checkpoint"]:
        removed = load_variant_weights(model, job["checkpoint"], variant, job["weights_source"] == "full_ablation")
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # CPU checkpoint tensors and construction temporaries must not inflate inference peaks.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    images = job["images"]

    @torch.inference_mode()
    def predict(image):
        batch = build_image_batch(image, cfg["val_dataloader"]["dataset"], device)
        with torch.autocast("cuda", dtype=dtype, enabled=args.precision != "fp32"):
            outputs = model(batch)
        pred, _, _ = build_eval_semantic_pred(
            outputs, batch.find_metadatas[0], cfg["evaluation"]["background_prob_threshold"],
            cfg["evaluation"]["ignore_index"],
        )
        # Normal model outputs are on the 288 decoder grid. Deliver a common
        # 1008-square label map; original file size never changes the output cost.
        pred = torch.nn.functional.interpolate(pred[:, None].float(), (1008, 1008), mode="nearest")[:, 0].long()
        return pred, outputs["final_score_map"]

    def read_image(path):
        with Image.open(path) as opened:
            return opened.convert("RGB")

    def timed(image):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        prediction, scores = predict(image)
        torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000
        # Validate outside the timed interval; release before the next image.
        if prediction.shape != (1, 1008, 1008):
            raise RuntimeError(f"Unexpected prediction shape: {prediction.shape}")
        if not torch.isfinite(scores).all():
            raise RuntimeError(f"Nonfinite {variant} scores under {args.precision}; check weights/precision")
        del prediction, scores
        return elapsed

    cold_ms = timed(read_image(images[0]))
    for index in range(args.warmup):
        timed(read_image(images[index % len(images)]))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    rows = []
    for repeat in range(args.repeats):
        for index, path in enumerate(images):
            elapsed = timed(read_image(path))
            rows.append(dict(repeat=repeat + 1, image=path, time_ms=elapsed))
            if (index + 1) % 20 == 0:
                print(f"{variant}: repeat {repeat + 1}, {index + 1}/{len(images)} images", flush=True)
    times = [row["time_ms"] for row in rows]
    prompts, mapping = expand_class_prompts(cfg["val_dataloader"]["dataset"]["classes"])
    result = dict(
        schema_version=1, benchmark="reca_sam3_performance", variant=variant,
        dataset=args.dataset, config=cfg, checkpoint=job["checkpoint"],
        checkpoint_sha256=job["checkpoint_sha256"], sam3_checkpoint_sha256=job["sam3_checkpoint_sha256"],
        weights_source=job["weights_source"], removed_checkpoint_keys=removed,
        accuracy_evaluated=False, ground_truth_used=False,
        image_list_sha256=job["image_list_sha256"], images=images,
        num_classes=len(cfg["val_dataloader"]["dataset"]["classes"]), num_prompts=len(prompts),
        prompt_names=prompts, prompt_to_class_id=mapping,
        protocol=dict(image_batch_size=1, prompt_chunk_size=args.prompt_chunk_size,
                      precision=args.precision, input_hw=[1008, 1008], output_hw=[1008, 1008],
                      remoteclip_input_hw=[504, 504] if cfg["model"]["remoteclip"]["enabled"] else None,
                      warmup=args.warmup, repeats=args.repeats, seed=args.seed, text_cache="warm",
                      timing="CPU RGB image through preprocessing, H2D, model and final CUDA label map; excludes file I/O",
                      instance_fusion="semantic MAX confidence-weighted instances; semantic not presence-gated; decoder-grid fusion"),
        environment=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(device), device=str(device),
                         cudnn_benchmark=False, git_commit=subprocess.check_output(
                             ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()),
        efficiency=dict(total_parameters_m=total / 1e6, trainable_parameters_m=trainable / 1e6,
                        time_ms=statistics.mean(times), median_ms=statistics.median(times),
                        p95_ms=float(np.percentile(times, 95)), fps=1000 / statistics.mean(times),
                        peak_memory_gb=torch.cuda.max_memory_allocated(device) / 1e9,
                        peak_reserved_gb=torch.cuda.max_memory_reserved(device) / 1e9,
                        cold_start_ms=cold_ms, num_measurements=len(rows)),
        measurements=rows,
    )
    write_json(job["result"], result)
    print(json.dumps(dict(variant=variant, **result["efficiency"])), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Full checkpoint; reused for timing-only attention ablations")
    parser.add_argument("--config", help="Matching Full config; defaults to config.json next to --checkpoint")
    parser.add_argument("--sam3-checkpoint", default="weights/sam3.pt")
    parser.add_argument("--no-intra-checkpoint", help="Optional independently trained no_intra checkpoint")
    parser.add_argument("--no-inter-checkpoint", help="Optional independently trained no_inter checkpoint")
    parser.add_argument("--dataset", default="loveda", choices=sorted(p.stem for p in (ROOT / "configs/test").glob("*.py")))
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--prompt-chunk-size", type=int, default=4)
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="work_dirs/performance/loveda")
    parser.add_argument("--cfg-options", nargs="+")
    parser.add_argument("--dry-run", action="store_true", help="Print configs without torch, data, weights or GPU")
    parser.add_argument("--worker-job", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if min(args.prompt_chunk_size, args.num_images, args.repeats) <= 0 or args.warmup < 0:
        parser.error("Chunk size, image count and repeats must be positive; warmup cannot be negative")
    if len(set(args.only)) != len(args.only):
        parser.error("Duplicate variants in --only")
    if args.worker_job:
        run_worker(json.loads(Path(args.worker_job).read_text(encoding="utf-8")), args)
        return 0
    jobs = []
    for variant in args.only:
        explicit = {"no_intra": args.no_intra_checkpoint, "no_inter": args.no_inter_checkpoint}.get(variant)
        checkpoint = None if variant.startswith("semantic_") else str(resolve(explicit or args.checkpoint))
        jobs.append(dict(variant=variant, config=variant_config(args, variant), checkpoint=checkpoint,
                         weights_source="sam3_pretrained" if checkpoint is None else
                         "explicit_variant" if explicit else "full" if variant == "full" else "full_ablation"))
    if args.dry_run:
        print(json.dumps(dict(jobs=jobs, num_images=args.num_images, repeats=args.repeats,
                              warmup=args.warmup, precision=args.precision), indent=2, ensure_ascii=False))
        return 0
    output = resolve(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new, empty output directory: {output}")
    images = [str(p) for p in select_images(jobs[0]["config"]["val_dataloader"]["dataset"], args.num_images, args.seed)]
    image_digest = hashlib.sha256("\n".join(images).encode()).hexdigest()
    hashes = {}
    for path in {resolve(args.sam3_checkpoint), *(resolve(j["checkpoint"]) for j in jobs if j["checkpoint"])}:
        with path.open("rb") as stream:
            hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    for job in jobs:
        if job["config"]["val_dataloader"]["dataset"] != jobs[0]["config"]["val_dataloader"]["dataset"]:
            raise ValueError("Benchmark variants must use the same dataset and preprocessing")
        job.update(images=images, image_list_sha256=image_digest,
                   checkpoint_sha256=hashes.get(job["checkpoint"]),
                   sam3_checkpoint_sha256=hashes[str(resolve(args.sam3_checkpoint))],
                   result=str(output / f"{job['variant']}.json"))
    write_json(output / "plan.json", dict(jobs=jobs, arguments=vars(args)))
    original_args = list(sys.argv[1:] if argv is None else argv)
    for job in jobs:
        job_path = output / f"{job['variant']}.job.json"
        write_json(job_path, job)
        print(f"Benchmarking {job['variant']} on {args.device}", flush=True)
        with (output / f"{job['variant']}.log").open("w") as log:
            process = subprocess.run([sys.executable, str(ROOT / "tools/benchmark_performance.py"),
                                      *original_args, "--worker-job", str(job_path)], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            print("\n".join((output / f"{job['variant']}.log").read_text().splitlines()[-30:]), file=sys.stderr)
            raise RuntimeError(f"{job['variant']} failed; see {output / (job['variant'] + '.log')}")
    rows = []
    for job in jobs:
        result = json.loads(Path(job["result"]).read_text(encoding="utf-8"))
        rows.append(dict(variant=job["variant"], num_prompts=result["num_prompts"],
                         weights_source=result["weights_source"], **result["efficiency"]))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "summary.json", rows)
    print(f"Results: {output / 'summary.csv'}")
    return 0
