"""Generate common overlays from image-only model inference or baseline ID masks."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import shutil
import sys
import types
from pathlib import Path

if __package__ in (None, ""):
    _package = "_reca_overlay_cli"
    _module = types.ModuleType(_package)
    _module.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[_package] = _module
else:
    _package = __package__.rsplit(".", 1)[0]

overlay = importlib.import_module(f"{_package}.utils.overlay")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str.lower, choices=list(overlay.load_spec()["datasets"]))
    parser.add_argument("--input", nargs="+", help="RGB source image(s), or image directories")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint", help="Trained ReCA-SAM3 checkpoint (strictly loaded)")
    parser.add_argument("--config", help="Matching model Python config or saved config.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cfg-options", nargs="+", help="Explicit config overrides, e.g. model.checkpoint_path=...")
    parser.add_argument("--isaid-protocol", choices=["15_ignbg", "16_bg"], default="16_bg")
    parser.add_argument("--prediction", help="Baseline two-dimensional lossless class-ID image; skips model inference")
    parser.add_argument("--classes-json", help="Source ID/name declarations for --prediction")
    parser.add_argument("--alpha", type=float, default=None, help="Mask opacity (default manifest 0.4)")
    parser.add_argument("--output-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), help="Default: source image size")
    parser.add_argument("--export-spec", help="Export the shared JSON contract for baseline scripts")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files")
    args = parser.parse_args(argv)
    if args.export_spec:
        target = Path(args.export_spec)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != overlay.SPEC_PATH.resolve():
            shutil.copyfile(overlay.SPEC_PATH, target)
        if not args.input:
            return
    if not args.dataset or not args.input or not args.output_dir:
        parser.error("--dataset, --input and --output-dir are required for rendering")
    if args.prediction:
        if not args.classes_json or args.checkpoint or args.config or args.cfg_options:
            parser.error("Baseline rendering requires --classes-json and no model config/checkpoint")
    elif not args.checkpoint:
        parser.error("Image inference requires --checkpoint")
    elif args.classes_json:
        parser.error("--classes-json is only used with --prediction")
    if args.alpha is not None and (not math.isfinite(args.alpha) or not 0 <= args.alpha <= 1):
        parser.error("--alpha must be finite and in [0,1]")
    if args.output_size and min(args.output_size) <= 0:
        parser.error("Output width/height must be positive")
    # Expand inputs before creating any output directories.
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    images = []
    for value in args.input:
        path = Path(value).resolve()
        if path.is_dir():
            images.extend(sorted(p.resolve() for p in path.rglob("*") if p.suffix.lower() in extensions and p.is_file()))
        elif path.is_file():
            images.append(path)
        else:
            parser.error(f"Input does not exist: {path}")
    images = list(dict.fromkeys(images))
    if not images or (args.prediction and len(images) != 1):
        parser.error("No input images, or more than one source image supplied with --prediction")
    root = Path(args.output_dir).resolve()
    if any(root == x.parent or root in x.parents for x in images):
        parser.error("Output directory must not contain input source images")
    if args.prediction and any(root in Path(p).resolve().parents for p in [args.prediction, args.classes_json]):
        parser.error("Output directory must not contain baseline source prediction/classes files")
    destinations = [root if len(images) == 1 else root / f"{p.stem}_{hashlib.sha256(str(p).encode()).hexdigest()[:8]}" for p in images]
    for dest in destinations:
        if dest.exists() and any(dest.iterdir()) and not args.overwrite:
            parser.error(f"Output is nonempty: {dest}; choose another path or --overwrite")
    from PIL import Image
    import numpy as np
    predictor = None
    if not args.prediction:
        engine = importlib.import_module(f"{_package}.engine.image_inference")
        predictor = engine.ImageOverlayPredictor(args.checkpoint, args.dataset, config=args.config,
                    device=args.device, cfg_options=args.cfg_options, isaid_protocol=args.isaid_protocol)
    records = []
    for index, (image_path, dest) in enumerate(zip(images, destinations)):
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        if args.prediction:
            source = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))
            with Image.open(args.prediction) as label_image:
                labels = np.array(label_image)
            info = overlay.save_overlay(image, labels, args.dataset, source["classes"], dest,
                source_ignore_id=source.get("ignore_id", 255), alpha=args.alpha, output_size=args.output_size,
                metadata=dict(input_path=str(image_path), native_prediction=str(Path(args.prediction).resolve()),
                              source_classes_json=str(Path(args.classes_json).resolve()), inference_run=False))
        else:
            info = predictor.predict(image, dest, alpha=args.alpha, output_size=args.output_size,
                                     image_id=index, input_path=image_path)
        records.append(dict(input=str(image_path), overlay=str(dest / "overlay.png"), **info))
        print(dest / "overlay.png", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "inputs.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
