#!/usr/bin/env python3
"""Prepare the official UAVid test_gt.zip for ReCA-SAM3.

    python tools/datasets_converters/uavid.py data/datasets/UAVid --overwrite

Input: test_gt/seq*/{Images,Labels}/*.png, optionally inside another folder.
Only paired PNGs are read; videos are never extracted. Output:
img_dir/test/*.png, ann_dir/test/*.png, splits/test.txt, processing_metadata.json.

Crop width/height default to 1280/1080, with no overlap and no resizing.
Merge moving/static car into one class: background, building, road, tree,
low vegetation, car, human (0..6); ignore=255. Dependencies: numpy, Pillow.
"""

import argparse
import io
import json
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

UAVID_CLASSES = ('background', 'building', 'road', 'tree', 'low vegetation', 'car', 'human')
UAVID_RAW_TO_INDEX = (0, 1, 2, 3, 4, 5, 5, 6)
UAVID_COLOR_TO_INDEX = {
    (0, 0, 0): 0,
    (128, 0, 0): 1,
    (128, 64, 128): 2,
    (0, 128, 0): 3,
    (128, 128, 0): 4,
    (64, 0, 128): 5,
    (192, 0, 192): 5,
    (64, 64, 0): 6,
}
TEST_SEQUENCES = {f'seq{i}' for i in (*range(21, 31), *range(38, 43))}
LABEL_SPACE = 'uavid-7class-merged-car-v2'
PROTOCOL = 'uavid_7class_merged_car_test_resize1008_v2'
MANAGED_OUTPUTS = ('img_dir/test', 'ann_dir/test', 'splits/test.txt',
                   'processing_metadata.json')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset_path', help='Folder containing test_gt.zip, or the ZIP itself')
    parser.add_argument('-o', '--out_dir', help='Default: input folder or ZIP parent directory')
    parser.add_argument('--patch_width', default=1280, type=int)
    parser.add_argument('--patch_height', default=1080, type=int)
    parser.add_argument('--overlap_area', default=0, type=int)
    parser.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace generated test outputs after conversion succeeds')
    args = parser.parse_args(argv)
    if min(args.patch_width, args.patch_height, args.workers) < 1:
        parser.error('Patch dimensions and --workers must be positive')
    if not 0 <= args.overlap_area < min(args.patch_height, args.patch_width):
        parser.error('--overlap_area must be nonnegative and smaller than both patch dimensions')
    return args


def find_archive(path):
    path = Path(path).expanduser().resolve()
    if path.is_file() and path.suffix.lower() == '.zip':
        return path
    candidates = [p for folder in (path, path / 'raw') if folder.is_dir()
                  for p in folder.iterdir()
                  if p.is_file() and p.name.lower() == 'test_gt.zip']
    if len(candidates) != 1:
        raise FileNotFoundError(f'Expected one test_gt.zip in {path} or its raw/ folder; '
                                'pass the ZIP path explicitly.')
    return candidates[0]


def collect_samples(source):
    """Match images and masks by sequence/frame, independent of ZIP ordering."""
    images, masks = {}, {}
    for info in source.infolist():
        path = PurePosixPath(info.filename)
        if info.is_dir() or path.suffix.lower() != '.png':
            continue
        if path.is_absolute() or '..' in path.parts or '\\' in info.filename:
            raise ValueError(f'Unsafe archive member: {info.filename}')
        if len(path.parts) < 3 or path.parent.name not in ('Images', 'Labels'):
            continue
        sequence = path.parts[-3]
        if sequence not in TEST_SEQUENCES:
            raise ValueError(f'Not an official UAVid test sequence: {info.filename}')
        key = (sequence, path.stem)
        files = images if path.parent.name == 'Images' else masks
        if key in files:
            raise ValueError(f'Duplicate sample: {info.filename}')
        files[key] = info
    if not images or images.keys() != masks.keys():
        raise ValueError('Expected paired test Images/Labels PNGs; '
                         f'missing labels={sorted(images.keys() - masks.keys())[:5]}, '
                         f'missing images={sorted(masks.keys() - images.keys())[:5]}.')
    return [(seq, stem, images[seq, stem], masks[seq, stem])
            for seq, stem in sorted(images)]


def color_label_to_index(label):
    if label.ndim == 2:
        out = np.full(label.shape, 255, dtype=np.uint8)
        for raw_id, class_id in enumerate(UAVID_RAW_TO_INDEX):
            out[label == raw_id] = class_id
        return out
    if label.ndim != 3 or label.shape[2] not in (3, 4):
        raise ValueError('Expected an original UAVid index mask or RGB/RGBA mask')
    rgb = label[..., :3].astype(np.uint32)
    packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    out = np.full(label.shape[:2], 255, dtype=np.uint8)
    for (r, g, b), index in UAVID_COLOR_TO_INDEX.items():
        out[packed == ((r << 16) | (g << 8) | b)] = index
    if label.shape[2] == 4:
        out[label[..., 3] == 0] = 255
    return out


def pad_if_needed(arr, target_h, target_w, pad_val):
    h, w = arr.shape[:2]
    if h >= target_h and w >= target_w:
        return arr
    shape = (max(h, target_h), max(w, target_w), *arr.shape[2:])
    out = np.full(shape, pad_val, dtype=arr.dtype)
    out[:h, :w] = arr
    return out


def iter_crop_boxes(img_h, img_w, patch_h, patch_w, overlap):
    # Match the existing SegEarth-style grid: shift edge crops back inside the frame.
    for x in range(0, img_w, patch_w - overlap):
        for y in range(0, img_h, patch_h - overlap):
            x1 = min(x, img_w - patch_w)
            y1 = min(y, img_h - patch_h)
            yield y1, y1 + patch_h, x1, x1 + patch_w


def convert_one(row, source, stage, patch_h, patch_w, overlap):
    sequence, stem, image_info, mask_info = row
    with Image.open(io.BytesIO(source.read(image_info))) as image:
        rgb = np.asarray(image.convert('RGB'))
    with Image.open(io.BytesIO(source.read(mask_info))) as mask:
        if mask.mode == 'P':
            mask = mask.convert('RGBA' if 'transparency' in mask.info else 'RGB')
        label = color_label_to_index(np.asarray(mask))
    if rgb.shape[:2] != label.shape:
        raise ValueError(f'Image/label size mismatch: {sequence}/{stem}')
    rgb = pad_if_needed(rgb, patch_h, patch_w, 0)
    label = pad_if_needed(label, patch_h, patch_w, 255)
    names = []
    for y1, y2, x1, x2 in iter_crop_boxes(*label.shape, patch_h, patch_w, overlap):
        name = f'{sequence}_{stem}_{y1}_{y2}_{x1}_{x2}.png'
        Image.fromarray(rgb[y1:y2, x1:x2]).save(
            stage / 'img_dir/test' / name, compress_level=1)
        Image.fromarray(label[y1:y2, x1:x2]).save(
            stage / 'ann_dir/test' / name, compress_level=1)
        names.append(name)
    return names


def publish_outputs(stage, output, backup):
    """Replace generated test entries, restoring them if installation fails."""
    installed, moved = [], []
    try:
        for name in MANAGED_OUTPUTS:
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                previous = backup / name
                previous.parent.mkdir(parents=True, exist_ok=True)
                target.rename(previous)
                moved.append(name)
            (stage / name).rename(target)
            installed.append(name)
    except BaseException:
        for name in reversed(installed):
            (output / name).rename(stage / name)
        for name in reversed(moved):
            (backup / name).rename(output / name)
        raise


def main(argv=None):
    args = parse_args(argv)
    archive = find_archive(args.dataset_path)
    input_path = Path(args.dataset_path).expanduser().resolve()
    output = Path(args.out_dir).expanduser().resolve() if args.out_dir else (
        input_path if input_path.is_dir() else archive.parent)
    for name in MANAGED_OUTPUTS:
        target = output / name
        ancestors = (target, *target.parents)
        if any(p.is_symlink() for p in ancestors if p.is_relative_to(output)):
            raise ValueError(f'Generated outputs must not use symlinks: {target}')
        if archive.is_relative_to(target):
            raise ValueError(f'Generated outputs must not contain the source ZIP: {target}')
        if target.exists() and not args.overwrite:
            raise FileExistsError(f'{target} exists; use --overwrite to rebuild test outputs.')

    print(f'[Input] {archive}\n[Output] {output}', flush=True)
    with zipfile.ZipFile(archive) as source:
        records = collect_samples(source)
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.uavid-build-', dir=output) as tmp:
            stage = Path(tmp) / 'prepared'
            for name in ('img_dir/test', 'ann_dir/test', 'splits'):
                (stage / name).mkdir(parents=True)
            convert = partial(convert_one, source=source, stage=stage,
                              patch_h=args.patch_height, patch_w=args.patch_width,
                              overlap=args.overlap_area)
            names = []
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for i, patches in enumerate(pool.map(convert, records), 1):
                    names.extend(patches)
                    if i % 10 == 0 or i == len(records):
                        print(f'[Convert] {i}/{len(records)} frames; {len(names)} patches',
                              flush=True)
            expected = set(names)
            if len(expected) != len(names):
                raise ValueError('Duplicate output crop names')
            for kind in ('img_dir', 'ann_dir'):
                actual = {p.name for p in (stage / kind / 'test').iterdir()}
                if actual != expected:
                    raise ValueError(f'Incomplete generated {kind}/test')
            (stage / 'splits/test.txt').write_text(
                ''.join(Path(name).stem + '\n' for name in sorted(names)), encoding='utf-8')
            metadata = dict(
                label_space=LABEL_SPACE, protocol_id=PROTOCOL, split='test',
                source_archive=str(archive), source_layout='test_gt/seq*/{Images,Labels}/*.png',
                source_frames=len(records), source_sequences=sorted({row[0] for row in records}),
                extracted_videos=False, classes=UAVID_CLASSES, num_classes=7, ignore_index=255,
                raw_id_to_class_id=dict(enumerate(UAVID_RAW_TO_INDEX)),
                patch_width=args.patch_width, patch_height=args.patch_height,
                overlap_area=args.overlap_area,
                counts={'test': dict(image_patches=len(names), label_patches=len(names))},
            )
            (stage / 'processing_metadata.json').write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            publish_outputs(stage, output, Path(tmp) / 'previous_outputs')
    print(f'[Done] {len(records)} test frames -> {len(names)} paired patches; '
          'seven classes, videos skipped.', flush=True)


if __name__ == '__main__':
    main()
