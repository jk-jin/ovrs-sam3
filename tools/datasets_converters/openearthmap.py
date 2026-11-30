"""Prepare only the official OpenEarthMap validation imagery available without xBD.

Follows https://github.com/likyoo/SegEarth-OV/blob/main/tools/dataset_converters/openearthmap.py
Preserves native TIFF bytes, dimensions and label IDs (0..8); no training split.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

CLASSES = ['background', 'bareland', 'grass', 'pavement', 'road', 'tree',
           'water', 'cropland', 'building']
PALETTE = [[0, 0, 0], [128, 0, 0], [0, 255, 36], [148, 148, 148],
           [255, 255, 255], [34, 97, 38], [0, 69, 255], [75, 181, 73], [222, 31, 7]]
SOURCE = 'https://zenodo.org/records/7223446'


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_path', type=Path, help='Raw directory or official OpenEarthMap.zip')
    parser.add_argument('-o', '--out_dir', type=Path, default=Path('data/datasets/OpenEarthMap'))
    parser.add_argument('--expected-count', type=int, default=384,
                        help='Expected available validation pairs (official release: 384)')
    args = parser.parse_args(argv)
    if args.expected_count < 1:
        parser.error('--expected-count must be positive')
    root, out = args.dataset_path.resolve(), args.out_dir.resolve()
    archive = zipfile.ZipFile(root) if root.is_file() else None
    try:
        if archive:
            files = [i.filename for i in archive.infolist() if not i.is_dir()]
            if len(set(files)) != len(files):
                raise ValueError('Duplicate ZIP members')
            def read(name):
                return archive.read(name)  # also validates member CRC
        else:
            if not root.is_dir():
                raise FileNotFoundError(root)
            # Do not ingest previously prepared outputs when raw data is nested.
            files = [p.relative_to(root).as_posix() for p in root.rglob('*')
                     if p.is_file() and (p.name == 'val.txt' or p.suffix == '.tif')
                     and 'img_dir' not in p.relative_to(root).parts
                     and 'ann_dir' not in p.relative_to(root).parts
                     and 'splits' not in p.relative_to(root).parts]
            def read(name):
                p = (root / name).resolve()
                if not p.is_relative_to(root):
                    raise ValueError(f'Source link escapes input root: {name}')
                return p.read_bytes()
        split_files = [n for n in files if PurePosixPath(n).name == 'val.txt']
        if len(split_files) != 1:
            raise ValueError(f'Expected one raw val.txt, found {len(split_files)}; pass the raw root')
        val_content = read(split_files[0])
        val = val_content.decode('utf-8-sig').split()
        if len(set(val)) != len(val) or any(PurePosixPath(n).name != n for n in val):
            raise ValueError('Invalid or duplicate validation basenames')
        val_names = set(val)
        images = sorted(n for n in files if '/images/' in '/' + n
                        and n.endswith('.tif') and PurePosixPath(n).name in val_names)
        names = [PurePosixPath(n).name for n in images]
        if len(set(names)) != len(names):
            raise ValueError('Ambiguous duplicate validation image basenames')
        if len(images) != args.expected_count:
            raise ValueError(f'Expected {args.expected_count} validation pairs, found {len(images)}')
        file_set = set(files)
        pairs = []
        for image in images:
            parts = list(PurePosixPath(image).parts)
            parts[parts.index('images')] = 'labels'
            label = PurePosixPath(*parts).as_posix()
            if label not in file_set:
                raise FileNotFoundError(f'Missing matching label: {label}')
            pairs.append((image, label))
        # Validate every pair before creating/replacing any prepared files.
        records = []
        for image, label in pairs:
            rgb, gt = read(image), read(label)
            with Image.open(io.BytesIO(rgb)) as im, Image.open(io.BytesIO(gt)) as mask:
                im.load(); mask.load()
                ids = np.asarray(mask)
                if im.mode != 'RGB' or ids.ndim != 2 or im.size != mask.size:
                    raise ValueError(f'Expected matching RGB/2D TIFF pair: {image}')
                unique = np.unique(ids)
                if not np.isin(unique, list(range(9)) + [255]).all():
                    raise ValueError(f'Invalid label IDs in {label}: {unique.tolist()}')
                size = list(im.size)
            records.append(dict(image=image, label=label, filename=PurePosixPath(image).name,
                                size_wh=size, label_ids=unique.tolist(),
                                image_sha256=sha256(rgb), label_sha256=sha256(gt)))
        selected = set(names)
        for sub in ['img_dir/val', 'ann_dir/val']:
            directory = out / sub
            if directory.exists():
                extras = [p.name for p in directory.iterdir() if p.is_file() and p.name not in selected]
                if extras:
                    raise ValueError(f'Unexpected existing files in {directory}: {extras[:5]}')
        for record in records:
            for key, sub in [('image', 'img_dir/val'), ('label', 'ann_dir/val')]:
                target = out / sub / record['filename']
                if target.is_symlink():
                    raise ValueError(f'Refusing output symlink: {target}')
                if target.exists() and sha256(target.read_bytes()) != record[key + '_sha256']:
                    raise ValueError(f'Refusing to overwrite different output: {target}')
        for record in records:
            for key, sub in [('image', 'img_dir/val'), ('label', 'ann_dir/val')]:
                target = out / sub / record['filename']
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    part = target.with_name(target.name + '.part')
                    part.write_bytes(read(record[key]))
                    part.replace(target)
        (out / 'splits').mkdir(parents=True, exist_ok=True)
        (out / 'splits/val.txt').write_text(''.join(Path(n).stem + '\n' for n in sorted(names)))
        metadata = dict(dataset='OpenEarthMap', source=SOURCE, source_path=str(root),
                        protocol='official-val-available-rgb-without-xbd',
                        validation_list_count=len(val), prepared_count=len(records),
                        missing_rgb=sorted(val_names - selected), records=records,
                        classes=CLASSES, palette=PALETTE, reduce_zero_label=False,
                        background_id=0, ignore_id=255,
                        val_list_sha256=sha256(val_content),
                        note='Missing RGB entries are recorded; never filled from train/test/xBD. TIFF bytes unchanged.')
        (out / 'processing_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(f'Prepared {len(records)} validation pairs -> {out}')
        print(f'val.txt: {len(val)} entries; unavailable RGB: {len(val_names-selected)}')
    finally:
        if archive:
            archive.close()


if __name__ == '__main__':
    main()
