#!/usr/bin/env python3
"""Replace selected qualitative rows using a verified server-image archive."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

FIG = Path(__file__).resolve().parents[1] / 'figures'
FILES = {
    'Input': 'original.png', 'Ground truth': 'gt_overlay.png',
    'Pi-Seg': 'piseg_overlay.png', 'RSKT-Seg': 'rskt_overlay.png',
    'SegEarth-OV': 'segearth_ov_overlay.png', 'SegEarth-OV3': 'segearth_ov3_overlay.png',
    'ROSE-SAM3': 'rose_sam3_overlay.png', 'SAM 3 Semantic-only': 'semantic_only_overlay.png',
    'ReCA-SAM3 (Ours)': 'full_overlay.png',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Contains transfer_manifest.json and original PNG/status files.')
    args = parser.parse_args()
    source = FIG / 'src/qualitative_comparison.drawio'
    tree = ET.parse(source)
    graph = tree.find('.//mxGraphModel')
    cells = {cell.get('id'): cell for cell in graph.findall('root/mxCell')}
    geometry = {key: ET.tostring(cell.find('mxGeometry')) if cell.find('mxGeometry') is not None else None
                for key, cell in cells.items()}
    bp = FIG / 'assets/qualitative/figure_bindings.json'
    mp = FIG / 'assets/qualitative/manifest.json'
    bindings = json.loads(bp.read_text())
    manifest = json.loads(mp.read_text())
    if bindings['columns'] != list(FILES):
        raise ValueError('Unexpected qualitative column order; preserve the current nine-column layout.')

    payloads, samples = {}, {}
    with tarfile.open(args.archive) as archive:
        transfer = json.load(archive.extractfile('transfer_manifest.json'))
        selected = transfer['selected']
        if not selected or not set(selected).issubset(bindings['rows']):
            raise ValueError('Selected datasets must already exist in the figure.')
        records = {record['path']: record for record in transfer['files']}

        def read(dataset, filename):
            path = f'{dataset}/{selected[dataset]}/{filename}'
            raw = archive.extractfile(path).read()
            record = records[path]
            if len(raw) != record['bytes'] or sha(raw) != record['sha256']:
                raise ValueError(f'Archive file identity mismatch: {path}')
            return raw

        for dataset, sample_id in selected.items():
            sample = dict(dataset=dataset, sample=sample_id, remote_root=transfer['remote_root'],
                          model_records={}, source_files=[], status_files=[])
            for column, filename in FILES.items():
                raw = read(dataset, filename)
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    if column == 'Input':
                        sample['size_wh'] = list(image.size)
                    elif list(image.size) != sample['size_wh']:
                        raise ValueError(f'Panel size differs from input: {dataset}/{filename}')
                    image = image.convert('RGB')
                    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    buffer = io.BytesIO()
                    image.save(buffer, format='PNG')
                payloads[dataset, column] = (raw, buffer.getvalue())
                sample['source_files'].append(dict(path=f'{dataset}/{sample_id}/{filename}',
                                                   bytes=len(raw), sha256=sha(raw)))
                if column == 'Input':
                    continue
                model = filename.removesuffix('_overlay.png')
                status_raw = read(dataset, model + '_status.json')
                status = json.loads(status_raw)
                info = status.get('metadata', {})
                if status['status'] != 'PASS' or info.get('alpha') != 0.4:
                    raise ValueError(f'Unverified or incompatible overlay: {dataset}/{model}')
                method = info.get('method_metadata', {})
                sample['model_records'][model] = dict(
                    status='PASS', signature=status.get('signature'),
                    checkpoint=info.get('checkpoint', method.get('checkpoint')),
                    config=info.get('config', method.get('config')),
                    alpha=info['alpha'], spec_sha256=info.get('spec_sha256'),
                    input_path=info.get('input_path'), protocol_id=info.get('protocol_id'))
                sample['status_files'].append(dict(path=f'{dataset}/{sample_id}/{model}_status.json',
                                                   bytes=len(status_raw), sha256=sha(status_raw)))
            palettes = {record['spec_sha256'] for record in sample['model_records'].values()}
            if len(palettes) != 1 or None in palettes:
                raise ValueError(f'Inconsistent shared palette: {dataset}')
            protocol = sample['model_records']['full']['protocol_id']
            split = re.search(r'_(val|test)(?=[_0-9]|$)', protocol or '')
            if split is None:
                raise ValueError(f'Cannot verify source split: {dataset}/{protocol}')
            sample['source_split'] = split.group(1)
            samples[dataset] = sample

    replaced = 0
    for binding in bindings['bindings']:
        dataset, column = binding['dataset'], binding['column']
        if dataset not in selected:
            continue
        raw, embedded = payloads[dataset, column]
        cell = cells[binding['embedded_cell_id']]
        style = cell.get('style')
        replacement = 'image=data:image/png,' + base64.b64encode(embedded).decode()
        updated, count = re.subn(r'image=data:image/png,[^;]*', replacement, style)
        if count != 1:
            raise ValueError(f'Expected one embedded image in cell {cell.get("id")}')
        cell.set('style', updated)
        relative = f'{dataset}/{selected[dataset]}/{FILES[column]}'
        binding.update(sample=selected[dataset], sha256=sha(raw),
                       original_asset_path=f'paper/figures/assets/qualitative/{relative}',
                       remote_source=f"{transfer['remote_root']}/{relative}",
                       embedded_png_sha256=sha(embedded))
        replaced += 1
    if replaced != len(selected) * len(FILES):
        raise ValueError('Incomplete row replacement.')
    if geometry != {key: ET.tostring(cell.find('mxGeometry')) if cell.find('mxGeometry') is not None else None
                    for key, cell in cells.items()}:
        raise ValueError('Image replacement must not change layout geometry.')
    old_root = manifest.pop('remote_root', None)
    roots = manifest.setdefault('remote_roots', {})
    for i, old in enumerate(manifest['samples']):
        dataset = old['dataset']
        roots.setdefault(dataset, old.get('remote_root', old_root))
        if dataset in samples:
            manifest['samples'][i] = samples[dataset]
            roots[dataset] = transfer['remote_root']
    bindings['embedded_preprocessing'] = (
        'Replaced panels use RGB thumbnails with maximum side 512, displayed in the existing '
        '180x180 square cells without cropping. Unselected panels are retained without re-encoding.')
    manifest['storage'] = ('72 figure images embedded in qualitative_comparison.drawio; source_files '
                           'and status_files retain server paths and SHA256. Standalone images are not retained.')
    manifest['latest_sample_update'] = dict(selected=selected, replaced_panels=replaced,
                                           archive_sha256=sha(args.archive.read_bytes()))
    tree.write(source, encoding='utf-8', xml_declaration=True)
    save(bp, bindings)
    save(mp, manifest)
    print(f'Updated {len(selected)} rows / {replaced} panels; preserved the existing layout and other rows.')


if __name__ == '__main__':
    main()
