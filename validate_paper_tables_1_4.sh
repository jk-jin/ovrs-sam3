#!/usr/bin/env bash
# Single entry for all paper scoring. Uses the installed project environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${PYTHON_BIN:-/root/miniconda3/envs/ovrs_sam3/bin/python}" -B -u - "$@" <<'PY'
import argparse
import importlib
import sys
import types
from collections import Counter
from pathlib import Path

root = Path.cwd()
package = types.ModuleType('_paper_validation_entry')
package.__path__ = [str(root)]
sys.modules[package.__name__] = package
m = importlib.import_module(package.__name__ + '.utils.experiment_suite')
suite = m.load_suite('configs/suites/paper_validate.py')
suite['validation_name'] = 'paper_final'
suite['seeds'] = [42]
suite['selections'] = [dict(variant=e['variant'], seed=42,
    checkpoint=f"work_dirs/reca_sam3_paper/{e['variant']}/seed_42/train/best.pth")
    for e in suite['experiments']]
for entry in suite['baselines']:
    entry['checkpoint'] = 'weights/sam3.pt'
variants = [e['variant'] for e in suite['experiments'] + suite['baselines']]
parser = argparse.ArgumentParser(description='All 93 paper validation jobs; resume matching completed results.')
parser.add_argument('--check-only', '--dry-run', action='store_true', dest='check_only',
                    help='Check datasets, weights, config identities and existing results; no GPU or outputs.')
parser.add_argument('--only', nargs='+', choices=variants)
parser.add_argument('--devices', nargs='+', default=['cuda:0'])
parser.add_argument('--validation-name', default='paper_final')
args = parser.parse_args()
suite['validation_name'] = m.token(args.validation_name)

print('Checking checkpoints and building the complete validation matrix...', flush=True)
jobs, pending = m.validation_jobs(suite, args.only)
if pending or (not args.only and len(jobs) != 93):
    raise RuntimeError(f'Incomplete validation matrix: {len(jobs)} jobs; pending={pending}')
seen_datasets = set()
states = Counter()
for job in jobs:
    cfg = job['cfg']
    if cfg['visualization']['enabled']:
        raise RuntimeError('Scoring must not generate visualizations')
    if job['dataset'] not in seen_datasets:
        data = cfg['val_dataloader']['dataset']
        images, labels = m.resolve(data['img_dir']), m.resolve(data['ann_dir'])
        samples = sorted(p for p in images.glob('*' + data['img_suffix']) if p.is_file())
        if not samples or not labels.is_dir():
            raise FileNotFoundError(f"{job['dataset']}: no paired evaluation data")
        missing = [p.name for p in samples if not (labels / (p.stem + data['seg_suffix'])).is_file()]
        if missing:
            raise FileNotFoundError(f"{job['dataset']}: missing labels: {missing[:5]}")
        print(f"DATASET {job['dataset']}: {len(samples)} paired images", flush=True)
        seen_datasets.add(job['dataset'])
    work = Path(job['work'])
    previous = m.read_json(work / 'suite_status.json')
    if previous and previous.get('signature') != job['signature']:
        raise ValueError(f'Existing result has a different config or weight: {work}; use --validation-name for new results.')
    if previous and previous.get('status') == 'completed' and list((work / 'results').glob('*.json')):
        states['completed_matching'] += 1
    else:
        states['pending'] += 1
for variant, count in sorted(Counter(job['variant'] for job in jobs).items()):
    print(f'VARIANT {variant}: {count} targets', flush=True)
print(f'PREFLIGHT PASS: {len(jobs)} jobs; {dict(states)}; visualization disabled', flush=True)
if args.check_only:
    raise SystemExit(0)
results = m.execute_jobs(jobs, args.devices, resume=True)
summary_root = m.resolve(suite['root']) / 'validation' / suite['validation_name']
summary_root.mkdir(parents=True, exist_ok=True)
m.atomic_write_json(summary_root / 'validate_summary.json', dict(jobs=results, pending=[]))
m.write_validation_summary(summary_root, jobs)
print('RESULTS', summary_root, flush=True)
raise SystemExit(int(any(r['status'] == 'failed' for r in results)))
PY
