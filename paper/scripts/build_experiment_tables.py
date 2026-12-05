#!/usr/bin/env python3
"""Small paper-only renderer. Literature scalars and native fraction rows stay distinct."""
from __future__ import annotations
import argparse
import csv
import json
import re
import statistics
import math
import hashlib
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

class DataError(ValueError):
    pass

def number(value, upper):
    if value is None or str(value).strip() == '':
        return None
    try:
        n = Decimal(str(value))
    except InvalidOperation as exc:
        raise DataError(f'Invalid number: {value!r}') from exc
    if not n.is_finite() or not Decimal(0) <= n <= Decimal(upper):
        raise DataError(f'Out-of-range/non-finite number: {value!r}')
    return n

def latex(value):
    return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','_':r'\_', '#':r'\#','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in str(value))

def read_literature(path):
    records = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        input_rows=list(csv.DictReader(stream))
    for r in input_rows:
        rid = r['result_id']
        if not rid or rid in records:
            raise DataError(f'Duplicate/empty literature result_id: {rid}')
        if r['unit'] not in {'percent','fraction'}:
            raise DataError(f'{rid}: unit must be explicit')
        number(r['value'],100 if r['unit']=='percent' else 1)
        if r['protocol_status'] not in {'matched','reference_only','unresolved','incompatible'}:
            raise DataError(f'{rid}: invalid protocol_status')
        if r['report_type'] not in {'original_reported','reproduced_by_source','requoted_by_source'}:
            raise DataError(f'{rid}: invalid report_type')
        if r['value'].strip():
            for key in ['method_citekey','source_citekey','source_version','row_label','column_label']:
                if not r[key].strip():
                    raise DataError(f'{rid}: missing provenance {key}')
            evidence = r.get('evidence_type') or 'pdf'
            if evidence == 'pdf':
                if not r['pdf_filename'].lower().endswith('.pdf') or not re.fullmatch('[0-9a-f]{64}',r['pdf_sha256']) or not r['pdf_page'].isdigit() or int(r['pdf_page']) < 1 or not r['table_id']:
                    raise DataError(f'{rid}: invalid PDF fingerprint/page/table')
            elif evidence in {'publisher_abstract','publisher_table'}:
                domain = 'https://ieeexplore.ieee.org/' if evidence == 'publisher_abstract' else 'https://www.mdpi.com/'
                locator = 'Abstract' if evidence == 'publisher_abstract' else r['table_id']
                if not r.get('source_url','').startswith(domain) or not locator or r.get('source_locator') != locator or any(r[k] for k in ('pdf_filename','pdf_sha256','pdf_page')) or (evidence == 'publisher_abstract' and r['table_id']):
                    raise DataError(f'{rid}: publisher evidence must have its own locator, not PDF provenance')
                if evidence == 'publisher_abstract' and r['protocol_status'] != 'unresolved':
                    raise DataError(f'{rid}: abstract-only protocol remains unresolved')
            else:
                raise DataError(f'{rid}: unsupported evidence_type')
            if r['dataset']=='LoveDA' and r['protocol_status'] in {'matched','reference_only'}:
                if r['class_count']!='7' or r['include_background']!='true':
                    raise DataError(f'{rid}: LoveDA must explicitly include all 7 classes')
        records[rid]=r
    return records

def read_native(path):
    if not path.exists():
        return {}
    records={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        required={'eval_id','method_id','variant_id','seed','training_dataset','eval_dataset','eval_split','eval_protocol_id','is_full','checkpoint_sha256','miou_fraction','per_class','source','result_path'}
        if not required.issubset(reader.fieldnames or []):
            raise DataError('Native CSV lacks actual standard long-table fields')
        for r in reader:
            rid=r['eval_id']
            if not rid or rid in records:
                raise DataError(f'Duplicate/empty native eval_id: {rid}')
            number(r['miou_fraction'],1)  # Validate even unselected illegal values.
            records[rid]=r
    return records

def read_evaluation_summary(path, archived):
    """Read uploaded aggregate results without inventing per-class measurements."""
    records = {}
    identities, weights, protocols = set(), {}, {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for raw in rows:
        rid, variant, dataset = raw['eval_id'], raw['variant_id'], raw['dataset_column']
        seed = int(raw['seed'])
        identity = (variant, seed, dataset)
        if not rid or rid in records or identity in identities:
            raise DataError('Duplicate evaluation identity in uploaded CSV')
        identities.add(identity)
        if (raw['status'] != 'completed' or raw['is_full'].lower() != 'true'
                or int(raw['evaluated_samples']) != int(raw['expected_samples'])
                or int(raw['expected_samples']) <= 0):
            raise DataError(f'{rid}: incomplete uploaded evaluation')
        for metric in ('miou', 'macc', 'pixel_acc'):
            fraction = number(raw[metric + '_fraction'], 1)
            percent = number(raw[metric + '_percent'], 100)
            if fraction is None or percent is None or abs(fraction * 100 - percent) > Decimal('1e-10'):
                raise DataError(f'{rid}: fraction/percent mismatch')
        checkpoint = raw['checkpoint_sha256']
        if not re.fullmatch('[0-9a-f]{64}', checkpoint):
            raise DataError(f'{rid}: missing checkpoint hash')
        if weights.setdefault((variant, seed), checkpoint) != checkpoint:
            raise DataError('A variant must reuse one checkpoint across datasets')
        signature = tuple(raw[k] for k in ('protocol_id', 'split', 'sample_list_sha256',
                          'prediction_prob_threshold', 'background_prob_threshold',
                          'input_hw', 'keep_ratio', 'tta_enabled', 'class_names_json'))
        if protocols.setdefault(dataset, signature) != signature:
            raise DataError('Variants must share evaluation samples, classes and inference settings')
        names = json.loads(raw['class_names_json'])
        if len(names) != int(raw['metric_class_count']):
            raise DataError(f'{rid}: class-count mismatch')
        training = json.loads(raw['training_json'])
        row = dict(raw, method_id='sam3_semantic' if variant.startswith('semantic_') else 'reca_sam3',
                   record_type='single_run', role='evaluation', source='native',
                   training_dataset=training['dataset'], eval_dataset=dataset.lower(),
                   eval_split=raw['split'], eval_protocol_id=raw['protocol_id'],
                   class_names=raw['class_names_json'], per_class='[]',
                   result_path=path.as_posix(), summary_source=path.as_posix())
        row['eval_dataset'] = {'iSAID-15-IgnBG':'isaid', 'iSAID-16-BG':'isaid',
                               'UDD5':'udd'}.get(dataset, dataset.lower())
        # Reuse archived class counts only when identity, samples and ALL aggregate
        # metrics agree. Keep their actual source eval_id separate from the CSV ID.
        for old in archived.values():
            keys = ('variant_id', 'seed', 'checkpoint_sha256', 'eval_protocol_id',
                    'eval_split', 'expected_samples', 'evaluated_samples')
            if (json.loads(old.get('class_names','[]')) == names and
                    all(str(old.get(k)) == str(row[k]) for k in keys)) and all(
                    old.get(k + '_fraction') and math.isclose(float(old[k + '_fraction']),
                    float(row[k + '_fraction']), rel_tol=0, abs_tol=1e-14)
                    for k in ('miou', 'macc', 'pixel_acc')):
                source = Path(old['result_path'])
                if not source.is_file():
                    continue
                evaluation = json.loads(source.read_text())['evaluation']
                if (evaluation.get('sample_list_sha256') != raw['sample_list_sha256']
                        or evaluation.get('geometry') != dict(input_hw=json.loads(raw['input_hw']),
                                                             keep_ratio=raw['keep_ratio'].lower()=='true')
                        or evaluation.get('background_prob_threshold') != float(raw['background_prob_threshold'])
                        or evaluation.get('postprocess',{}).get('prediction_prob_threshold') != float(raw['prediction_prob_threshold'])
                        or evaluation.get('tta',{}).get('enabled') != (raw['tta_enabled'].lower()=='true')):
                    continue
                row['per_class'] = old['per_class']
                row['per_class_source_eval_id'] = old['eval_id']
                break
        records[rid] = row
    if not records:
        raise DataError('Empty uploaded evaluation summary')
    return records


def load_paper_native(spec, spec_path, native_path):
    records = read_native(native_path)
    if spec.get('evaluation_summary'):
        records.update(read_evaluation_summary(spec_path.parent / spec['evaluation_summary'], records))
    return records

def native_scores(selector, records, row, dataset, spec, metric='miou'):
    ids=selector.get('eval_ids',[])
    if not ids:
        raise DataError('Native selection requires explicit eval_ids')
    if len(ids)!=len(set(ids)):
        raise DataError('Duplicate eval_id in selection')
    expected=selector.get('expected_seeds')
    hashes=selector.get('checkpoint_sha256_by_seed',{})
    if not expected or len(expected)!=len(set(expected)):
        raise DataError('Predeclared unique expected_seeds required')
    for name in ['eval_protocol_id','eval_split']:
        if not selector.get(name):
            raise DataError(f'Explicit native {name} required')
    values={};seen=[]
    for rid in ids:
        if rid not in records:
            raise DataError(f'Selected native eval_id not found: {rid}')
        r=records[rid]
        if r.get('source')!='native' or r.get('record_type')!='single_run':
            raise DataError(f'{rid}: literature summaries cannot be averaged with native seeds')
        if r.get('role')!='evaluation' or r.get('status')!='completed' or r['is_full'].lower()!='true':
            raise DataError(f'{rid}: only complete formal native evaluation is accepted')
        if '/fixtures/' in r['result_path'].replace('\\','/') or not r['result_path']:
            raise DataError(f'{rid}: fixture/missing result path is not an experiment')
        try:
            seed=int(r['seed']);done=int(r['evaluated_samples']);total=int(r['expected_samples'])
        except (ValueError,KeyError) as exc:
            raise DataError(f'{rid}: seed and sample counts must be explicit') from exc
        if seed in seen or total<=0 or done!=total:
            raise DataError(f'{rid}: duplicate seed/checkpoint or incomplete sample counts')
        h=r['checkpoint_sha256']
        if not re.fullmatch('[0-9a-f]{64}',h) or hashes.get(str(seed))!=h:
            raise DataError(f'{rid}: checkpoint hash must be explicitly selected per seed')
        if r['method_id']!=row['method_id'] or r['variant_id']!=row['variant_id']:
            raise DataError(f'{rid}: method/variant mismatch')
        if r['training_dataset'].lower()!=row.get('training_dataset',spec['training_dataset']).lower():
            raise DataError(f'{rid}: training-source mismatch')
        actual=spec['dataset_aliases'].get(r['eval_dataset'].lower(),r['eval_dataset'])
        if actual!=dataset or r['eval_protocol_id']!=selector['eval_protocol_id'] or r['eval_split']!=selector['eval_split']:
            raise DataError(f'{rid}: dataset/split/protocol mismatch')
        if dataset=='OpenEarthMap':
            classes=json.loads(r['per_class']);names=json.loads(r.get('class_names','[]'))
            class_ids = (list(range(int(r['metric_class_count']))) if r.get('summary_source')
                         else sorted(c['class_id'] for c in classes))
            if total!=384 or len(names)!=9 or names[0]!='background' or class_ids!=list(range(9)):
                raise DataError(f'{rid}: OpenEarthMap requires the 384-image native nine-class evaluation')
        if dataset=='LoveDA':
            classes=json.loads(r['per_class']);names=json.loads(r.get('class_names','[]'))
            wanted=['background','building','road','water','barren','forest','agricultural']
            if names!=wanted or (not r.get('summary_source') and
                                sorted((c['class_id'],c['class_name']) for c in classes)!=list(enumerate(wanted))):
                raise DataError(f'{rid}: LoveDA seven-class/background mismatch')
            if any(c.get('union') is None or float(c['union'])<=0 or number(c.get('iou'),1) is None for c in classes):
                raise DataError(f'{rid}: missing/zero-union LoveDA class')
        if metric == 'miou':
            raw_value = r['miou_fraction']
        else:
            class_name = metric.removeprefix('iou.')
            matches = [c for c in json.loads(r['per_class']) if c['class_name'] == class_name]
            if not metric.startswith('iou.') or len(matches) != 1:
                raise DataError(f'{rid}: missing/ambiguous per-class metric {metric}')
            raw_value = matches[0].get('iou')
        n=number(raw_value,1)
        if n is None:
            raise DataError(f'{rid}: selected native score is missing')
        values[seed]=float(n)*100;seen.append(seed)
    if set(seen)!=set(expected):
        raise DataError('Native selected seeds differ from predeclared seed set')
    if spec['std_ddof']!=1:
        raise DataError('This renderer uses sample standard deviation (ddof=1)')
    return values

def format_native(values, spec):
    values=list(values)
    dec=spec['native_decimals'];mean=statistics.mean(values)
    return (f'{mean:.{dec}f}'+(rf' $\pm$ {statistics.stdev(values):.{dec}f}' if len(values)>1 else ''),mean)

def native_value(selector, records, row, dataset, spec, metric='miou'):
    return format_native(native_scores(selector,records,row,dataset,spec,metric).values(),spec)

def scalar_literature(r):
    n=number(r['value'],100 if r['unit']=='percent' else 1)
    if n is None:
        return '--',None
    value=n if r['unit']=='percent' else n*100
    return f'{value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP):.1f}',float(value)


def displayed_number(cell):
    match=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)(?: \$\\pm\$ ([0-9]+(?:\.[0-9]+)?))?',cell)
    return (Decimal(match[1]), Decimal(match[2]) if match[2] else None) if match else None


def format_and_bold(rows, lower_is_better=False, maximize_columns=()):
    result=[]
    for row in rows:
        if isinstance(row,str):
            result.append(row);continue
        cells=[]
        for cell in row:
            parsed=displayed_number(cell)
            if parsed:
                mean,std=parsed
                cell=f'{mean.quantize(Decimal("0.1"),rounding=ROUND_HALF_UP):.1f}'
                if std is not None:cell+=rf' $\pm$ {std.quantize(Decimal("0.1"),rounding=ROUND_HALF_UP):.1f}'
            cells.append(cell)
        result.append(cells)
    width=max((len(r) for r in result if isinstance(r,list)),default=0)
    for col in range(width):
        selected=[(r,displayed_number(r[col])) for r in result if isinstance(r,list) and col<len(r) and displayed_number(r[col])]
        if not selected:continue
        best=(min if lower_is_better and col not in maximize_columns else max)(n[0] for _,n in selected)
        for row,n in selected:
            if n[0]==best:row[col]=r'\textbf{'+row[col]+'}'
    return result


def ablation_average(row,native,spec):
    selectors=row.get('native_selection',{})
    if any(ds not in selectors for ds in spec['ablation_datasets']):return '--'
    scores=[native_scores(selectors[ds],native,row,ds,spec) for ds in spec['ablation_datasets']]
    seeds=set(scores[0])
    if any(set(s)!=seeds for s in scores):raise DataError('Ablation averages require identical seed sets')
    return format_native([statistics.mean(s[seed] for s in scores) for seed in sorted(seeds)],spec)[0]


def resolve(row,dataset,lit,native,spec,missing):
    rid=row.get('literature_record_ids',{}).get(dataset)
    if rid:
        if not isinstance(rid,str) or rid not in lit:
            raise DataError(f'Explicit unique literature result_id required: {rid!r}')
        r=lit[rid]
        if r['dataset']!=dataset or r['method_id']!=row['method_id'] or r['method_variant']!=row['variant_id'] or r['metric']!='miou':
            raise DataError(f'{rid}: selected literature cell identity mismatch')
        if r['protocol_status']=='unresolved' and rid in spec.get('approved_reported_result_ids',[]):
            if row.get('panel')!='reference':
                raise DataError(f'{rid}: approved reported values belong in the reference panel only')
            display,value=scalar_literature(r)
            return display,value,False
        if r['protocol_status'] in {'unresolved','incompatible'}:
            missing.append({'row':row['row_id'],'dataset':dataset,'reason':r['protocol_status'],'result_id':rid})
            return '--',None,False
        if row.get('panel')!='reference' and r['protocol_status']!='matched':
            raise DataError(f'{rid}: reference-only result cannot enter direct-comparison region')
        display,value=scalar_literature(r)
        return display,value,r['protocol_status']=='matched'
    selected=row.get('native_selection',{}).get(dataset)
    if selected:
        display,value=native_value(selected,native,row,dataset,spec)
        return display,value,True
    missing.append({'row':row['row_id'],'dataset':dataset,'reason':'planned_or_not_reported'})
    return '--',None,False

def measurement(selection, native, row_id, field, missing):
    """Read an explicitly selected efficiency field from an existing standard JSON.

    No efficiency schema is guessed: json_path and display_scale must be selected
    after the actual measurement format is known. No new result format is stored.
    """
    if not selection:
        missing.append({'row':row_id,'metric':field,'reason':'planned_measurement'})
        return '--'
    rid=selection['eval_id']
    if rid not in native:raise DataError(f'Measurement eval_id not found: {rid}')
    row=native[rid]
    if row.get('source')!='native' or row.get('status')!='completed' or row.get('role')!='evaluation' or row['is_full'].lower()!='true':
        raise DataError('Efficiency must come from complete native evaluation')
    path=Path(row['result_path'])
    if not path.is_file() or '/fixtures/' in path.as_posix():raise DataError('Actual standard measurement JSON required')
    raw=json.loads(path.read_text())
    if raw['eval_id']!=rid or raw['checkpoint']['sha256']!=row['checkpoint_sha256']:
        raise DataError('Measurement JSON does not match selected result/checkpoint')
    if selection.get('checkpoint_sha256')!=row['checkpoint_sha256']:
        raise DataError('Measurement checkpoint must be explicitly selected')
    json_path=selection['json_path']
    if not json_path.startswith('efficiency.'):
        raise DataError('Measurement json_path must refer to existing efficiency payload')
    value=raw
    for part in json_path.split('.'):
        if not isinstance(value,dict) or part not in value:raise DataError('Selected efficiency field missing')
        value=value[part]
    n=number(value,10**15)
    if n is None:raise DataError('Selected efficiency measurement is null')
    scale=Decimal(str(selection['display_scale']))
    if not scale.is_finite() or scale<=0:raise DataError('Positive explicit display_scale required')
    return f'{n*scale:.1f}'


def table(caption,label,columns,rows,align,wide=False,note=''):
    rows=format_and_bold(rows,lower_is_better=label=='tab:efficiency',
                         maximize_columns=(4,) if label=='tab:efficiency' else ())
    note += (' Bold: lowest cost or highest FPS.' if label=='tab:efficiency' else ' Bold: column best; displayed ties are retained.')
    env='table*' if wide else 'table'
    align=align.replace('p{','L{')
    content=[f'\\begin{{{env}}}'+('[!tbp]' if wide else '[!htbp]'),r'\centering',f'\\caption{{{caption}}}',f'\\label{{{label}}}',r'\footnotesize',(r'\setlength{\tabcolsep}{0.75pt}' if label in {'tab:ablation_core','tab:ablation_freeze'} else r'\setlength{\tabcolsep}{2pt}'),f'\\begin{{tabularx}}{{\\linewidth}}{{{align}}}',r'\toprule',' & '.join(columns)+r'\\',r'\midrule']
    for row in rows:
        if isinstance(row,str):content.append(row)
        else:content.append(' & '.join(row)+r'\\')
    content += [r'\bottomrule',r'\end{tabularx}']
    if note:content += [r'\par\vspace{3pt}',r'\begin{minipage}{\linewidth}',r'\footnotesize '+note,r'\end{minipage}']
    content.append(f'\\end{{{env}}}')
    return '\n'.join(content)+'\n'


def read_performance_summary(path):
    """Read separately supplied timing records, never treating them as mIoU runs."""
    rows = json.loads(path.read_text())
    records = {}
    for row in rows:
        variant = row['variant']
        if variant in records:
            raise DataError('Duplicate performance variant: ' + variant)
        for key in ('total_parameters_m', 'trainable_parameters_m', 'time_ms', 'fps',
                    'peak_memory_gb', 'num_prompts', 'num_measurements'):
            if number(row.get(key), 10**15) is None:
                raise DataError('Missing performance field: ' + key)
        if row['time_ms'] <= 0 or row['num_measurements'] <= 0 or row['num_prompts'] <= 0:
            raise DataError('Performance latency/counts must be positive')
        if row['trainable_parameters_m'] > row['total_parameters_m']:
            raise DataError('Trainable parameters exceed total parameters')
        if not math.isclose(row['fps'], 1000 / row['time_ms'], rel_tol=1e-6):
            raise DataError('Performance FPS/latency mismatch')
        records[variant] = row
    if len({(r['num_prompts'], r['num_measurements']) for r in rows}) != 1:
        raise DataError('Performance rows must use the same prompt and measurement counts')
    return records


def plot_loveda(series, class_names, output):
    """Write a vector grouped bar chart from the selected unrounded class IoUs."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator
    output.mkdir(parents=True, exist_ok=True)
    data = dict(class_names=class_names, metric='IoU (%)', y_limits=[0, 80], series=series)
    (output / 'loveda_per_class.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    with plt.rc_context({'font.family':'serif', 'font.serif':['STIXGeneral','DejaVu Serif'],
                         'font.size':9, 'pdf.fonttype':42, 'ps.fonttype':42,
                         'axes.linewidth':0.65, 'xtick.major.width':0.65, 'ytick.major.width':0.65}):
        figure, axis = plt.subplots(figsize=(7.1, 2.35))
        figure.subplots_adjust(left=.065, right=.993, bottom=.18, top=.85)
        width = .34
        for index, row in enumerate(series):
            positions = [x + (index - .5) * width for x in range(len(class_names))]
            bars = axis.bar(positions, row['values'], width, label=row['name'],
                            color=['#AEB8C2','#4B7EA6'][index], edgecolor='white', linewidth=.4)
            axis.bar_label(bars, labels=[f'{v:.1f}' for v in row['values']], padding=2, fontsize=8.5)
        axis.set_xticks(range(len(class_names)), [name.title() for name in class_names])
        axis.set_xlim(-.6, len(class_names)-.4)
        axis.set_ylim(0, 80)
        axis.yaxis.set_major_locator(MultipleLocator(20))
        axis.set_ylabel('IoU (%)', fontweight='bold')
        axis.set_axisbelow(True)
        axis.grid(axis='y', color='#E4E8EC', linewidth=.5)
        axis.spines[['top','right']].set_visible(False)
        axis.tick_params(axis='x', length=0, pad=7)
        axis.legend(loc='lower center', bbox_to_anchor=(.5,1.01), ncol=2, frameon=False,
                    handlelength=1.4, columnspacing=2)
        figure.savefig(output / 'loveda_per_class.pdf', metadata={'Creator':'ReCA-SAM3 paper renderer',
                       'CreationDate':None, 'ModDate':None})
        plt.close(figure)
    baseline, full = series
    caption = (r'Per-class IoU on LoveDA. The corresponding mIoU is '
               f"{baseline['miou']:.1f}\\% for SAM 3 Semantic-only and {full['miou']:.1f}\\% for ReCA-SAM3.")
    (output / 'loveda_per_class.tex').write_text(
        '% Generated from the same native result selectors as the comparison tables.\n'
        '\\begin{figure*}[!tbp]\n\\centering\n'
        '\\includegraphics[width=\\textwidth]{figures/loveda_per_class.pdf}\n'
        f'\\caption{{{caption}}}\n\\label{{fig:loveda_per_class}}\n\\end{{figure*}}\n')
    manifest_path = output / 'figure_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        record = dict(name='loveda_per_class', kind='grouped_bar_chart', source='loveda_per_class.json',
                      pdf='loveda_per_class.pdf', generator='../scripts/build_experiment_tables.py',
                      source_sha256=hashlib.sha256((output/'loveda_per_class.json').read_bytes()).hexdigest(),
                      pdf_sha256=hashlib.sha256((output/'loveda_per_class.pdf').read_bytes()).hexdigest(),
                      generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      width_inches=7.1, height_inches=2.35, categories=7, series=2, vector=True)
        manifest['data_figures'] = [r for r in manifest.get('data_figures', [])
                                    if r['name'] != 'loveda_per_class'] + [record]
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')

def validate_shared_selections(spec):
    """One preselected checkpoint per variant/seed, shared across tables/domains."""
    selected = {}
    rows = [r for r in spec['main_rows'] if r['panel'] == 'native']
    rows += [dict(p, native_selection=spec['ablation_native_selection'].get(p['variant_id'], {}))
             for p in spec['ablation_rows'] + spec['freeze_rows']]
    weights = {}
    for row in rows:
        variant = row['variant_id']
        for dataset, selector in row.get('native_selection', {}).items():
            key = (variant, dataset)
            if key in selected and selected[key] != selector:
                raise DataError('The same variant/dataset must reuse one selection across tables')
            selected[key] = selector
            signature = (sorted(selector.get('expected_seeds', [])),
                         selector.get('checkpoint_sha256_by_seed', {}))
            if variant in weights and weights[variant] != signature:
                raise DataError('A variant must share seeds/checkpoints across evaluation datasets')
            weights[variant] = signature
        selections = row.get('native_selection', {})
        isaid = [selections[k] for k in ('iSAID-15-IgnBG', 'iSAID-16-BG') if k in selections]
        if len(isaid) == 2 and isaid[0]['eval_protocol_id'] == isaid[1]['eval_protocol_id']:
            raise DataError('The two iSAID columns require distinct evaluation protocols')


def plot_radar(spec, registry, literature, native, output):
    """Plot the same source-selected scores as the eight-domain comparison."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    radar = spec['radar']
    series = []
    for rid in radar['row_ids']:
        row = registry[rid]
        values = []
        for dataset in radar['datasets']:
            key = 'iSAID-' + radar['isaid_protocol'] if dataset == 'iSAID' else dataset
            if row['panel'] == 'native':
                value = native_value(row['native_selection'][key],native,row,dataset,spec)[1]
            else:
                if dataset == 'iSAID' and row['reported_protocols']['iSAID'] != radar['isaid_protocol']:
                    raise DataError('Radar iSAID protocols must agree')
                value = resolve(row,dataset,literature,native,spec,[])[1]
            if value is None:
                raise DataError('Radar requires eight actual scores per method')
            values.append(value)
        series.append(dict(row_id=rid, name=row['label'], values=values,
                           adaptation_data=row['adaptation_data'],
                           literature_record_ids=row.get('literature_record_ids'),
                           native_selection=row.get('native_selection')))
    data = dict(datasets=radar['datasets'], metric='mIoU (%)',
                radial_limits=radar['radial_limits'], notes=radar['source_notes'], series=series)
    output.mkdir(parents=True,exist_ok=True)
    source = output/'benchmark_radar.json'
    source.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    angles = [index * 2 * math.pi / 8 for index in range(8)]
    colors = ['#8096A6','#9B9F79','#8B78A6','#4D8190','#A35542']
    with plt.rc_context({'font.family':'Liberation Sans','font.size':8.5,'pdf.fonttype':42}):
        figure, axis = plt.subplots(figsize=(3.5,4.0),subplot_kw={'projection':'polar'})
        figure.subplots_adjust(left=.14,right=.86,bottom=.33,top=.91)
        axis.set_theta_offset(math.pi/2)
        axis.set_theta_direction(-1)
        axis.set_ylim(*radar['radial_limits'])
        axis.set_xticks(angles,['OEM','LoveDA','iSAID','Potsdam','Vaihingen','UAVid','UDD5','VDD'])
        axis.tick_params(axis='x',pad=9)
        axis.set_yticks([30,40,50,60,70,80],['30','40','50','60','70','80'],
                       fontsize=6.5,color='#7B838B')
        axis.set_rlabel_position(15)
        axis.grid(color='#DCE1E5',linewidth=.55)
        axis.spines['polar'].set_color('#CDD4DA')
        for index,row in enumerate(series):
            ours = row['row_id']=='full'
            axis.plot(angles+angles[:1],row['values']+row['values'][:1],color=colors[index],
                      linewidth=2 if ours else 1.1,marker=['o','s','^','D','o'][index],
                      markersize=3 if ours else 2.2,label=row['name'],zorder=5 if ours else 3,
                      linestyle='-' if ours else ['--','-.',':','-'][index])
            axis.fill(angles+angles[:1],row['values']+row['values'][:1],
                      color=colors[index],alpha=.09 if ours else .025)
            if ours:
                for angle,value in zip(angles,row['values']):
                    axis.annotate(f'{value:.1f}',(angle,value),xytext=(0,7 if math.cos(angle)>=0 else -10),
                                  textcoords='offset points',ha='center',fontsize=7,
                                  color=colors[index],fontweight='bold',
                                  bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.2))
        figure.legend(*axis.get_legend_handles_labels(),loc='lower center',ncol=2,
                      bbox_to_anchor=(.5,.035),frameon=False,fontsize=7.8,
                      handlelength=2,columnspacing=1.1,labelspacing=.8)
        low, high = radar['radial_limits']
        if any(not low <= value <= high for row in series for value in row['values']):
            raise DataError('Radar limits must include every score')
        figure.text(.5,.005,f'mIoU (%) | truncated shared scale: {low}-{high}',
                    ha='center',fontsize=7,color='#5F6770')
        figure.savefig(output/'benchmark_radar.pdf',metadata={'CreationDate':None,'ModDate':None})
        plt.close(figure)
    caption = (r'Eight-benchmark mIoU (\%). All radial axes are truncated to 25--80; '
               r'the center represents 25, not zero. Literature scores: '
               r'SegEarth-OV3~\cite{liSegEarthOV3ExploringSAM2026}, '
               r'ProC-SAM3~\cite{songPromptCalibratedSAM32026}, '
               r'ROSE-SAM3~\cite{songROSESAM3ResponseOrientedPrompt2026}, and '
               r'AdaSeg~\cite{mengAdaSeg2026}. ReCA-SAM3 uses DLRSD supervision; '
               r'AdaSeg trains its policy on FLAIR; the other methods are training-free. '
               r'iSAID includes background. OEM denotes OpenEarthMap. '
               r'Numbers label ReCA-SAM3; source settings follow Table~\ref{tab:main_segearth8}.')
    (output/'benchmark_radar.tex').write_text(
        '\\begin{figure}[t]\n\\centering\n'
        '\\includegraphics[width=\\linewidth]{figures/benchmark_radar.pdf}\n'
        f'\\caption{{{caption}}}\n\\label{{fig:benchmark_radar}}\n\\end{{figure}}\n')
    manifest_path=output/'figure_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        record=dict(name='benchmark_radar',kind='radar_chart',source=source.name,
                    pdf='benchmark_radar.pdf',generator='../scripts/build_experiment_tables.py',
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    pdf_sha256=hashlib.sha256((output/'benchmark_radar.pdf').read_bytes()).hexdigest(),
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    width_inches=3.5,height_inches=4.0,categories=8,series=len(series),vector=True)
        manifest['data_figures']=[r for r in manifest.get('data_figures',[]) if r['name']!='benchmark_radar']+[record]
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')


def comparison_cells(row, lit, native, spec, missing, layout):
    """Eight fixed datasets, one iSAID protocol, and an equal-dataset average."""
    cells, values, by_seed = [], [], []
    protocols = row.get('reported_protocols', {})
    for dataset in layout['datasets']:
        key = 'iSAID-' + layout['isaid_protocol'] if dataset == 'iSAID' else dataset
        if row['panel'] == 'native':
            selector = row.get('native_selection', {}).get(key)
            if selector:
                scores=native_scores(selector,native,row,dataset,spec)
                display,value=format_native(scores.values(),spec)
                by_seed.append(scores)
            else:
                display,value='--',None
                missing.append(dict(row=row['row_id'],dataset=key,reason='planned_or_not_reported'))
        elif dataset == 'iSAID':
            protocol=protocols.get('iSAID','unspecified')
            if protocol not in {'15-IgnBG','16-BG','unspecified'}:
                raise DataError(f'Unknown iSAID display protocol: {protocol}')
            if protocol == layout['isaid_protocol']:
                display,value,_=resolve(row,dataset,lit,native,spec,missing)
            else:
                display,value='--',None
                missing.append(dict(row=row['row_id'],dataset=key,reason='unassigned_or_different_iSAID_protocol'))
        else:
            display,value,_=resolve(row,dataset,lit,native,spec,missing)
        cells.append(display);values.append(value)
    if any(value is None for value in values):
        average='--'
        missing.append(dict(row=row['row_id'],dataset=layout['file'],metric='avg8',reason='incomplete_eight_dataset_results'))
    elif row['panel'] == 'native':
        # Average each seed across datasets first, then summarize across seeds.
        seeds=set(by_seed[0])
        if any(set(scores)!=seeds for scores in by_seed):
            raise DataError('Dataset averages require identical seed sets')
        average=format_native([statistics.mean(scores[seed] for scores in by_seed)
                               for seed in sorted(seeds)],spec)[0]
    else:
        # Use full source precision; do not average rounded display strings or
        # copy a published average computed over an unspecified subset.
        average=f'{sum(Decimal(str(v)) for v in values)/Decimal(8):.{spec["native_decimals"]}f}'
    return cells+[average]


def isaid_reference_note(rows, lit, native, spec):
    """Retain unassigned reports below the table, outside either scored protocol."""
    references = []
    for row in rows:
        if row['panel'] != 'reference' or row.get('reported_protocols', {}).get('iSAID', 'unspecified') != 'unspecified':
            continue
        value = resolve(row, 'iSAID', lit, native, spec, [])[0]
        if value != '--':
            references.append(latex(row['label']) + ': ' + value)
    return ('iSAID references (protocol unspecified; mIoU, \\%): ' + '; '.join(references) + '.') if references else ''


def build(args):
    spec = json.loads(args.spec.read_text())
    if spec.get('schema_version') != 3:
        raise DataError('Expected the paper table specification (schema_version=3)')
    lit = read_literature(args.literature)
    native = load_paper_native(spec, args.spec, args.native)
    common=['iSAID','LoveDA','Potsdam','Vaihingen','UAVid','UDD5','VDD']
    layouts=spec['comparison_tables']
    if len(layouts)!=2 or [p['datasets'] for p in layouts] != [['DLRSD']+common,['OpenEarthMap']+common]:
        raise DataError('The two comparisons require their fixed eight-dataset sets')
    if [p['isaid_protocol'] for p in layouts] != ['15-IgnBG','16-BG']:
        raise DataError('The RSKT and SegEarth comparisons require distinct iSAID protocols')
    registry={r['row_id']:r for r in spec['main_rows']}
    if len(registry)!=len(spec['main_rows']):
        raise DataError('Duplicate comparison row identity')
    for layout in layouts:
        ids=layout['row_ids']
        if len(ids)!=len(set(ids)) or set(ids)-registry.keys():
            raise DataError('Unknown or duplicate comparison row selection')
        if ids[-2:] != ['full','semantic_only']:
            raise DataError('Both comparisons must end with Full followed by the Semantic-only baseline')
    validate_shared_selections(spec)
    missing = []
    outputs = {}
    for layout in layouts:
        headers=[(r'\shortstack{iSAID\\15 cls.\\IgnBG}' if layout['isaid_protocol']=='15-IgnBG'
                  else r'\shortstack{iSAID\\16 cls.\\BG}') if d=='iSAID'
                 else r'\shortstack{OpenEarth\\Map}' if d=='OpenEarthMap' else d
                 for d in layout['datasets']]+['Avg.']
        column_count=len(headers)+2
        body = []
        group = None
        selected_rows=[registry[rid] for rid in layout['row_ids']]
        for row in selected_rows:
            if row['panel'] == 'native' and group != 'local':
                body.append(r'\midrule')
                group = 'local'
            if row['panel'] != 'native' and row['comparison_group'] != group:
                group = row['comparison_group']
                if body:
                    body.append(r'\midrule')
                body.append(r'\multicolumn{' + str(column_count) + r'}{l}{\textbf{' + latex(group) + r'}}\\')
            cells = comparison_cells(row, lit, native, spec, missing, layout)
            name = latex(row['label']).replace('×', r'$\times$')
            if row.get('citekey'):
                name += r'~\cite{' + row['citekey'] + '}'
            body.append([name, latex(row['adaptation_data'])] + cells)
        references = isaid_reference_note(selected_rows, lit, native, spec)
        note = layout['note'] + (r'\par ' + references if references else '')
        outputs[layout['file']] = table(
            layout['caption'], layout['label'], ['Method', layout['data_header']] + headers,
            body, r'@{}L{0.22\linewidth}L{0.09\linewidth}*{9}{C}@{}', True, note)

    chart_series = []
    for variant in ('semantic_only', 'full'):
        row = registry[variant]
        selector = row.get('native_selection', {}).get('LoveDA')
        metrics = ['iou.' + name for name in spec['per_class_names']] + ['miou']
        if selector:
            values = [native_value(selector,native,row,'LoveDA',spec,metric)[1] for metric in metrics]
        else:
            values = [None] * len(metrics)
            missing.extend(dict(row=row['row_id'],dataset='LoveDA',metric=metric,reason='planned_or_not_reported')
                           for metric in metrics)
        chart_series.append(dict(variant=variant, name='SAM 3 Semantic-only' if variant=='semantic_only' else 'ReCA-SAM3',
                                 values=values[:-1], miou=values[-1], native_selection=selector,
                                 per_class_sources=[native[rid].get('per_class_source_eval_id',rid)
                                                    for rid in selector['eval_ids']] if selector else []))

    for key, filename, label, caption in [
        ('ablation_rows','ablation_core.tex','tab:ablation_core',
         r'Ablation of prompt interaction, spatial aggregation, and supervision (mIoU, \%).'),
        ('freeze_rows','ablation_freeze.tex','tab:ablation_freeze',
         r'Effect of RemoteCLIP encoder adaptation (mIoU, \%).')]:
        if not spec[key]:
            continue
        body = []
        for p in spec[key]:
            variant = p['variant_id']
            row = dict(row_id=variant, method_id='reca_sam3', variant_id=variant,
                       native_selection=spec['ablation_native_selection'].get(variant, {}))
            values = [resolve(row,d,lit,native,spec,missing)[0] for d in spec['ablation_datasets']]
            average=ablation_average(row,native,spec)
            if key == 'ablation_rows':
                body.append([latex(p['name'])] + values + [average])
            else:
                body.append([latex(p['text_encoder']),latex(p['image_encoder'])] + values + [average])
        if key == 'ablation_rows':
            columns = ['Variant'] + [r'\shortstack{OpenEarth\\Map}' if d=='OpenEarthMap' else d for d in spec['ablation_datasets']] + ['Avg.']
            align = r'@{}L{0.27\linewidth}*{5}{C}@{}'
            note = ('Each row changes one factor relative to Full. Strict self-interaction allows each prompt to attend only to itself. '
                    'Avg.: arithmetic mean over all four dataset scores. --: not reported.')
        else:
            columns = [r'\shortstack{Text\\encoder}',r'\shortstack{Image\\encoder}'] + [r'\shortstack{OpenEarth\\Map}' if d=='OpenEarthMap' else d for d in spec['ablation_datasets']] + ['Avg.']
            align = r'@{}L{0.13\linewidth}L{0.13\linewidth}*{5}{C}@{}'
            note = 'Attention: attention-parameter tuning; Frozen: no encoder updates. Avg.: arithmetic mean over all four dataset scores. --: not reported.'
        outputs[filename] = table(caption,label,columns,body,align,False,note)

    body = []
    summary = (read_performance_summary(args.spec.parent / spec['efficiency_summary'])
               if spec.get('efficiency_summary') else None)
    if summary is not None and set(summary) != {r['row_id'] for r in spec['efficiency_rows']}:
        raise DataError('Performance summary variants differ from the selected efficiency rows')
    for row in spec['efficiency_rows']:
        variant = row['row_id']
        values = [(str(summary[variant][field]) if summary is not None else
                   measurement(spec.get('efficiency_selection',{}).get(variant,{}).get(field),native,
                               'cost_' + variant,field,missing))
                  for field in ['total_parameters_m','trainable_parameters_m','time_ms','fps','peak_memory_gb']]
        body.append([latex(row['name']).replace('×',r'$\times$')] + values)
    outputs['efficiency.tex'] = table(
        'Computational cost on LoveDA with seven prompts.', 'tab:efficiency',
        ['Method',r'\shortstack{Total\\(M)}',r'\shortstack{Trainable\\(M)}',
         r'\shortstack{Latency\\(ms)}','FPS',r'\shortstack{Peak\\memory\\(GB)}'],body,
        r'@{}L{0.32\linewidth}*{5}{C}@{}',False,
        r'M: million parameters. Trainable counts \texttt{requires\_grad} tensors. '
        'Latency: mean over 600 predictions with cached text features. '
        'FPS: predictions per second, computed from unrounded mean latency.')
    report = dict(draft=args.draft,literature_records=len(lit),native_records=len(native),
                  missing_cells=missing,protocol_locked=spec['protocol_locked'],
                  generated_tables=list(outputs), generated_figures=['loveda_per_class'],
                  efficiency_source=spec.get('efficiency_summary'),
                  selected_literature_ids=sorted({rid for row in spec['main_rows'] for rid in row.get('literature_record_ids',{}).values()}),
                  note='Ten planned training variants and one original SAM3 baseline; no synthetic scores.')
    required = {r['row_id'] for r in spec['main_rows'] if r['panel']=='native'}
    required |= {p['variant_id'] for p in spec['ablation_rows'] + spec['freeze_rows']}
    required |= {'cost_' + p['row_id'] for p in spec['efficiency_rows']}
    if not args.draft and (any(m['row'] in required for m in missing) or not spec['protocol_locked']):
        raise DataError('Formal mode: required results/protocol lock are incomplete; use --draft for placeholders')
    args.output.mkdir(parents=True,exist_ok=True)
    for name, content in outputs.items():
        (args.output/name).write_text('% Generated from paper/data; do not hand-edit numeric cells.\n' + content,encoding='utf-8')
    old_table = args.output / 'loveda_per_class.tex'
    if old_table.exists():
        old_table.unlink()
    if all(value is not None for row in chart_series for value in row['values']+[row['miou']]):
        plot_loveda(chart_series, spec['per_class_names'], args.output.parent / 'figures')
    if spec.get('radar'):
        plot_radar(spec, registry, lit, native, args.output.parent / 'figures')
        report['generated_figures'].append('benchmark_radar')
    (args.output/'build_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(f'Generated {len(outputs)} tables and the LoveDA chart; literature={len(lit)}, native={len(native)}, missing/blocked={len(missing)}; draft={args.draft}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--literature',type=Path,default=Path('paper/data/literature_results.csv'))
    ap.add_argument('--native',type=Path,default=Path('paper/generated/data/results_long.csv'))
    ap.add_argument('--spec',type=Path,default=Path('paper/data/table_spec.json'))
    ap.add_argument('--output',type=Path,default=Path('paper/tables'))
    ap.add_argument('--draft',action='store_true')
    args=ap.parse_args()
    try:build(args)
    except (DataError,ValueError,KeyError) as exc:ap.exit(2,f'Invalid/incomplete data: {exc}\n')
if __name__=='__main__':main()


