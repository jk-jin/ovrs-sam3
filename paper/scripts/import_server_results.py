#!/usr/bin/env python3
"""Import a server paper_final result archive and refresh explicit table selections."""
import argparse,csv,hashlib,json,shutil,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.experiment_results import scan_results,record_to_long_row,write_csv
PAPER=ROOT/'paper'
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);a=p.parse_args()
 target=PAPER/'data/native_results/paper_final'
 # Validate a staging copy before replacing only the previous imported result snapshot.
 import tempfile
 with tempfile.TemporaryDirectory() as tmp:
  stage=Path(tmp)
  with tarfile.open(a.archive) as t:
   for m in t.getmembers():
    q=Path(m.name)
    if m.isfile():
     assert len(q.parts)==6 and q.parts[0]=='paper_final' and q.parts[-2]=='results' and q.suffix=='.json'
     assert '..' not in q.parts and not q.is_absolute() and q.parts[1]!='semantic_presence'
     out=stage/q;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(t.extractfile(m).read())
  records,errors=scan_results([stage/'paper_final']);assert not errors,errors
  keys=set()
  for r in records:
   e=r['evaluation'];assert r['status']=='completed' and e['is_full'] and e['expected_samples']==e['evaluated_samples']
   key=(r['experiment']['variant_id'],e['protocol_id'],r['experiment']['seed']);assert key not in keys;keys.add(key)
  if target.exists():shutil.rmtree(target)
  shutil.copytree(stage/'paper_final',target)
 records,errors=scan_results([target]);assert not errors,errors
 rows=[record_to_long_row(r) for r in records];out=PAPER/'generated/data/results_long.csv';out.parent.mkdir(parents=True,exist_ok=True);write_csv(out,list(rows[0]),rows)
 specpath=PAPER/'data/table_spec.json';spec=json.loads(specpath.read_text())
 aliases=spec['dataset_aliases'];by_variant={}
 for r in records:
  e=r['evaluation'];v=r['experiment']['variant_id'];ds=aliases.get(e['dataset'].lower(),e['dataset'])
  if e['dataset']=='isaid':ds='iSAID-15-IgnBG' if len(e['class_names'])==15 else 'iSAID-16-BG'
  assert ds not in by_variant.setdefault(v,{}),(v,ds)
  by_variant[v][ds]=dict(eval_ids=[r['eval_id']],expected_seeds=[r['experiment']['seed']],checkpoint_sha256_by_seed={str(r['experiment']['seed']):r['checkpoint']['sha256']},eval_protocol_id=e['protocol_id'],eval_split=e['split'])
 spec['main_rows']=[r for r in spec['main_rows'] if r['row_id']!='semantic_presence']
 for row in spec['main_rows']:
  if row['panel']=='native':row['native_selection']=by_variant.get(row['variant_id'],{})
  if row['row_id']=='semantic_only':row['label']='SAM 3 Semantic-only (Baseline)'
 for layout in spec['comparison_tables']:
  layout['row_ids']=[v for v in layout['row_ids'] if v not in ('full','semantic_only','semantic_presence')]+['full','semantic_only']
  layout['note']=layout['note'].replace('The two original SAM 3 baselines use no adaptation data.','The final two rows show ReCA-SAM3 and its Semantic-only baseline; the baseline uses no adaptation data.')
  if 'final two rows' not in layout['note']:layout['note']+=' The final two rows show ReCA-SAM3 and its Semantic-only baseline.'
 spec['ablation_datasets']=['LoveDA', 'Potsdam', 'Vaihingen', 'OpenEarthMap']
 spec['ablation_native_selection']={v:{ds:by_variant.get(v,{}).get(ds) for ds in spec['ablation_datasets'] if ds in by_variant.get(v,{})} for v in sorted({r['variant_id'] for r in spec['ablation_rows']+spec['freeze_rows']})}
 spec['efficiency_rows']=[r for r in spec['efficiency_rows'] if r['row_id']!='semantic_presence']
 spec['comparison_protocol_policy']['cross_table_weights']='Full and the Semantic-only baseline each reuse one checkpoint per seed across both protocols.'
 spec['formatting']['ablation_summary']='Equal mean of LoveDA, Potsdam, Vaihingen and OpenEarthMap; within seed before seed aggregation'
 save(specpath,spec)
 entries=[]
 for r in records:
  f=Path(r['_source_path']);entries.append(dict(path=str(f.relative_to(PAPER)),remote_path='/root/autodl-tmp/ovrs_sam3/work_dirs/reca_sam3_paper/validation/'+str(f.relative_to(target.parent)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),eval_id=r['eval_id'],variant=r['experiment']['variant_id'],dataset=r['evaluation']['dataset'],samples=r['evaluation']['evaluated_samples']))
 save(target/'manifest.json',dict(records=entries,record_count=len(entries),source='server formal evaluation JSON'))
 save(PAPER/'data/native_results/import_audit.json',dict(record_count=len(entries),server_root='/root/autodl-tmp/ovrs_sam3/work_dirs/reca_sam3_paper/validation',all_complete=True,records=entries,efficiency='Not measured; remains --',literature='Existing cited reports retained'))
 print('Imported',len(records),'validated records; table selections refreshed.')
if __name__=='__main__':main()
