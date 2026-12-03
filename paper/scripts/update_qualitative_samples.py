#!/usr/bin/env python3
"""Replace the selected UAVid/VDD panels and retain nine qualitative columns."""
import argparse,base64,hashlib,io,json,tarfile,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
FIG=ROOT/'paper/figures'
SELECTED={'uavid':'000_seq21_000100_0_1080_0_1280','vdd':'034_DJI_10529'}
REMOVE='SAM 3 Semantic × Presence'
FILES={'Input':'original.png','Ground truth':'gt_overlay.png','Pi-Seg':'piseg_overlay.png','RSKT-Seg':'rskt_overlay.png','SegEarth-OV':'segearth_ov_overlay.png','SegEarth-OV3':'segearth_ov3_overlay.png','ROSE-SAM3':'rose_sam3_overlay.png','SAM 3 Semantic-only':'semantic_only_overlay.png','ReCA-SAM3 (Ours)':'full_overlay.png'}
def sha(data):return hashlib.sha256(data).hexdigest()
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);args=p.parse_args()
 source=FIG/'src/qualitative_comparison.drawio';tree=ET.parse(source);model=tree.find('.//mxGraphModel');root=model.find('root');cells={c.get('id'):c for c in root.findall('mxCell')}
 bp=FIG/'assets/qualitative/figure_bindings.json';bindings=json.loads(bp.read_text());mp=FIG/'assets/qualitative/manifest.json';manifest=json.loads(mp.read_text())
 with tarfile.open(args.archive) as archive:
  def read(ds,fn):return archive.extractfile(f'{ds}/{SELECTED[ds]}/{fn}').read()
  for binding in bindings['bindings']:
   cell=cells[binding['embedded_cell_id']]
   if binding['column']==REMOVE:
    root.remove(cell);continue
   if binding['dataset'] in SELECTED:
    ds=binding['dataset'];filename=FILES[binding['column']];raw=read(ds,filename)
    with Image.open(io.BytesIO(raw)) as im:
     im=im.convert('RGB');im.thumbnail((512,512),Image.Resampling.LANCZOS);buf=io.BytesIO();im.save(buf,format='PNG');embedded=buf.getvalue()
    style=cell.get('style');start=style.index('image=data:image/png,');end=style.find(';',start)
    replacement='image=data:image/png,'+base64.b64encode(embedded).decode()
    cell.set('style',style[:start]+replacement+(style[end:] if end>=0 else ''))
    binding.update(sample=SELECTED[ds],sha256=sha(raw),original_asset_path=f'paper/figures/assets/qualitative/{ds}/{SELECTED[ds]}/{filename}',remote_source=f"{manifest['remote_root']}/{ds}/{SELECTED[ds]}/{filename}",embedded_png_sha256=sha(embedded))
  for sample in manifest['samples']:
   sample['model_records'].pop('semantic_presence',None)
   sample['source_files']=[f for f in sample['source_files'] if 'semantic_presence' not in f['path']]
   ds=sample['dataset']
   if ds not in SELECTED:continue
   sample['sample']=SELECTED[ds];sample['source_split']='test';sample['source_files']=[];sample['model_records']={}
   with Image.open(io.BytesIO(read(ds,'original.png'))) as im:sample['size_wh']=list(im.size)
   for column,filename in FILES.items():
    raw=read(ds,filename);sample['source_files'].append(dict(path=f'{ds}/{SELECTED[ds]}/{filename}',bytes=len(raw),sha256=sha(raw)))
    if column=='Input':continue
    key=filename.removesuffix('_overlay.png');status=json.loads(read(ds,key+'_status.json'));assert status['status']=='PASS'
    info=status.get('metadata',{});sample['model_records'][key]=dict(status='PASS',signature=status.get('signature'),checkpoint=info.get('checkpoint'),config=info.get('config'),alpha=info.get('alpha'),spec_sha256=info.get('spec_sha256'))
 # Remove column header and shift the final column left, preserving square cells.
 header=cells.get('10')
 if header is not None and header in list(root):root.remove(header)
 for cell in root.findall('mxCell'):
  g=cell.find('mxGeometry')
  if g is not None and float(g.get('x','0'))>=1758:g.set('x',str(float(g.get('x'))-188).removesuffix('.0'))
 model.set('pageWidth','1758')
 bindings['columns']=[c for c in bindings['columns'] if c!=REMOVE];bindings['bindings']=[b for b in bindings['bindings'] if b['column']!=REMOVE]
 assert len(bindings['columns'])==9 and len(bindings['bindings'])==72
 assert len([c for c in root.findall('mxCell') if 'shape=image;' in c.get('style','')])==72
 bindings['embedded_preprocessing']='New UAVid/VDD source panels downsampled to maximum 512 pixels per side for embedding; all display cells stretched to 180x180 without cropping.'
 manifest['storage']='72 figure images embedded in qualitative_comparison.drawio; source_files retain original server paths and SHA256. Standalone images are not retained.'
 tree.write(source,encoding='utf-8',xml_declaration=True);save(bp,bindings);save(mp,manifest)
 print('Updated two rows; 8 rows x 9 columns; 72 self-contained image cells.')
if __name__=='__main__':main()
