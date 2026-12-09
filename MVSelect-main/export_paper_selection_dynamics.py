#!/usr/bin/env python3
"""CPU-only export of existing selected images. No training or model inference.

Measures empirical camera frequencies across test contexts, NOT policy entropy.
Rejects incomplete files before reporting any of their epochs as valid.
"""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,mmap,re,tarfile,os,tempfile
from contextlib import contextmanager
import numpy as np

METRICS=['ellipse_aspect_ratio','bilateral_symmetry','edge_entropy']
TYPES=['expanded','expanded-like','foreshortened','foreshortened-like','remainder']

def distribution_metrics(counts,eligible,previous=None):
    counts=np.asarray(counts,dtype=float);eligible=np.asarray(eligible,dtype=bool)
    if (counts[~eligible]>0).any():raise ValueError('Selected camera outside the eligible pool')
    if counts.sum()==0:return dict(entropy_nats=None,entropy_normalized=None,effective_cameras=None,tv_previous=None,js_previous_bits=None)
    p=counts/counts.sum();nz=p>0;h=float(-(p[nz]*np.log(p[nz])).sum());k=int(eligible.sum())
    out=dict(entropy_nats=h,entropy_normalized=h/np.log(k) if k>1 else 0.,effective_cameras=float(np.exp(h)),tv_previous=None,js_previous_bits=None)
    if previous is not None and np.sum(previous)>0:
        q=np.asarray(previous,dtype=float)/np.sum(previous);m=(p+q)/2
        def kl(a):
            nz=a>0;return float((a[nz]*np.log2(a[nz]/m[nz])).sum())
        out.update(tv_previous=float(np.abs(p-q).sum()/2),js_previous_bits=(kl(p)+kl(q))/2)
    return out

def epoch_blocks(path,expected_epochs):
    """Read one pretty-printed top-level epoch at a time, with bounded RAM."""
    with Path(path).open('rb') as fh,mmap.mmap(fh.fileno(),0,access=mmap.ACCESS_READ) as mm:
        matches=list(re.finditer(rb'(?m)^    "([0-9]+)":\s*\{',mm))
        epochs=[int(m.group(1)) for m in matches]
        if epochs!=list(expected_epochs):raise ValueError(f'Expected complete epochs {list(expected_epochs)[0]}–{list(expected_epochs)[-1]}; found {epochs[:3]} ... {epochs[-3:]}')
        if not bytes(mm[-1024:]).rstrip().endswith(b'}'):raise ValueError('Truncated JSON: missing final closing brace')
        for i,m in enumerate(matches):
            start=mm.find(b'{',m.start(),m.end());end=matches[i+1].start() if i+1<len(matches) else mm.rfind(b'}')
            blob=bytes(mm[start:end]).rstrip()
            if i+1<len(matches):
                if not blob.endswith(b','):raise ValueError('Missing epoch separator')
                blob=blob[:-1].rstrip()
            yield int(m.group(1)),json.loads(blob)

def load_bank(path):
    with gzip.open(path,'rt',newline='') as f:rows=list(csv.DictReader(f))
    objects={}
    for r in rows:objects.setdefault((int(r['class_idx']),r['instance_id']),[]).append(r)
    keys=sorted(objects);lookup={};arrays=[];types=[];planar=[]
    for oi,k in enumerate(keys):
        rr=sorted(objects[k],key=lambda x:int(x['view_index']))
        if [int(r['view_index']) for r in rr]!=list(range(1,115)):raise ValueError(f'Incomplete candidate bank for {k}')
        for ci,r in enumerate(rr):lookup[(k[0],r['filename'])]=(oi,ci,r['view_type'])
        arrays.append([[float(r[m]) for m in METRICS] for r in rr]);types.append([r['view_type'] for r in rr]);planar.append([int(r['planar_flag']) for r in rr])
    if len(keys)!=160:raise ValueError(f'Expected 160 test objects; got {len(keys)}')
    return keys,lookup,np.asarray(arrays),np.asarray(types),np.asarray(planar)

def analyze_file(path,job,bank,epochs=range(1,101)):
    keys,lookup,features,types,planar=bank
    eligible=np.ones(types.shape,dtype=bool) if job['condition']=='free' else types=='remainder'
    previous=None;out=[]
    for epoch,record in epoch_blocks(path,epochs):
        count=np.zeros(types.shape,dtype=np.int32)
        if set(map(int,record))!=set(range(32)):raise ValueError(f'Epoch {epoch}: incomplete categories')
        for cat,typed in record.items():
            if set(x.lower() for x in typed)!=set(TYPES):raise ValueError('Unexpected type keys')
            for typ,names in typed.items():
                for name in names:
                    basename=Path(name).name;key=(int(cat),basename)
                    if key not in lookup:raise ValueError(f'Image absent from verified test bank: {key}')
                    oi,ci,label=lookup[key]
                    if label!=typ.lower():raise ValueError(f'View-type mismatch: {basename}')
                    count[oi,ci]+=1
        if not np.all(count.sum(1)==570):raise ValueError(f'Epoch {epoch}: expected 570 selections for every object, got range {count.sum(1).min()}–{count.sum(1).max()}')
        for oi,(cat,obj) in enumerate(keys):
            for pool in ['eligible','remainder_subset']:
                mask=eligible[oi] if pool=='eligible' else types[oi]=='remainder'
                cc=count[oi].copy();prev=previous[oi].copy() if previous is not None else None
                if pool=='remainder_subset':
                    cc[~mask]=0
                    if prev is not None:prev[~mask]=0
                stat=distribution_metrics(cc,mask,prev)
                row=dict(condition=job['condition'],run=job['run'],epoch=epoch,class_idx=cat,object_id=obj,pool=pool,n_selected=int(cc.sum()),eligible_cameras=int(mask.sum()),planar_share=float((cc*planar[oi]).sum()/cc.sum()) if cc.sum() else None,**stat)
                row['expanded_family_share']=float(cc[np.isin(types[oi],['expanded','expanded-like'])].sum()/cc.sum()) if cc.sum() else None
                row['candidate_planar_share']=float(planar[oi,mask].mean())
                row['candidate_expanded_family_share']=float(np.isin(types[oi,mask],['expanded','expanded-like']).mean())
                for j,metric in enumerate(METRICS):
                    row['selected_'+metric]=float((cc*features[oi,:,j]).sum()/cc.sum()) if cc.sum() else None
                    row['candidate_'+metric]=float(features[oi,mask,j].mean())
                out.append(row)
        previous=count
    if len(out)!=len(keys)*len(epochs)*2:raise ValueError('Incomplete final row count')
    return out

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def locate_selection(expected, search_roots):
    """Find an exact historical filename; reject ambiguous nonidentical copies."""
    expected=Path(expected)
    if expected.is_file():return expected
    names={expected.name,expected.name+'.gz'}
    found=set()
    for root in search_roots:
        root=Path(root)
        if not root.is_dir():continue
        for base,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in {'.git','__pycache__','node_modules','.venv','logits','figures','images','rendered_image_samples','source','paper_update_backups'}]
            for name in names.intersection(files):found.add((Path(base)/name).resolve())
    if not found:raise FileNotFoundError('No exact filename match in '+str([str(p) for p in search_roots])+': '+expected.name)
    found=sorted(found)
    if len(found)>1:
        digests={sha(p) for p in found}
        if len(digests)>1:raise ValueError('Different copies match; use --selection-root with the intended file: '+str([str(p) for p in found]))
    return found[0]

@contextmanager
def readable_selection(path):
    if path.suffix!='.gz':
        yield path
        return
    # Stream compressed input to disk, never hold the complete JSON in RAM.
    import shutil
    with tempfile.TemporaryDirectory(prefix='paper_selection_') as tmp:
        target=Path(tmp)/'selection.json'
        with gzip.open(path,'rb') as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
        yield target

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection-root',type=Path,default=Path('meta_logs'))
    p.add_argument('--registry',type=Path,default=here/'paper_selection_dynamics_registry.json')
    p.add_argument('--descriptor-bank',type=Path,default=here/'paper_selection_descriptor_bank.csv.gz')
    p.add_argument('--conditions',nargs='+',choices=['free','remainder'],default=['free','remainder'])
    p.add_argument('--search-root',type=Path,nargs='+',default=[Path('meta_logs'),Path('logs'),Path('compare')],help='Additional folders searched for exact historical filenames, including nested run folders.')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Use a new output folder; existing exports are never overwritten.')
    jobs=[j for j in json.loads(a.registry.read_text())['jobs'] if j['condition'] in a.conditions]
    if not jobs or len({(j['condition'],j['run']) for j in jobs})!=len(jobs):p.error('Registry must provide distinct runs for the requested conditions.')
    bank=load_bank(a.descriptor_bank);a.output.mkdir(parents=True);rows=[];receipt=[]
    for job in jobs:
        path=a.selection_root/job['relative_path'];rec={**job,'path':str(path),'status':'missing'}
        try:
            path=locate_selection(path,[a.selection_root]+a.search_root)
            rec['resolved_path']=str(path.resolve())
            rec['bytes']=path.stat().st_size
            with readable_selection(path) as readable:result=analyze_file(readable,job,bank)
            rec.update(status='complete',sha256=sha(path),objects=160,epochs=100,selections_per_epoch=91200)
            rows.extend(result);print(f"Verified {job['condition']} / {job['run']}",flush=True)
        except (OSError,ValueError,KeyError,json.JSONDecodeError) as e:
            rec.update(status='invalid_or_missing',error=str(e));print(f"Unavailable {path}: {e}",flush=True)
        receipt.append(rec)
    if rows:
        with gzip.open(a.output/'object_epoch_dynamics.csv.gz','wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        summaries=[];groups={}
        for row in rows:groups.setdefault((row['condition'],row['run'],row['epoch'],row['pool']),[]).append(row)
        ms=['n_selected','eligible_cameras','planar_share','expanded_family_share','candidate_planar_share','candidate_expanded_family_share','entropy_nats','entropy_normalized','effective_cameras','tv_previous','js_previous_bits']+['selected_'+m for m in METRICS]+['candidate_'+m for m in METRICS]
        for k,rr in sorted(groups.items()):
            row=dict(zip(['condition','run','epoch','pool'],k));row['n_objects']=len(rr)
            for m in ms:
                v=[r[m] for r in rr if r[m] is not None];row[m]=float(np.mean(v)) if v else None;row[m+'_n_objects']=len(v)
            summaries.append(row)
        with (a.output/'run_epoch_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    report=dict(completed=all(r['status']=='complete' for r in receipt),new_training=False,new_inference=False,analysis_unit='run; within-run equal weighting of 160 test objects',empirical_frequencies_not_policy_entropy=True,normalization='H/log(number of eligible cameras); effective count exp(H); TV and Jensen–Shannon compare adjacent epochs; conditional remainder summaries omit objects with zero selections and report their count.',script_sha256=sha(__file__),descriptor_bank_sha256=sha(a.descriptor_bank),registry_sha256=sha(a.registry),runs=receipt)
    (a.output/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    with tarfile.open(a.output/'results_to_return.tar.gz','w:gz') as t:
        for f in a.output.iterdir():
            if f.name!='results_to_return.tar.gz':t.add(f,arcname=f.name)
    print('Return '+str(a.output/'results_to_return.tar.gz'),flush=True)
    if not report['completed']:raise SystemExit(2)

if __name__=='__main__':main()
