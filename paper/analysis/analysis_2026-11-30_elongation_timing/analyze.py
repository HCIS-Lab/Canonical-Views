"""Describe elongation trajectories from archived selections. No model execution."""
import argparse, gzip, hashlib, json
from collections import Counter
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import numpy as np
import pandas as pd

METRICS = ['ellipse_aspect_ratio','bilateral_symmetry','edge_entropy']
TYPES = ['expanded','expanded-like','foreshortened','foreshortened-like','remainder']
KEY = ['class_idx','object_id']
FAMILIES = ['expanded','foreshortened','remainder']
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
ARCHIVE = ARCHIVE_ROOT / 'audit_2026-09-23_recovery/raw/primary10'
BANK = ARCHIVE_ROOT / 'audit_2026-09-22_selection_scope/code/paper_selection_descriptor_bank.csv.gz'

def read_counts(file,receipt,bank):
    # The original archives are pretty-printed, one quoted filename per line.
    # Count filenames by epoch. Validate each epoch against its original export.
    lookup={name:ix for ix,name in enumerate(bank.filename)}
    assert len(lookup)==len(bank)
    counts=None
    digest=hashlib.sha256()
    with gzip.open(file,'rb') if file.suffix=='.gz' else file.open('rb') as f:
        for line in f:
            digest.update(line)
            if line.startswith(b'    "') and line.rstrip().endswith(b'{'):
                if counts is not None:yield epoch, counts
                epoch=int(line.split(b'"')[1]);counts=Counter()
            elif b'.png"' in line:
                name=line.strip().strip(b',').strip(b'"').decode()
                counts[lookup[name]]+=1
        if counts is not None:yield epoch,counts
    assert digest.hexdigest()==receipt['sha256'],file

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw-root',type=Path,help='Optional parent of compare/ containing original histories.')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();out=args.output;out.mkdir(exist_ok=True,parents=True)
    bank=pd.read_csv(BANK).rename(columns={'instance_id':'object_id'})
    bank['family']=bank.view_type.str.removesuffix('-like')
    assert len(bank)==18240 and bank.filename.is_unique
    means=bank.groupby(KEY+['family'])[METRICS].mean().unstack()
    x=pd.read_csv(ARCHIVE/'object_epoch_dynamics.csv.gz');ids=['run','epoch']+KEY
    entries=x[x.pool=='eligible'].set_index(ids).sort_index()
    rem=x[x.pool=='remainder_subset'].set_index(ids).sort_index()
    assert rem.index.equals(entries.index) and len(entries)==160000 and entries.index.is_unique
    assert (entries.n_selected==570).all()
    shares=pd.DataFrame({'expanded':entries.expanded_family_share,'remainder':rem.n_selected/entries.n_selected})
    shares['foreshortened']=1-shares.sum(axis=1)
    assert shares.min().min()>-1e-12
    pieces=[]
    for metric in METRICS:
        z=pd.DataFrame({'observed':entries['selected_'+metric]}).reset_index()
        for fam in FAMILIES:
            match=means[(metric,fam)].reindex(pd.MultiIndex.from_frame(z[KEY]))
            assert match.notna().all()
            z[fam]=match.to_numpy()*shares[fam].to_numpy()
        z['mix']=z[FAMILIES].sum(axis=1);z['within']=z.observed-z.mix
        z['metric']=metric;pieces.append(z)
    result=pd.concat(pieces).groupby(['run','epoch','metric'],as_index=False)[['observed','mix','within']+FAMILIES].mean()
    result.to_csv(out/'ten_run_trajectories.csv',index=False)
    # Check all ten measured Fig. 3 trajectories independently.
    official=pd.read_excel(Path(__file__).resolve().parents[2]/'source_data/Source_Data_Figure_3.xlsx')
    for metric in METRICS:
        left=result[result.metric==metric].set_index(['run','epoch']).observed.sort_index()
        right=official.set_index(['run','epoch'])['selected_'+metric].sort_index()
        pd.testing.assert_index_equal(left.index,right.index)
        np.testing.assert_allclose(left,right,rtol=0,atol=1e-10)
    if args.raw_root:
        records=json.load((ARCHIVE/'receipt.json').open())['runs'];assert len(records)==10
        types=bank.view_type.to_numpy()
        obj_id=pd.MultiIndex.from_frame(bank[KEY]).factorize(sort=True)[0]
        type_id=pd.Categorical(types,categories=TYPES).codes
        expect=bank.groupby(KEY+['view_type'])[METRICS].transform('mean').to_numpy()
        data=bank[METRICS].to_numpy();summary=[]
        for rec in records:
            p=args.raw_root/rec['relative_path'];p=p if p.is_file() else Path(str(p)+'.gz')
            if not p.exists():continue
            epochs=[]
            for ep,c in read_counts(p,rec,bank):
                epochs.append(ep);n=np.zeros(len(bank),dtype=int)
                n[list(c)]=list(c.values());np.testing.assert_array_equal(np.bincount(obj_id,weights=n),np.full(160,570))
                obs=(n@data)/n.sum();mix=(n@expect)/n.sum()
                for j,metric in enumerate(METRICS):
                    typeparts=np.bincount(type_id,weights=n*expect[:,j],minlength=5)/n.sum()
                    summary.append([rec['run'],ep,metric,obs[j],mix[j],obs[j]-mix[j],*typeparts])
            assert epochs==list(range(1,101))
        fine=pd.DataFrame(summary,columns=['run','epoch','metric','observed','mix','within']+TYPES)
        base=result.set_index(['run','epoch','metric']).sort_index()
        finer=fine.set_index(['run','epoch','metric']).sort_index()
        np.testing.assert_allclose(finer.observed,base.loc[finer.index].observed,rtol=0,atol=1e-10)
        fine.to_csv(out/'five_type_sensitivity.csv',index=False)
    for f in ('ten_run_trajectories','five_type_sensitivity'):
        path=out/(f+'.csv')
        if not path.exists():continue
        data=pd.read_csv(path);data=data[data.metric==METRICS[0]]
        indices=['observed','mix','within'];periods=[(1,1),(1,20),(21,40),(41,60),(61,80),(81,100),(100,100)]
        blocks=[]
        for lo,hi in periods:
            stats=data[data.epoch.between(lo,hi)].groupby('run')[indices].mean()
            stats['window']=f'{lo}:{hi}';blocks.append(stats.reset_index())
        outp=pd.concat(blocks);outp.to_csv(out/(f+'_windows.csv'),index=False)
        print(f,outp.groupby('window',sort=False)[indices].mean().round(4).to_string())
        pivot=outp.pivot(index='run',columns='window',values=indices)
        for end in ('81:100','100:100'):
            delta=pivot.xs(end,level=1,axis=1)-pivot.xs('21:40',level=1,axis=1)
            print(end,delta.mean().round(4).to_dict(),'positive', (delta>0).sum().to_dict())
if __name__=='__main__':main()
