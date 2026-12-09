"""Same-camera choice contrasts. Input comes from collect_views.py."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def intervals(values):
    mean=values.mean()
    assert len(values)==6
    critical_t_df5=2.570581835636305
    half=critical_t_df5*values.std(ddof=1)/np.sqrt(len(values))
    return [float(x) for x in (mean,mean-half,mean+half)]

def summarize(y,flags,groups):
    # y: windows x runs x objects x cameras, already in percent of choices.
    numerator=0.
    denominator=0.
    for group in groups:
        g=flags[group]
        f=g.mean(axis=0)
        numerator+=((g-f)*y[:,:,group,:]).sum(axis=(-2,-1))
        denominator+=(len(group)*f*(1-f)).sum()
    return numerator/denominator

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--counts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    histories=[]
    for path in sorted(args.counts.glob('counts_seed*.npz')):
        with np.load(path) as a:
            if histories:
                for name in ('cue','category','object_id'):np.testing.assert_array_equal(ref[name],a[name])
            else:ref={name:a[name].copy() for name in ('cue','category','object_id')}
            histories.append(a['counts'])
    seeds=[0,1,2,3,4,8]
    assert [p.stem for p in sorted(args.counts.glob('counts_seed*.npz'))]==[f'counts_seed{i}' for i in seeds]
    cnt=np.stack(histories);g=ref['cue'];cat=ref['category'];objects=np.arange(len(cat))
    np.testing.assert_array_equal(cnt.sum(axis=-1),np.full((6,100,160),570))
    windows=[(1,20),(81,100)]
    raw=np.stack([cnt[:,l-1:h].sum(axis=1) for l,h in windows])
    y=raw/11400*100
    n=g.sum(axis=0);sel=(n>0)&(n<len(g))
    q=((y*g).sum(axis=2)[:,:,sel]/n[sel])
    v=((y*(~g)).sum(axis=2)[:,:,sel]/(len(g)-n[sel]))
    diff=(q-v).mean(axis=-1)
    cats=[objects[cat==k] for k in np.unique(cat)];assert all(len(a)==5 for a in cats)
    pooled=summarize(y,g,[objects]);within=summarize(y,g,cats)
    out.mkdir(parents=True,exist_ok=True)
    rows=[];summaries={}
    for method,values in [('equal-angle',diff),('overlap-weighted angle',pooled),('overlap-weighted angle and category',within)]:
        summaries[method]={}
        for window,vec in [('early',values[0]),('late',values[1]),('late_minus_early',values[1]-values[0])]:
            summaries[method][window]=intervals(vec)
            rows.extend((method,window,s,float(z)) for s,z in zip(seeds,vec))
    pd.DataFrame(rows,columns=['method','period','seed','difference_percentage_points']).to_csv(out/'run_contrasts.csv',index=False)
    table=[]
    for w,(lo,hi) in enumerate(windows):
        ix=pd.MultiIndex.from_product([seeds,objects,range(114)],names=['seed','object_index','camera']).to_frame(index=False)
        ix['class_idx']=cat[ix.object_index];ix['object_id']=ref['object_id'][ix.object_index]
        ix['all_three']=g[ix.object_index,ix.camera];ix['choices_of_camera']=raw[w].reshape(-1)
        ix['all_choices']=11400;ix['first_epoch']=lo;ix['last_epoch']=hi
        table.append(ix.drop(columns='object_index'))
    pd.concat(table).to_csv(out/'object_camera_counts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    per_cam=pd.DataFrame({'camera':np.flatnonzero(sel),'objects_with_all_three':n[sel]})
    for i,k in enumerate(['early','late']):
        per_cam[k+'_cue_share_pct']=q[i].mean(axis=0)
        per_cam[k+'_other_share_pct']=v[i].mean(axis=0)
    per_cam.to_csv(out/'angle_means.csv',index=False)
    # Crossed, paired bootstrap for the overlap-weighted estimate. Use batches
    # of object and run multiplicities to retain their joint window structure.
    rng=np.random.default_rng(20261207)
    def bootstrap_values(mult,runweights,strata):
        numerator=np.zeros((len(mult),2,6))
        denominator=np.zeros(len(mult))
        for group in strata:
            weights=mult[:,group]
            flags=g[group]
            proportions=(weights@flags.astype(float))/len(group)
            denominator+=(len(group)*proportions*(1-proportions)).sum(axis=1)
            for window,values in enumerate(y):
                cells=values[:,group,:]
                total=weights@(cells*flags).sum(axis=2).T
                camera_sums=(weights@cells).transpose(1,0,2)
                numerator[:,window,:]+=total-np.einsum('bc,brc->br',proportions,camera_sums)
        means=(numerator*runweights[:,None,:]).sum(axis=2)/denominator[:,None]
        return np.column_stack([means,means[:,1]-means[:,0]])
    boots=[[],[]]
    for batch in range(100):
        mult=np.zeros((100,160))
        for group in cats:
            mult[:,group]=rng.multinomial(len(group),np.ones(len(group))/len(group),size=100)
        runweights=rng.multinomial(6,np.ones(6)/6,size=100)/6
        for idx,strata in enumerate([[objects],cats]):
            boots[idx].append(bootstrap_values(mult,runweights,strata))
    cis=[np.quantile(np.vstack(v),[.025,.975],axis=0).T.tolist() for v in boots]
    receipt=dict(seeds=seeds,window_epochs=windows,cameras_with_both=int(sel.sum()),cameras_without_both=np.flatnonzero(~sel).tolist(),eligible_objects=160,
                 grouped_selection_share_pct={'cue':q.mean(axis=(1,2)).tolist(),'other':v.mean(axis=(1,2)).tolist()},
                 estimates=summaries,paired_crossed_bootstrap_overlap_95=cis[0],paired_crossed_bootstrap_category_overlap_95=cis[1],n_boot=10000)
    (out/'results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
