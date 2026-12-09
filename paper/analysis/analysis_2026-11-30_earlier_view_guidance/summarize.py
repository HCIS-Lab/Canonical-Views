"""Summarize paired sequence exchanges and bootstrap runs and objects."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evaluate_guidance import ARMS, OUTCOMES, SCENES, digest

BOOT_SEED=20261130
LABELS=('first_early','first_late','third_early','third_late','early_pair_late_model',
        'late_pair_early_model','uniform_early','uniform_late')


def compare_scenes(data,trails,pairs,preferred,pos):
    # Higher utility means more correct-category probability, lower cross-entropy, or a correct answer.
    utility=data*np.array([1.,-1.,1.])
    s=dict(zip(SCENES,np.moveaxis(utility,2,0)))
    er=s['E_tailE']-s['E_tailO']
    or_=s['O_tailE']-s['O_tailO']
    terminal=s['E_tailE']-s['O_tailO']
    guide=(er+or_)/2
    early_effect=((s['E_tailE']-s['O_tailE'])+(s['E_tailO']-s['O_tailO']))/2
    assert np.allclose(guide+early_effect,terminal,atol=1e-12,rtol=0.)
    blind_E=s['E_tailE']-s['E_blind'];blind_O=s['O_tailO']-s['O_blind']
    measures=dict(guidance=guide,when_earlier_view_expanded=er,when_earlier_view_other=or_,
                  mean_matched_vs_exchanged=(er-or_)/2,
                  common_prefix_only=s['prefix_tailE']-s['prefix_tailO'],
                  condition_vs_blind_expanded=blind_E,condition_vs_blind_other=blind_O,
                  condition_vs_blind_difference=blind_E-blind_O,immediate_E_minus_O=s['early_E']-s['early_O'],
                  terminal_early_image_component=early_effect,terminal_E_minus_O=terminal,
                  native_terminal_E_minus_O=s['E_native']-s['O_native'],
                  native_subsequent_gain_difference=(s['E_native']-s['early_E'])-(s['O_native']-s['early_O']),
                  expanded_later_gain=s['E_tailE']-s['early_E'],other_later_gain=s['O_tailO']-s['early_O'])
    metrics={f'{key}_{name}':x[:,:,k].mean(axis=1) for key,x in measures.items() for k,name in enumerate(OUTCOMES)}
    tailE,tailO,_,natE,natO=np.moveaxis(trails[:,:,:,:5-pos],2,0)
    metrics.update(next_camera_differs=(tailE[:,:,0]!=tailO[:,:,0]).mean(axis=1),
                   later_set_differs=np.any(np.sort(tailE,axis=2)!=np.sort(tailO,axis=2),axis=2).mean(axis=1),
                   native_E_visits_O=np.any(natE==pairs[:,:,1,None],axis=2).mean(axis=1),
                   native_O_visits_E=np.any(natO==pairs[:,:,0,None],axis=2).mean(axis=1),
                   native_choice_expanded=preferred.mean(axis=1))
    return metrics


def summarize(root):
    records=[];arrays=[]
    for seed in range(5):
        path=root/'results'/f'run{seed}.npz'
        assert digest(path.read_bytes())==json.loads((path.parent/f'validation{seed}.json').read_text())['output_sha256']
        with np.load(path) as z:
            if seed==0:ids=z['object_ids'];cats=z['categories']
            assert z['object_ids'].tolist()==list(ids) and np.array_equal(cats,z['categories'])
            assert z['arms'].tolist()==[list(a) for a in ARMS] and z['scenes'].tolist()==list(SCENES)
            data,tails,pairs,pref=[z[k] for k in ('scores','tails','pairs','natural_expanded')]
        runs=[]
        for k,(pos,ep,src) in enumerate(ARMS):
            metrics=compare_scenes(data[:,k],tails[:,k],pairs[:,k],pref[:,k],pos)
            names=list(metrics)
            runs.append(np.stack(list(metrics.values()),axis=1))
            for m,val in metrics.items():
                records.extend((seed,int(cats[i]),ids[i],LABELS[k],m,v) for i,v in enumerate(val))
        arrays.append(np.stack(runs,axis=1))
    a=np.stack(arrays)
    assert a.shape[:3]==(5,160,8) and np.isfinite(a).all()
    labels=list(LABELS)
    for label,i,j in [('first_late_minus_early',1,0),('third_late_minus_early',3,2),
                      ('fixed_early_pair_change',4,0),('fixed_late_pair_change',1,5),
                      ('uniform_pair_change',7,6)]:
        a=np.concatenate((a,(a[:,:,i]-a[:,:,j])[:,:,None,:]),axis=2)
        labels.append(label)
    B=20000
    rng=np.random.default_rng(BOOT_SEED)
    rw=rng.multinomial(5,[.2]*5,size=B)/5
    ow=np.zeros((B,160))
    for c in range(32):
        ix=cats==c;assert ix.sum()==5
        ow[:,ix]=rng.multinomial(5,[.2]*5,size=B)/160
    cells=a.reshape(800,-1);sample=[]
    for start in range(0,B,500):
        w=(rw[start:start+500,:,None]*ow[start:start+500,None,:]).reshape(-1,800)
        sample.append(w@cells)
    intervals=np.quantile(np.concatenate(sample,axis=0),[.025,.975],axis=0).reshape(2,len(labels),len(names))
    means=a.mean(axis=1)
    res=[];runres=[]
    for j,label in enumerate(labels):
        for k,m in enumerate(names):
            res.append([label,m,means[:,j,k].mean(),*intervals[:,j,k]])
            runres.extend([i,label,m,v] for i,v in enumerate(means[:,j,k]))
    pd.DataFrame(res,columns=['comparison','metric','estimate','lower95','upper95']).to_csv(root/'estimates.csv',index=False)
    pd.DataFrame(runres,columns=['seed','comparison','metric','estimate']).to_csv(root/'run_estimates.csv',index=False)
    pd.DataFrame(records,columns=['seed','class_idx','object_id','arm','metric','value']).to_csv(root/'object_estimates.csv.gz',index=False)
    tab=pd.DataFrame(res,columns=['comparison','metric','estimate','lower95','upper95'])
    print(tab[tab.metric.isin(['guidance_loss','guidance_probability'])].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path)
    summarize(parser.parse_args().out)
