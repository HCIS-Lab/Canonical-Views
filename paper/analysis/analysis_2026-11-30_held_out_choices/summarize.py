"""Aggregate the held-out comparison and resample runs and held-out objects jointly."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import ARMS, EPOCHS, NAMES


def summarize(root):
    results = root/'results'
    runs = []
    for seed in range(5):
        with np.load(results/f'run{seed}.npz') as z:
            if seed == 0:
                ids, cats = z['object_ids'], z['categories']
            assert np.array_equal(z['object_ids'],ids) and np.array_equal(z['categories'],cats)
            assert z['columns'].tolist()==list(NAMES) and z['arms'].tolist()==[list(a) for a in ARMS]
            runs.append(z['data'])
    data = np.stack(runs)
    assert data.shape==(5,160,6,114,len(NAMES)) and np.isfinite(data).all()
    rng=np.random.default_rng(20261130)
    B=20000
    run_weights=rng.multinomial(5,np.full(5,0.2),size=B)/5
    object_weights=np.zeros((B,len(ids)))
    for cl in np.unique(cats):
        idx=np.flatnonzero(cats==cl);assert len(idx)==5
        object_weights[:,idx]=rng.multinomial(5,np.full(5,0.2),size=B)
    def calc(matrix,weight):
        # matrix, weight are run x object sums normalized by the number of starting cameras.
        # For a conditional comparison, reweight objects and renormalize within each eligible run.
        denom=object_weights@weight.T
        assert (denom>0).all()
        byrun=matrix.sum(1)/weight.sum(1)
        draws=((object_weights@matrix.T/denom)*run_weights).sum(axis=1)
        return byrun,draws
    estimates=[];dist={};run_table=[];cell_table=[]
    def record(stage,name,byrun,draws):
        ci=np.quantile(draws,[.025,.975])
        estimates.append(dict(comparison=stage,outcome=name,estimate=byrun.mean(),lower95=ci[0],upper95=ci[1]))
        run_table.extend(dict(comparison=stage,outcome=name,run=k,estimate=v) for k,v in enumerate(byrun))
        dist[stage,name]=(byrun,draws)
    for j,(policy,rec) in enumerate(ARMS):
        cell=f'p{policy}_r{rec}'
        a=data[:,:,j]
        metrics={name:a[:,:,:,i] for i,name in enumerate(NAMES)}
        named={}
        eligible=metrics['chosen_expanded']
        ones=np.ones_like(eligible)
        for k in ('loss_reduction','probability_gain','accuracy_gain'):
            ef=metrics['expanded_'+k];ot=metrics['other_'+k];ch=metrics['chosen_'+k]
            named[k]=(ef-ot,ones)
            named['expanded_'+k]=(ef,ones)
            named['other_'+k]=(ot,ones)
            named['chosen_expanded_vs_other_'+k]=(ch-ot,eligible)
        for name in ['before_probability','before_loss','before_correct','expanded_count','chosen_expanded']:
            named[name]=(metrics[name],ones)
        for name,(x,weight) in named.items():
            m=(x*weight).mean(axis=2);w=weight.mean(axis=2)
            byrun,draws=calc(m,w)
            record(cell,name,byrun,draws)
            if name in ('loss_reduction','probability_gain','accuracy_gain','chosen_expanded'):
                cell_table.extend((k,int(cats[i]),ids[i],policy,rec,name,m[k,i]) for k in range(5) for i in range(160))
    for label,a,b in [('own_late_minus_early','p100_r100','p10_r10'),('recognizer_change_early_prefix','p10_r100','p10_r10'),
                      ('recognizer_change_late_prefix','p100_r100','p100_r10'),('prefix_change_early_recognizer','p100_r10','p10_r10'),
                      ('prefix_change_late_recognizer','p100_r100','p10_r100')]:
        for name in named:
            ar,ab=dist[a,name];br,bb=dist[b,name]
            record(label,name,ar-br,ab-bb)
    pd.DataFrame(estimates).to_csv(root/'estimates.csv',index=False)
    pd.DataFrame(run_table).to_csv(root/'run_estimates.csv',index=False)
    pd.DataFrame(cell_table,columns=['seed','class_idx','object_id','policy_epoch','recognizer_epoch','outcome','value']).to_csv(root/'object_estimates.csv.gz',index=False)
    print(pd.DataFrame(estimates).query("outcome in ['loss_reduction','probability_gain','chosen_expanded_vs_other_probability_gain','chosen_expanded_vs_other_loss_reduction'] and comparison in ['p10_r10','p100_r100','own_late_minus_early','recognizer_change_early_prefix','recognizer_change_late_prefix']").to_string(index=False))
    print(pd.DataFrame(estimates).query("outcome in ['before_probability','chosen_expanded','expanded_probability_gain','other_probability_gain','expanded_loss_reduction','other_loss_reduction','accuracy_gain'] and comparison in ['p10_r10','p100_r100']").to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);summarize(p.parse_args().root)
