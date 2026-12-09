"""Measure how often the three outline/edge properties occur in one chosen image."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis_2026-11-30_elongation_timing'))
from analyze import read_counts, METRICS, KEY, BANK, ARCHIVE

def analyze_run(job):
    rec, path = job
    bank = pd.read_csv(BANK).rename(columns={'instance_id': 'object_id'})
    assert len(bank) == 160*114 and bank.filename.is_unique
    obj, objects = pd.MultiIndex.from_frame(bank[KEY]).factorize(sort=True)
    assert np.all(np.bincount(obj) == 114)
    oriented = bank[METRICS].copy()
    oriented['edge_entropy'] *= -1
    groups = [bank[k] for k in KEY]
    flags = {}
    for cut in [0.4, 0.5, 0.6]:
        threshold = oriented.groupby(groups).transform('quantile', q=cut)
        flags[cut] = (oriented > threshold).to_numpy().all(axis=1)
    matches = pd.Series(flags[0.5]).groupby(groups+[bank.view_type]).transform('mean').to_numpy()
    empirical = np.bincount(obj, weights=flags[0.5])/114
    obj_df = objects.set_names(KEY).to_frame(index=False)
    observed = bank[METRICS].to_numpy()
    old = pd.read_csv(ROOT/'analysis_2026-11-30_elongation_timing/ten_run_trajectories.csv')
    old = old[old.run == rec['run']].pivot(index='epoch', columns='metric',values='observed')[METRICS]
    rows, by_object, epochs = [], [], []
    for epoch, counts in read_counts(path, rec, bank):
        epochs.append(epoch)
        n = np.zeros(len(bank), dtype=np.int64)
        n[list(counts)] = list(counts.values())
        assert np.all(np.bincount(obj, weights=n) == 570)
        np.testing.assert_allclose(np.average(observed, weights=n,axis=0),old.loc[epoch],rtol=0,atol=1e-10)
        for cut,flag in flags.items():
            rows.append((rec['seed'],epoch,cut,np.average(flag,weights=n),flag.mean(),np.average(matches,weights=n) if cut==0.5 else None))
        counts_per_object = np.bincount(obj,weights=n*flags[0.5])
        by_object.append(obj_df.assign(seed=rec['seed'],epoch=epoch,selected_count=counts_per_object.astype(int),
                            choices=570,candidates_passing=np.rint(empirical*114).astype(int),candidates=114))
    assert epochs == list(range(1,101))
    return rows,pd.concat(by_object)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent);args=p.parse_args()
    receipt=json.loads((ARCHIVE/'receipt.json').read_text()); jobs=[]
    for rec in receipt['runs']:
        f=args.raw_root/rec['relative_path']
        f=f if f.is_file() else Path(str(f)+'.gz')
        if f.is_file():jobs.append((rec,f))
    assert len(jobs)>0
    args.output.mkdir(parents=True,exist_ok=True)
    rows, objects = [], []
    with ProcessPoolExecutor(max_workers=min(4,len(jobs))) as pool:
        for data,frame in pool.map(analyze_run,jobs):
            rows.extend(data);objects.append(frame)
    ts=pd.DataFrame(rows,columns=['seed','epoch','quantile','selected','available','five_type_matched']).sort_values(['seed','epoch','quantile'])
    ts.to_csv(args.output/'joint_trajectories.csv',index=False)
    raw=pd.concat(objects).sort_values(['seed','epoch']+KEY)
    raw.to_csv(args.output/'joint_by_object.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    tested=ts[ts['quantile']==.5].set_index(['seed','epoch'])
    sums=raw.groupby(['seed','epoch']).sum(numeric_only=True)
    np.testing.assert_allclose(sums.selected_count/sums.choices,tested.selected)
    np.testing.assert_allclose(sums.candidates_passing/sums.candidates,tested.available)
    for low,high in [(1,1),(10,10),(21,40),(81,100),(100,100)]:
        t=ts[ts.epoch.between(low,high)]
        print(low,high,t.groupby('quantile')[['selected','available','five_type_matched']].mean().round(5).to_dict('index'))
    result={'seeds':[r['seed'] for r,_ in jobs],'objects':160,'candidate_views_per_object':114,'choices_per_object_per_epoch':570,
            'checks':['Uncompressed SHA-256 of each full file against received E25 receipt','100 epochs per run','Reconstructed all three Figure 3 trajectories per run','Run means independently reconstructed from object counts'],
            'history_sha256':{str(r['seed']):r['sha256'] for r,_ in jobs},'descriptor_bank_sha256':hashlib.sha256(BANK.read_bytes()).hexdigest()}
    (args.output/'analysis_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
