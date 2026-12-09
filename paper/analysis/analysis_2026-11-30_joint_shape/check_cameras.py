"""Independent, rank-based check of qualifying images and pooled camera expectation."""
import argparse,json,re
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import numpy as np
import pandas as pd
from joint_shape import ROOT, KEY, METRICS, BANK, ARCHIVE

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw-root',required=True,type=Path);ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args()
    bank=pd.read_csv(BANK).rename(columns={'instance_id':'object_id'})
    pose=json.loads((ARCHIVE_ROOT / 'audit_2026-09-19_e20_e21/camera_flags.json').read_text())['pose']
    def camera(name):
        fields=re.search(r'_e([+-]?[\d.]+)_a([+-]?[\d.]+)_r([+-]?[\d.]+)_',name).groups()
        return pose['_'.join(str(float(a)) for a in fields)]
    bank['camera']=bank.filename.map(camera)
    assert (bank.groupby(KEY).camera.nunique()==114).all()
    q=bank.groupby(KEY)[METRICS].transform('median')
    b=(bank[METRICS[0]]>q[METRICS[0]])&(bank[METRICS[1]]>q[METRICS[1]])&(bank[METRICS[2]]<q[METRICS[2]])
    bank['joint']=b
    # Independently enumerate the ranked halves and handle ties at the two central values.
    for key,group in bank.groupby(KEY):
        mask=np.ones(114,dtype=bool)
        for i,m in enumerate(METRICS):
            vals=group[m].to_numpy()*(1 if i<2 else -1)
            ordered=np.sort(vals)
            mask &= ((vals>=ordered[57]) if ordered[57]>ordered[56] else vals>ordered[57])
        np.testing.assert_array_equal(mask,group.joint)
    cammean=bank.groupby('camera').joint.mean().reindex(range(114))
    assert (bank.groupby('camera').size()==160).all()
    total=pd.read_csv(args.output/'joint_trajectories.csv');total=total[total['quantile']==.5]
    assert np.allclose(total.available,b.mean())
    e20=pd.read_csv(ARCHIVE_ROOT / 'audit_2026-09-20_e20_complete/source_data/E20_E21_camera_counts.csv')
    e20=e20[(e20.suite=='E20')&(e20.condition=='free')]
    results=[]
    for rec in json.loads((ARCHIVE/'receipt.json').read_text())['runs']:
        seed=rec['seed']
        if seed not in total.seed.unique():continue
        if seed<5:
            path=(args.raw_root/rec['relative_path']).parents[3]
            file,=path.rglob('paper_epoch_metrics.jsonl')
            rows=[json.loads(line) for line in file.open() if line.strip()]
            assert [row['epoch'] for row in rows]==list(range(1,101))
            counts=np.array([row['selection_counts_by_camera'] for row in rows])
        else:
            counts=e20[e20.seed==seed].pivot(index='epoch',columns='camera_index',values='selected_count').reindex(index=range(1,101),columns=range(114)).to_numpy()
        assert counts.shape==(100,114) and np.all(counts.sum(axis=1)==91200)
        expected=counts@cammean.to_numpy()/91200
        results.extend((seed,i+1,e) for i,e in enumerate(expected))
    tab=total.merge(pd.DataFrame(results,columns=['seed','epoch','shared_camera']),on=['seed','epoch'],validate='one_to_one')
    hist=pd.read_csv(ARCHIVE/'object_epoch_dynamics.csv.gz')
    hist=hist[hist.run.isin(['primary_seed'+str(i) for i in tab.seed.unique()])]
    ids=['run','epoch']+KEY
    h=hist[hist.pool=='eligible'].merge(hist[hist.pool=='remainder_subset'][ids+['n_selected']],on=ids,suffixes=('','_rem'),validate='one_to_one')
    bank['family']=bank.view_type.str.removesuffix('-like')
    means=bank.groupby(KEY+['family']).joint.mean().unstack().reset_index()
    h=h.merge(means,on=KEY,validate='many_to_one')
    rem=h.n_selected_rem/h.n_selected
    exp=h.expanded_family_share
    h['three_family_matched']=h.expanded*exp+h.remainder*rem+h.foreshortened*(1-exp-rem)
    h['seed']=h.run.str.removeprefix('primary_seed').astype(int)
    tab=tab.merge(h.groupby(['seed','epoch'],as_index=False).three_family_matched.mean(),on=['seed','epoch'],validate='one_to_one')
    tab.to_csv(args.output/'joint_median_with_cameras.csv',index=False)
    for l,h in [(1,1),(21,40),(81,100),(100,100)]:
        print(l,h,tab[tab.epoch.between(l,h)][['selected','five_type_matched','three_family_matched','shared_camera','available']].mean().round(5).to_dict())
if __name__=='__main__':main()
