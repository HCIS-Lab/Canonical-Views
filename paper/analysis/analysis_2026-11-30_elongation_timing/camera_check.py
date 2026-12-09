"""Apply each learner's pooled camera frequencies to every object on the shared camera grid."""
import argparse,json,re
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import numpy as np,pandas as pd
from analyze import ROOT,BANK,OUT,KEY,METRICS,ARCHIVE,read_counts

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--raw-root',required=True,type=Path);args=parser.parse_args()
    pose=json.load((ARCHIVE_ROOT / 'audit_2026-09-19_e20_e21/camera_flags.json').open())['pose']
    bank=pd.read_csv(BANK).rename(columns={'instance_id':'object_id'})
    def lookup(name):
        angles=re.search(r'_e([+-]?[\d.]+)_a([+-]?[\d.]+)_r([+-]?[\d.]+)_',name).groups()
        return pose['_'.join(str(float(x)) for x in angles)]
    bank['camera']=bank.filename.map(lookup)
    assert (bank.groupby(KEY).camera.nunique()==114).all() and len(bank)==160*114
    apr=bank.groupby('camera')[METRICS].mean().reindex(range(114))
    assert apr.notna().all().all()
    e20=pd.read_csv(ARCHIVE_ROOT / 'audit_2026-09-20_e20_complete/source_data/E20_E21_camera_counts.csv')
    e20=e20[(e20.suite=='E20')&(e20.condition=='free')]
    ten=pd.read_csv(OUT/'ten_run_trajectories.csv').set_index(['run','epoch','metric'])
    rows=[]
    for record in json.load((ARCHIVE/'receipt.json').open())['runs']:
        seed=record['seed'];run=record['run']
        if seed<5:
            folder=(args.raw_root/record['relative_path']).parents[3]
            file,=folder.rglob('paper_epoch_metrics.jsonl')
            d=[json.loads(line) for line in file.open() if line.strip()]
            assert [v['epoch'] for v in d]==list(range(1,101))
            counts=np.array([v['selection_counts_by_camera'] for v in d])
        else:
            counts=e20[e20.seed==seed].pivot(index='epoch',columns='camera_index',values='selected_count').reindex(index=range(1,101),columns=range(114)).to_numpy()
        assert counts.shape==(100,114) and np.all(counts.sum(axis=1)==91200)
        if seed==8:
            p=args.raw_root/record['relative_path'];p=p if p.exists() else Path(str(p)+'.gz')
            for epoch,by_image in read_counts(p,record,bank):
                ids=np.fromiter(by_image,dtype=int);n=np.fromiter(by_image.values(),dtype=int)
                by_camera=np.bincount(bank.camera.to_numpy()[ids],weights=n,minlength=114)
                np.testing.assert_array_equal(by_camera,counts[epoch-1])
        camerameans=counts@apr.to_numpy()/91200
        # Fixed straight-on flags provide an independent cross-check of camera numbering.
        straight=bank.groupby('camera').planar_flag.agg(['min','max'])
        assert (straight['min']==straight['max']).all() and straight['min'].sum()==6
        rates=counts@straight['min'].to_numpy()/91200
        official=pd.read_csv(Path(__file__).resolve().parents[2]/'source_data/TEN_RUN_TRAJECTORIES.csv')
        np.testing.assert_allclose(rates*100,official[official.seed==seed].sort_values('epoch').planar_share_pct.to_numpy(),atol=1e-8,rtol=0)
        for i,values in enumerate(camerameans):
            for j,m in enumerate(METRICS):
                obs=ten.loc[(run,i+1,m),'observed'];rows.append((run,i+1,m,obs,values[j],obs-values[j]))
    df=pd.DataFrame(rows,columns=['run','epoch','metric','observed','same_camera_weights_for_all_objects','difference'])
    df.to_csv(OUT/'camera_reference.csv',index=False)
    t=df[df.metric==METRICS[0]]
    means=[t[t.epoch.between(lo,hi)].groupby('run')[['observed','same_camera_weights_for_all_objects','difference']].mean() for lo,hi in [(21,40),(81,100)]]
    print([s.mean().round(5).to_dict() for s in means]);print((means[1]-means[0]).round(4));print('changes',(means[1]-means[0]).mean().to_dict())
if __name__=='__main__':main()
