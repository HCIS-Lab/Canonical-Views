"""Measure the exact fixed five-view sets used in the recorded-selection experiment."""
from collections import Counter
import csv,gzip,json
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import numpy as np
import pandas as pd
from analyze import BANK,ROOT,OUT,METRICS

def main():
    bank=pd.read_csv(BANK).set_index('filename')
    out=[]
    for p in sorted((ARCHIVE_ROOT / 'audit_2026-09-16_e18/received').glob('job*/input_manifest.json.gz')):
        data=json.load(gzip.open(p,'rt'));sp=data['spec']
        assert len(data['train_objects'])==160
        for obj in data['train_objects']:
            sets=obj['sets'];reference=None
            for cond in ['late','late_spread','late_cluster','early']:
                names=sets[cond];assert len(set(names))==len(names)==5
                views=bank.loc[names]
                assert set(views['instance_id'])=={obj['object_id']} and set(views['class_idx'])=={obj['class_idx']}
                counts=Counter(views['view_type'])
                if cond=='late':reference=counts
                elif cond in ('late_spread','late_cluster'):assert counts==reference
                out.append([sp['source_seed'],sp['recipient_seed'],obj['object_id'],cond,*views[METRICS].mean().tolist()])
    a=pd.DataFrame(out,columns=['source','initialization','object','condition',*METRICS])
    assert len(a)==5*3*160*4 and len(a.drop_duplicates(['source','initialization','object','condition']))==len(a)
    r=a.groupby(['source','initialization','condition'],as_index=False)[METRICS].mean()
    r.to_csv(OUT/'teaching_set_geometry.csv',index=False)
    print(r.groupby('condition')[METRICS].mean());v=r.groupby(['source','condition'])[METRICS].mean();print(v.xs('late_spread',level=1)-v.xs('late',level=1))
if __name__=='__main__':main()
