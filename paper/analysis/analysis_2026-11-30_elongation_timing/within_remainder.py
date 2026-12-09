"""Compare early and late remainder views for the same objects and runs."""
import numpy as np
import pandas as pd
from analyze import ARCHIVE,OUT,KEY,METRICS

def main():
    a=pd.read_csv(ARCHIVE/'object_epoch_dynamics.csv.gz')
    a=a[(a.pool=='remainder_subset') & (a.epoch.between(21,40)|a.epoch.between(81,100))].copy()
    a['window']=np.where(a.epoch<=40,'middle','late')
    for m in METRICS:a[m]=(a.n_selected*a['selected_'+m]).fillna(0)
    keys=['run']+KEY
    sums=a.groupby(keys+['window'])[['n_selected']+METRICS].sum().unstack()
    assert len(sums)==1600
    both=(sums['n_selected']>0).all(axis=1);s=sums.loc[both].copy()
    stats=pd.DataFrame(index=s.index)
    for window in ('middle','late'):
        stats['count_'+window]=s[('n_selected',window)]
        stats['ratio_'+window]=s[('ellipse_aspect_ratio',window)]/s[('n_selected',window)]
    stats['delta']=stats.ratio_late-stats.ratio_middle
    per=stats.groupby('run')[['ratio_middle','ratio_late','delta']].mean()
    per['common_objects']=stats.groupby('run').size()
    per['min_views_each_window']=stats[['count_middle','count_late']].min(axis=1).groupby('run').min()
    per.to_csv(OUT/'within_remainder.csv')
    print(per.round(4).to_string());print(per[['ratio_middle','ratio_late','delta']].mean().round(5))
if __name__=='__main__':main()
