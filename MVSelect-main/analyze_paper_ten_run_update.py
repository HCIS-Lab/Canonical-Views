from pathlib import Path
import json, hashlib, argparse
import pandas as pd
import numpy as np
import math

def tcritical(df):
 nodes,weights=np.polynomial.legendre.leggauss(128)
 scale=math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(df*math.pi)
 lo,hi=0.,20.
 for _ in range(60):
  x=(lo+hi)/2;z=(nodes+1)*x/2
  cdf=.5+x/2*np.sum(weights*scale*(1+z*z/df)**(-(df+1)/2))
  if cdf<.975:lo=x
  else:hi=x
 return (lo+hi)/2
assert abs(tcritical(4)-2.7764451052)<1e-9

parser=argparse.ArgumentParser(description='Recompute ten-run summaries, exploratory learning-speed comparisons and camera-label audit from a review package. No GPU or model training.');parser.add_argument('--revision-dir',type=Path,default=Path(__file__).resolve().parent.parent/'revision_2026-09-22_ten_runs');R=parser.parse_args().revision_dir;D=R/'source_data'
ten=pd.read_csv(D/'TEN_RUN_TRAJECTORIES.csv'); old=pd.read_csv(D/'corrected_trajectories.csv')
assert len(ten)==1000 and ten.groupby('seed').epoch.nunique().eq(100).all()
assert sorted(ten.seed.unique())==list(range(10)) and not ten.duplicated(['seed','epoch']).any()
ten['condition']='free';ten['random_five_accuracy_pct']=ten.random_accuracy_pct
main=pd.concat([ten,old[old.condition!='free']],ignore_index=True)
main.to_csv(D/'main_resnet_trajectories.csv',index=False)
metrics=['policy_accuracy_pct','random_five_accuracy_pct','all_views_accuracy_pct','planar_share_pct','near_planar_share_pct','expanded_share_pct','expanded_like_share_pct','foreshortened_share_pct','foreshortened_like_share_pct','remainder_share_pct']
end=main[main.epoch==100]
summary=end.groupby('condition')[metrics].agg(['mean','std','count'])
summary.to_csv(D/'main_resnet_endpoint_summary.csv')
rng=np.random.default_rng(20260922); rows=[]
for condition in ['expanded_family','freeze_10']:
 for metric in ['policy_accuracy_pct','random_five_accuracy_pct','all_views_accuracy_pct','planar_share_pct']:
  f=end[end.condition=='free'].set_index('seed')[metric].sort_index()
  c=end[end.condition==condition].set_index('seed')[metric].sort_index()
  # Preserve shared initialization blocks 0--4; independently resample additional seeds 5--9.
  # Each free run has weight 1/10 and each comparison run weight -1/5.
  u=.5*f.loc[range(5)].to_numpy()-c.loc[range(5)].to_numpy()
  v=.5*f.loc[range(5,10)].to_numpy()
  estimate=u.mean()+v.mean(); assert np.isclose(estimate,f.mean()-c.mean())
  variances=np.array([u.var(ddof=1)/5,v.var(ddof=1)/5]);se=np.sqrt(variances.sum())
  df=variances.sum()**2/(np.square(variances).sum()/4)
  ti=estimate+np.array([-1,1])*tcritical(df)*se
  boot=u[rng.integers(0,5,(20000,5))].mean(1)+v[rng.integers(0,5,(20000,5))].mean(1)
  lo,hi=np.quantile(boot,[.025,.975])
  rows.append(dict(comparison='free_minus_'+condition,metric=metric,free_n=10,comparison_n=5,mean_difference=estimate,t_ci_low=ti[0],t_ci_high=ti[1],df=df,bootstrap_ci_low=lo,bootstrap_ci_high=hi))
contrasts=pd.DataFrame(rows);contrasts.to_csv(D/'main_resnet_contrasts.csv',index=False)

# Exploratory learning-speed analysis, prompted after the endpoints were known.
# Epoch-weighted area is accuracy averaged over training duration, not wall-clock efficiency.
history=pd.read_csv(D/'training_trajectories.csv');cap=pd.read_csv(D/'e23_trajectories.csv')
speed=[]
for study,data,cname,rname,epoch,acc in [('original_rule',history,'condition_id','run','training_epoch','random_accuracy'),('suppression',cap,'condition','seed','epoch','random_accuracy_pct')]:
 for (condition,run),g in data.groupby([cname,rname]):
  if condition not in (['free','remainder','expanded_family','foreshortened_family'] if study=='original_rule' else ['free','expanded_cap','random_cap']):continue
  g=g.sort_values(epoch);x=g[epoch].to_numpy();y=g[acc].to_numpy();assert np.array_equal(x,np.arange(1,101))
  row=dict(study=study,condition=condition,run=run,epoch_mean_accuracy=np.trapezoid(y,x)/99,first30_mean_accuracy=y[:30].mean(),final_accuracy=y[-1])
  for th in [60,70,75,80]:
   hits=[int(x[i]) for i in range(96) if (y[i:i+5]>=th).all()]
   row[f'sustained_{th}_epoch']=hits[0] if hits else None
  speed.append(row)
speed=pd.DataFrame(speed);speed.to_csv(D/'learning_speed_by_run.csv',index=False)
ss=[]
for (study,condition),g in speed.groupby(['study','condition']):
 for metric in ['epoch_mean_accuracy','first30_mean_accuracy','final_accuracy','sustained_60_epoch','sustained_70_epoch','sustained_75_epoch','sustained_80_epoch']:
  z=g[metric].dropna();ss.append(dict(study=study,condition=condition,metric=metric,n=len(g),reached_n=len(z),mean=z.mean(),sd=z.std(ddof=1)))
pd.DataFrame(ss).to_csv(D/'learning_speed_summary.csv',index=False)
sc=[]
for study,condition in [('original_rule','remainder'),('suppression','expanded_cap'),('suppression','random_cap')]:
 for metric in ['epoch_mean_accuracy','sustained_70_epoch','sustained_75_epoch','sustained_80_epoch']:
  a=speed[(speed.study==study)&(speed.condition=='free')].sort_values('run')[metric].to_numpy()
  b=speed[(speed.study==study)&(speed.condition==condition)].sort_values('run')[metric].to_numpy()
  assert np.isfinite(a).all() and np.isfinite(b).all()
  if study=='suppression':
   delta=b-a;se=delta.std(ddof=1)/np.sqrt(5);df=4;kind='paired seed';est=delta.mean()
  else:
   est=b.mean()-a.mean();va=a.var(ddof=1)/5;vb=b.var(ddof=1)/5;se=np.sqrt(va+vb);df=(va+vb)**2/(va*va/4+vb*vb/4);kind='independent runs'
  if study=='suppression': boot=(b-a)[rng.integers(0,5,(20000,5))].mean(1)
  else: boot=b[rng.integers(0,5,(20000,5))].mean(1)-a[rng.integers(0,5,(20000,5))].mean(1)
  ci=np.quantile(boot,[.025,.975])
  ti=est+np.array([-1,1])*tcritical(df)*se
  sc.append(dict(study=study,comparison=condition+'_minus_free',metric=metric,difference=est,ci_low=ci[0],ci_high=ci[1],t_ci_low=ti[0],t_ci_high=ti[1],df=df,design=kind))
pd.DataFrame(sc).to_csv(D/'learning_speed_contrasts.csv',index=False)

g=pd.read_csv(R/'release_manifests/study_image_camera_manifest.csv.gz',low_memory=False)
q=g[(g.split=='test')&(g.included_by_current_paper_rule==1)&(g.parser_view_type=='foreshortened')&(g.planar_flag==0)].copy()
q['nearest_principal_angle_deg']=np.degrees(np.arccos(q[['direction_x','direction_y','direction_z']].abs().max(axis=1).clip(0,1)))
q.to_csv(D/'foreshortened_nonplanar_audit.csv',index=False)
audit={'n_images':len(q),'n_objects':q.object_id.nunique(),'nearest_principal_angles':q.nearest_principal_angle_deg.round(4).value_counts().sort_index().to_dict(),'axis_ambiguity_checked_by_generator':False,'axis_eigenvalues_available_in_image_manifest':False,'interpretation':'25-degree end-facing cone and principal/nearby camera-position flags impose different tests; lack of a clear long axis is not established as the cause.'}
(R/'GEOMETRY_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
(R/'ANALYSIS_PROTOCOL.json').write_text(json.dumps({'date':'2026-09-22','new_training':False,'retained_free_seeds':list(range(10)),'other_main_resnet_conditions_n':5,'main_contrasts':'Mean of all ten free runs minus mean of five comparison runs. Descriptive t intervals with Welch-Satterthwaite degrees of freedom, plus percentile-bootstrap sensitivity intervals on the sum of independent block means: u_i=0.5*free_i-comparison_i for seeds 0–4; v_i=0.5*free_i for seeds 5–9. Resample these two strata independently. Initial-seed pairing does not establish a common pre-freeze state. Conditional on the observed test objects. No confirmatory P values.','learning_speed':'Exploratory, not prespecified. Trapezoidal area divided by 99 epoch intervals; first30 mean; first start of five consecutive epochs meeting 60/70/75/80%. Nonattainment remains missing and reached counts are reported. Original-rule conditions unpaired; E23 paired by seed. No multiple-testing claim.','random_seed':20260922,'bootstrap_replicates':20000},indent=2)+'\n')
print(contrasts[contrasts.metric=='random_five_accuracy_pct'].to_string(index=False))
print(pd.DataFrame(sc).to_string(index=False))
