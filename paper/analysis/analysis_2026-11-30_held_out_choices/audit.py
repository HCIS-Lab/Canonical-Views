"""Independent scalar paired-camera check plus sensitivity to historical replay."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import EPOCHS, ARMS, weights, read_images

def audit(root,archives,models):
    out=root/'results'
    errors=[]
    stable=[];overall=[];baseline=[]
    rng=np.random.default_rng(81130)
    for run in range(5):
        src=archives/f'paper_e22_seed{run}_20260920'
        plan=json.loads((src/'evaluation_plan.json').read_text())
        jobs={j['epoch']:j for j in plan['jobs']}
        with (src/'source/paper_test_instances.csv').open() as f:
            items=list(csv.DictReader(f))
        groups=read_images(src,items)
        history=pd.read_csv(out/f'histories{run}.csv').pivot(index='object_id',columns='epoch',values='all_grouped_streams_match')
        val=json.loads((out/f'validation{run}.json').read_text())
        batch=json.loads((out/f'batch_loss{run}.json').read_text())['loss']
        with np.load(out/f'run{run}.npz') as z:
            d, seq, ids=z['data'],z['sequences'],z['object_ids']
        history=history.loc[ids]
        match=history[10]&history[100]
        dx=d[:,:,:,6]-d[:,:,:,7];dp=100*(d[:,:,:,4]-d[:,:,:,5])
        stable.append(dict(seed=run,matched_objects=int(match.sum()),complete_objects=len(ids),
            early_loss_contrast=dx[match,0].mean(),late_loss_contrast=dx[match,3].mean(),
            change_loss_contrast=(dx[match,3]-dx[match,0]).mean(),
            change_probability_contrast_pp=(dp[match,3]-dp[match,0]).mean()))
        for j,record in enumerate(val['original_endpoint_replay']):
            baseline.append(dict(seed=run,**record,batch_weighted_replay_loss=batch[j],
                historical_batch_loss_abs_error=abs(record['logged_loss']-batch[j]),exact_object_histories=int(history[EPOCHS[j]].sum())))
        for k,(pol,rec) in enumerate(ARMS):
            item_idx=int(rng.integers(len(items)));camera=int(rng.integers(114));item=items[item_idx]
            target=int(item['class_idx']);oid=item['object_id']
            order=seq[item_idx,EPOCHS.index(pol),camera].astype(int)
            assert order[0]==camera and len(set(order))==6
            fam=np.array(groups[item['category'],oid])
            with np.load(src/'vectors'/f'epoch{rec}_class{target}_{oid}.npz') as z: feats=z['features'].astype(float)
            model=weights((models/jobs[rec]['checkpoint'].split('MVSelect-main/')[1]).read_bytes())
            w,b=model['classifier.weight'].astype(float),model['classifier.bias'].astype(float)
            def get(cams):
                scores=w@np.max(feats[cams],axis=0)+b
                nl=np.logaddexp.reduce(scores)-scores[target]
                return np.array([np.exp(-nl),-nl,float(np.argmax(scores)==target)])
            before=get(order[:5])
            candidates=sorted(set(range(114))-set(order[:5]))
            assert len(candidates)==109
            diff=np.array([get([*order[:5],c])-before for c in candidates])
            a=diff[fam[candidates]].mean(0);o=diff[~fam[candidates]].mean(0)
            row=d[item_idx,k,camera]
            eval_value=np.r_[before[0],-before[1],before[2],fam[candidates].sum(),np.column_stack([a,o]).ravel(),
                            fam[order[5]],diff[candidates.index(order[5])]]
            errors.append(float(np.max(abs(eval_value-row))))
        overall.append(val)
    hist=pd.DataFrame(baseline);hist.to_csv(root/'historical_replay_checks.csv',index=False)
    s=pd.DataFrame(stable);s.to_csv(root/'matched_history_sensitivity.csv',index=False)
    print(s.to_string(index=False))
    report=dict(runs=5,epochs=list(EPOCHS),heldout_objects=160,categories=32,starts=114,eligible_candidates_per_start=109,
        own_policy_prefixes=5*4*160*114,own_policy_counterfactual_scores=5*4*160*114*109,
        additional_crossed_scores=2*5*160*114*109,receipted_feature_files=sum(v['verified_feature_files'] for v in overall),
        hashed_checkpoints=sum(len(v['checkpoint_sha256']) for v in overall),
        verified_fixed_context_greedy_decisions=sum(v['archived_greedy_checks'] for v in overall),
        fixed_context_greedy_disagreements=sum(v['archived_greedy_mismatches'] for v in overall),
        fixed_context_max_logit_error=max(v['max_archived_logit_error'] for v in overall),
        max_historical_accuracy_discrepancy_pp=float(abs(hist['logged_accuracy']-hist['replay_accuracy']).max()),
        max_historical_batch_loss_discrepancy=float(hist['historical_batch_loss_abs_error'].max()),
        total_original_object_checkpoint_histories=5*4*160,matching_grouped_histories=int(hist.exact_object_histories.sum()),
        exact_at_both_endpoints_object_runs=int(s.matched_objects.sum()),
        matched_history_change_nats=s.change_loss_contrast.mean(),matched_history_change_pp=s.change_probability_contrast_pp.mean(),
        scalar_double_precision_prefixes=len(errors),scalar_check_eligible_candidates=len(errors)*109,max_double_precision_row_error=max(errors))
    assert max(errors)<1e-4 and report['max_historical_accuracy_discrepancy_pp']<.1
    (root/'RECEIPT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('archives',type=Path);p.add_argument('model_root',type=Path)
    a=p.parse_args();audit(a.root,a.archives,a.model_root)
