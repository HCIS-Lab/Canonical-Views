"""Evaluate the saved checkpoint readouts at exactly matched object, type, and context."""
import argparse
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import hashlib
import json
import io
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
ARCH = ARCHIVE_ROOT / 'audit_2026-09-21_e22_e23/received'
REPLAY = ROOT/'analysis_2026-11-30_held_out_choices'
BANK = ARCHIVE_ROOT / 'audit_2026-09-22_selection_scope/code/paper_selection_descriptor_bank.csv.gz'
sys.path.insert(0,str(REPLAY))
from evaluate import weights, linear, outcomes, policy_choice

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pct(x, idx):
    v = x[idx]
    return 100*((x<v).sum() + .5*((x==v).sum()-1))/(len(x)-1)

def masks(aspect, types, candidates):
    groups=[]
    for typ in np.unique(types[candidates]):
        ids=candidates[types[candidates]==typ]
        med=np.median(aspect[ids])
        hi=ids[aspect[ids]>med];lo=ids[aspect[ids]<med]
        if len(hi) and len(lo): groups.append((hi,lo))
    return groups

def score(groups, probability, correct, aspect, values=None):
    result=[]; w=[]
    for hi,lo in groups:
        ids=np.concatenate([hi,lo])
        row=[probability[hi].mean()-probability[lo].mean(),correct[hi].mean()-correct[lo].mean()]
        if values is not None:
            row.append(pct(aspect[ids],values[ids].argmax()))
        result.append(row);w.append(len(ids))
    return np.average(result,axis=0,weights=w)

def ordinary(seqs, aspect, types):
    ratios=[]; step_count=0
    for s in range(1,6):
        eligible = np.ones((114,114),bool)
        eligible[np.arange(114)[:,None],seqs[:,:s]]=False
        action=seqs[:,s]
        assert np.all(eligible[np.arange(114),action])
        allowed=eligible & (types[None,:]==types[action,None])
        den=allowed.sum(axis=1)-1
        shorter=(aspect[None,:]<aspect[action,None]) & allowed
        equal=(aspect[None,:]==aspect[action,None]) & allowed
        keep=den>0
        ratios.extend((100*(shorter.sum(axis=1)+.5*(equal.sum(axis=1)-1))[keep]/den[keep]).tolist())
        step_count+=len(action)
    return np.mean(ratios),len(ratios),step_count

def run(model_root):
    receipt=json.loads((ROOT/'analysis_2026-12-07_same_camera/analysis_receipt.json').read_text())
    assert digest(BANK)==receipt['descriptor_bank_sha256']
    desc=pd.read_csv(BANK,dtype={'instance_id':str})
    base=ARCH/'paper_e22_seed0_20260920'
    im=pd.read_csv(base/'images.csv',dtype={'object_id':str})
    bank=im.merge(desc,left_on=['object_id','filename'],right_on=['instance_id','filename'],validate='one_to_one').sort_values(['class_idx','object_id','camera'])
    assert len(bank)==18240
    replay_files=json.loads((REPLAY/'FILE_MANIFEST.json').read_text())
    rows=[]; hashes={}; max_err=0.; matched_checks=0; mismatch=0; qerr=0.; total=0; eligible=0
    for seed in range(5):
        src=ARCH/f'paper_e22_seed{seed}_20260920'
        recorded={r['file']:r['sha256'] for r in json.loads((src/'RECEIVED_FILES.json').read_text())['files']}
        for name in ['images.csv','evaluation_plan.json','source/paper_pose_table.json','source/paper_test_instances.csv']:
            assert digest(src/name)==recorded[name]
        assert digest(src/'images.csv')==digest(base/'images.csv')
        pose=json.loads((src/'source/paper_pose_table.json').read_text())
        assert all(pose['_'.join(str(float(s[1:])) for s in fn.split('_')[2:5])]==cam for cam,fn in zip(bank.camera,bank.filename))
        plan=json.loads((src/'evaluation_plan.json').read_text())
        assert plan['completed'] and plan['source_seed']==seed
        assert digest(src/'context_results.csv.gz')==recorded['context_results.csv.gz']
        table=pd.read_csv(src/'context_results.csv.gz',usecols=['epoch','object_id','context_id','candidate_camera','q_value'],dtype={'object_id':str})
        tables=table[table.epoch.isin([10,30,60,100])].groupby(['epoch','object_id'])
        epweights={};hashes[seed]={}
        for ep in [10,30,60,100]:
            job=next(j for j in plan['jobs'] if j['epoch']==ep)
            raw=(model_root/job['checkpoint'].split('MVSelect-main/')[1]).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==job['sha256']
            hashes[seed][ep]=job['sha256'];epweights[ep]=weights(raw)
        rp=REPLAY/f'results/run{seed}.npz'
        assert digest(rp)==replay_files[str(rp.relative_to(REPLAY))]['sha256']
        with np.load(rp) as seq:
            replay=seq['sequences']; eps=list(seq['epochs']); ids=list(seq['object_ids']); cats=seq['categories']
        for (cat,oid),frame in bank.groupby(['class_idx','object_id']):
            i=ids.index(oid);assert cats[i]==cat and np.array_equal(frame.camera,np.arange(114))
            types=frame.view_type.to_numpy(); aspect=frame.ellipse_aspect_ratio.to_numpy()
            previous=None
            for ep in [10,30,60,100]:
                w=epweights[ep]; name=f'vectors/epoch{ep}_class{cat}_{oid}.npz'
                raw=(src/name).read_bytes(); assert hashlib.sha256(raw).hexdigest()==recorded[name]
                with np.load(io.BytesIO(raw)) as z:
                    ctx=z['contexts'];cands=z['candidate_cameras'];f=z['features']
                    single=z['single_logits'];added=z['added_logits'];nxt=z['next_cameras'][0];z0=z['context_logits']
                assert np.array_equal(np.sort(np.column_stack([ctx,cands]),axis=1),np.broadcast_to(np.arange(114),(10,114)))
                if previous is None:previous=ctx,cands
                else:assert all(np.array_equal(x,y) for x,y in zip(previous,(ctx,cands)))
                pooled=f[ctx].max(axis=1);seen=np.zeros((10,114),bool);seen[np.arange(10)[:,None],ctx]=True
                values=linear(np.maximum(0,linear(seen.astype('f')@w['cam_emb'],w,'emb_branch.0'))+
                              np.maximum(0,linear(pooled,w,'feat_branch.0')),w,'value_head')
                assert np.array_equal(np.where(seen,-np.inf,values).argmax(axis=1),policy_choice(pooled,seen,w))
                after=np.maximum(pooled[0],f[cands[0]]);seen2=np.repeat(seen[:1],110,axis=0);seen2[np.arange(110),cands[0]]=True
                mismatch+=np.count_nonzero(policy_choice(after,seen2,w)!=nxt);matched_checks+=110
                block=tables.get_group((ep,oid)).sort_values(['context_id','candidate_camera'])
                assert np.array_equal(block.candidate_camera.to_numpy().reshape(10,110),cands)
                original_q=block.q_value.to_numpy().reshape(10,110)
                residual=np.max(np.abs(np.take_along_axis(values,cands,axis=1)-original_q))
                qerr=max(float(residual),qerr)
                assert residual<1e-4
                values[np.arange(10)[:,None],cands]=original_q
                err=max(abs(linear(f,w,'classifier')-single).max(),abs(linear(pooled,w,'classifier')-z0).max(),abs(linear(after,w,'classifier')-added[0]).max())
                assert err<1e-4;max_err=max(max_err,float(err))
                ap,_,ah=outcomes(added,cat);sp,_,sh=outcomes(single,cat)
                alone=score(masks(aspect,types,np.arange(114)),100*sp,100*sh,aspect)
                v=[]
                for h,cameras in enumerate(cands):
                    p=np.full(114,np.nan);hit=p.copy();p[cameras]=100*ap[h];hit[cameras]=100*ah[h]
                    v.append(score(masks(aspect,types,cameras),p,hit,aspect,values[h]))
                cp,ca,cr=np.mean(v,axis=0)
                fr,nn,nt=ordinary(replay[i,eps.index(ep)],aspect,types);eligible+=nn;total+=nt
                rows.append(dict(seed=seed,category=cat,object_id=oid,epoch=ep,
                    multiview_probability=cp,multiview_accuracy=ca,within_type_selector_percentile=cr,
                    single_probability=alone[0],single_accuracy=alone[1],free_choice_percentile=fr,
                    usable_free_choices=nn))
    df=pd.DataFrame(rows);df.to_csv(OUT/'object_estimates.csv.gz',index=False)
    assert len(df)==3200 and df.object_id.nunique()==160
    metrics=list(df.columns[4:-1])
    byrun=df.groupby(['seed','epoch'])[metrics].mean();byrun.to_csv(OUT/'run_estimates.csv')
    result={};rng=np.random.default_rng(77109); draws=10000
    rd=rng.integers(0,5,(draws,5))
    od=rng.integers(0,5,(draws,32,5))+5*np.arange(32)[None,:,None]
    for m in metrics:
        x=df.pivot(index=['seed','category','object_id'],columns='epoch',values=m).to_numpy().reshape(5,160,4)
        paired=np.stack([x[:,:,0],x[:,:,3],x[:,:,3]-x[:,:,0],x[:,:,1],x[:,:,2],x[:,:,3]-x[:,:,1],x[:,:,3]-x[:,:,2]],axis=-1)
        boot=np.concatenate([paired[rd[t:t+200,:,None],od[t:t+200].reshape(-1,1,160)].mean(axis=(1,2)) for t in range(0,draws,200)])
        vals=paired.mean(axis=(0,1));ci=np.quantile(boot,[.025,.975],axis=0)
        result[m]={k:[float(vals[i]),float(ci[0,i]),float(ci[1,i])] for i,k in enumerate(['early','late','change','epoch30','epoch60','change30to100','change60to100'])}
    (OUT/'estimates.json').write_text(json.dumps(result,indent=2)+'\n')
    receipt=dict(checkpoints=hashes,objects=160,seeds=5,vectors_verified=len(rows),distinct_run_object_contexts=8000,context_epochs=[10,30,60,100],
                 max_logit_residual=max_err,archived_next_choices_checked=matched_checks,archived_next_choices_mismatched=int(mismatch),archived_selector_values_used=True,max_q_residual=qerr,
                 ordinary_choices=total,ordinary_choices_with_alternative=eligible,descriptor_sha256=digest(BANK),
                 outputs={n:digest(OUT/n) for n in ['check.py','PLAN.md','object_estimates.csv.gz','run_estimates.csv','estimates.json']})
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model-root',type=Path,required=True)
    run(parser.parse_args().model_root)
