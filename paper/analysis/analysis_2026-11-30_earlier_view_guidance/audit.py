"""Independently replay sampled branches, validate all paired sequences, and check outputs."""
import argparse,csv,json
from pathlib import Path
import numpy as np

from evaluate_guidance import ARMS, EPOCHS, PREVIOUS, SCENES, digest, read_images, weights


def value_vector(f,w,observed):
    # Scalar reference: sum embeddings of observed cameras; run the two hidden branches separately.
    cam=w['cam_emb'][observed].sum(axis=0)
    visual=f[observed].max(axis=0)
    cam=np.maximum(0,w['emb_branch.0.weight']@cam+w['emb_branch.0.bias'])
    visual=np.maximum(0,w['feat_branch.0.weight']@visual+w['feat_branch.0.bias'])
    return w['value_head.weight']@(cam+visual)+w['value_head.bias']


def audit(archives,models,out):
    rng=np.random.default_rng(11302026)
    scalar_rows=0;score_err=0.;choice_checks=0;diff=0;regret=0.;unchanged=0
    checks=[];counts=[]
    for run in range(5):
        src=archives/f'paper_e22_seed{run}_20260920'
        jobs=json.loads((src/'evaluation_plan.json').read_text())['jobs']
        w={}
        for job in jobs:
            ep=job['epoch']
            if ep in EPOCHS:
                raw=(models/job['checkpoint'].split('MVSelect-main/')[1]).read_bytes();assert digest(raw)==job['sha256']
                w[ep]={k:v.astype(np.float64) for k,v in weights(raw).items()}
        with (src/'source/paper_test_instances.csv').open() as h:items=list(csv.DictReader(h))
        fam=read_images(src,items)
        path=out/'results'/f'run{run}.npz'
        c=json.loads((path.parent/f'validation{run}.json').read_text());assert c['output_sha256']==digest(path.read_bytes())
        checks.append(c)
        with np.load(path) as z:scores=z['scores'];pairs=z['pairs'];tails=z['tails']
        with np.load(PREVIOUS/f'results/run{run}.npz') as z:seq=z['sequences'][:,[0,3]]
        for a,(pos,ep,src_ep) in enumerate(ARMS):
            traces=seq[:,EPOCHS.index(ep),:,:pos]
            length=5-pos;pp=pairs[:,a];tt=tails[:,a,:,:,:length]
            assert np.all(tails[:,a,:,:,length:]==255)
            assert not (pp[:,:,:,None]==traces[:,:,None,:]).any()
            for route,obs in enumerate([0,1,None,0,1]):
                observed=traces if obs is None else np.concatenate([traces,pp[:,:,obs,None]],axis=2)
                full=np.concatenate((observed,tt[:,:,route]),axis=2)
                assert (np.diff(np.sort(full,axis=2),axis=2)!=0).all()
                if route<=2:assert not (pp[:,:,:,None]==tt[:,:,route,None,:]).any()
            equal=np.all(np.sort(tt[:,:,0],axis=2)==np.sort(tt[:,:,1],axis=2),axis=2)
            # Max-pooling is order invariant: identical sets have exactly the same recognition utility.
            assert np.array_equal(scores[:,a,: ,3][equal],scores[:,a,:,4][equal])
            assert np.array_equal(scores[:,a,: ,5][equal],scores[:,a,:,6][equal])
            unchanged+=int(equal.sum())
            for _ in range(8):
                i=int(rng.integers(160));s=int(rng.integers(114));scalar_rows+=1
                item=items[i];oid=item['object_id'];y=int(item['class_idx']);label=np.array(fam[item['category'],oid])
                def features(epoch):
                    with np.load(src/'vectors'/f'epoch{epoch}_class{y}_{oid}.npz') as z:return z['features'].astype(float)
                f=features(ep);beg=list(map(int,traces[i,s]));pair=list(map(int,pp[i,s]))
                assert label[pair[0]] and not label[pair[1]]
                if src_ep:
                    q=value_vector(f if ep==src_ep else features(src_ep), w[src_ep],beg)
                    for j,mask in enumerate((label,~label)):
                        allowed=mask.copy();allowed[beg]=False
                        resid=q[allowed].max()-q[pair[j]];regret=max(regret,float(resid))
                        diff+=int(np.where(allowed,q,-np.inf).argmax()!=pair[j]);choice_checks+=1
                t=tt[i,s].astype(int).tolist();E=beg+[pair[0]];O=beg+[pair[1]]
                for route,prefix in enumerate([E,O,beg,E,O]):
                    known=list(prefix)
                    for cam in t[route]:
                        q=value_vector(f,w[ep],known);q[known]=-np.inf
                        if route<=2:q[pair]=-np.inf
                        regret=max(regret,float(q.max()-q[cam]));diff+=int(q.argmax()!=cam)
                        choice_checks+=1;known.append(cam)
                def objective(cams):
                    v=f[cams].max(axis=0)
                    logits=w[ep]['classifier.weight']@v+w[ep]['classifier.bias']
                    loss=np.logaddexp.reduce(logits)-logits[y]
                    return np.array([np.exp(-loss),loss,float(np.argmax(logits)==y)])
                scenes=[beg,E,O,E+t[0],E+t[1],O+t[0],O+t[1],beg+t[0],beg+t[1],E+t[2],O+t[2],E+t[3],O+t[4]]
                measured=np.array([objective(x) for x in scenes])
                score_err=max(score_err,float(np.abs(measured-scores[i,a,s]).max()))
            counts.append(int(np.prod(traces.shape[:2])))
    receipt=dict(runs=5,epochs=list(EPOCHS),heldout_objects=160,starting_cameras=114,comparisons_per_main_stage=5*160*114,
                 all_arm_paired_sequences=sum(counts),matching_later_sets_checked=unchanged,
                 verified_checkpoints=10,verified_feature_files=sum(c['verified_feature_files'] for c in checks),
                 max_archived_logit_error=max(c['max_archived_logit_error'] for c in checks),
                 archived_decisions_checked=sum(c['archived_decisions_checked'] for c in checks),
                 archived_decision_mismatches=sum(c['archived_decision_mismatches'] for c in checks),
                 native_checks_against_previous_replay=sum(c['native_continuation_actions_checked'] for c in checks),
                 native_disagreements=sum(c['native_continuation_disagreements'] for c in checks),
                 double_precision_sampled_contexts=scalar_rows,double_precision_scores_checked=scalar_rows*len(SCENES),
                 max_scalar_score_error=score_err,double_precision_choices_checked=choice_checks,
                 double_precision_argmax_disagreements=diff,max_value_regret=regret)
    assert regret<1e-4 and score_err<1e-4 and receipt['native_disagreements']==0
    (out/'VALIDATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('archives','models','out'):p.add_argument(s,type=Path)
    a=p.parse_args();audit(a.archives,a.models,a.out)
