"""Evaluate early interventions and exchange the continuations on held-out objects."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

PREVIOUS = Path(__file__).resolve().parents[1] / 'analysis_2026-11-30_held_out_choices'
sys.path.insert(0, str(PREVIOUS))
from evaluate import CAMERAS, digest, linear, load_object, outcomes, read_images, sequences, weights

EPOCHS = (10, 100)
# (intervention choice position, evaluator checkpoint, checkpoint ranking the pair; 0=uniform)
ARMS = [(1,10,10), (1,100,100), (3,10,10), (3,100,100),
        (1,100,10), (1,10,100), (1,10,0), (1,100,0)]
ROWS = np.arange(CAMERAS)
SCENES = ('prefix','early_E','early_O','E_tailE','E_tailO','O_tailE','O_tailO',
          'prefix_tailE','prefix_tailO','E_blind','O_blind','E_native','O_native')
OUTCOMES = ('probability','loss','correct')
ROUTES = ('E','O','blind','E_native','O_native')


def state(features, prefix):
    seen = np.zeros((len(prefix), CAMERAS), dtype=bool)
    seen[ROWS[:,None],prefix] = True
    assert (seen.sum(1)==prefix.shape[1]).all()
    return seen,features[prefix].max(axis=1)


def qvalues(seen, pooled, w):
    pose = np.maximum(linear(seen.astype(np.float32) @ w['cam_emb'], w, 'emb_branch.0'), 0)
    visual = np.maximum(linear(pooled, w, 'feat_branch.0'), 0)
    return linear(pose + visual, w, 'value_head')


def take_pair(f, prefix, fam, w):
    seen, pooled = state(f, prefix)
    q = qvalues(seen,pooled,w)
    return np.stack([np.where(~seen & mask, q, -np.inf).argmax(1) for mask in (fam,~fam)],axis=1)


def uniform_pair(prefix, fam, oid):
    seed = int.from_bytes(hashlib.sha256(('E32|'+oid).encode()).digest()[:8],'big')
    rng = np.random.default_rng(seed)
    allowed = np.ones((CAMERAS,CAMERAS),bool)
    allowed[ROWS[:,None],prefix]=False
    return np.array([[rng.choice(np.flatnonzero(row & mask)) for mask in (fam,~fam)] for row in allowed])


def roll(f, w, prefix, blocked, length):
    seen, pooled = state(f, prefix)
    trail = []
    for _ in range(length):
        legal = ~seen & ~blocked
        cam = np.where(legal,qvalues(seen,pooled,w),-np.inf).argmax(1)
        assert legal[ROWS,cam].all()
        trail.append(cam)
        seen[ROWS,cam]=True
        pooled=np.maximum(pooled,f[cam])
    return np.stack(trail,axis=1)


def intervene(f,w,target,prefix,pair,length):
    ep,op = [np.column_stack((prefix,pair[:,k])) for k in (0,1)]
    blocked=np.zeros((CAMERAS,CAMERAS),bool)
    blocked[ROWS[:,None],pair]=True
    native=np.zeros_like(blocked)
    tails=[roll(f,w,ctx,blocked,length) for ctx in (ep,op,prefix)]
    # Keeping the unobserved alternate camera legal gives the native policy continuation.
    tails.extend(roll(f,w,ctx,native,length) for ctx in (ep,op))
    te,to,tb,ne,no=tails
    def evaluate(ctx,tail=None):
        cams=ctx if tail is None else np.column_stack((ctx,tail))
        assert (np.diff(np.sort(cams,axis=1),axis=1)!=0).all()
        logits=linear(f[cams].max(axis=1),w,'classifier')
        return np.stack(outcomes(logits,target),axis=1)
    scores=np.stack([evaluate(prefix),evaluate(ep),evaluate(op),evaluate(ep,te),evaluate(ep,to),
                     evaluate(op,te),evaluate(op,to),evaluate(prefix,te),evaluate(prefix,to),
                     evaluate(ep,tb),evaluate(op,tb),evaluate(ep,ne),evaluate(op,no)],axis=1)
    return scores, np.stack(tails,axis=1).astype(np.uint8)


def evaluate_run(archives, model_root, out, seed):
    src=archives/f'paper_e22_seed{seed}_20260920'
    plan=json.loads((src/'evaluation_plan.json').read_text())
    receipts={x['file']:x['sha256'] for x in json.loads((src/'RECEIVED_FILES.json').read_text())['files']}
    for name in ['evaluation_plan.json','images.csv','source/paper_test_instances.csv','source/paper_pose_table.json']:
        assert digest((src/name).read_bytes())==receipts[name]
    assert plan['completed'] and plan['source_seed']==seed
    w={};hashes={}
    for job in plan['jobs']:
        ep=job['epoch']
        if ep in EPOCHS:
            raw=(model_root/job['checkpoint'].split('MVSelect-main/')[1]).read_bytes()
            hashes[ep]=digest(raw);assert hashes[ep]==job['sha256']
            w[ep]=weights(raw)
    with (src/'source/paper_test_instances.csv').open() as h:items=list(csv.DictReader(h))
    groups=read_images(src,items)
    with np.load(PREVIOUS/f'results/run{seed}.npz') as z:
        assert z['object_ids'].tolist()==[x['object_id'] for x in items]
        ordered=z['sequences'][:,[0,3]]
    n=len(items)
    assert n==160
    scores=np.empty((n,len(ARMS),CAMERAS,len(SCENES),len(OUTCOMES)),np.float64)
    tails=np.full((n,len(ARMS),CAMERAS,len(ROUTES),4),255,np.uint8)
    pairs=np.empty((n,len(ARMS),CAMERAS,2),np.uint8)
    natural_expanded=np.empty((n,len(ARMS),CAMERAS),bool)
    err=0.;mismatch=0;native_checks=0;native_diff=0;native_pool_checks=0
    for i,item in enumerate(items):
        oid=item['object_id'];target=int(item['class_idx']);fam=np.array(groups[item['category'],oid]);f={}
        for j,ep in enumerate(EPOCHS):
            f[ep],res,mis=load_object(src,receipts,ep,target,oid,w[ep])
            err=max(err,res);mismatch+=mis
            assert np.array_equal(sequences(f[ep],w[ep]),ordered[i,j])
        for a,(pos,epoch,pair_source) in enumerate(ARMS):
            seq=ordered[i,EPOCHS.index(epoch)]
            prefix=seq[:,:pos]
            pair=(take_pair(f[pair_source],prefix,fam,w[pair_source]) if pair_source
                  else uniform_pair(prefix,fam,item['category']+'/'+oid))
            assert fam[pair[:,0]].all() and not fam[pair[:,1]].any()
            assert not (prefix[:,:,None]==pair[:,None,:]).any()
            length=5-pos
            sc,trail=intervene(f[epoch],w[epoch],target,prefix,pair,length)
            pairs[i,a]=pair
            scores[i,a]=sc
            tails[i,a,:,:,:length]=trail
            natural_expanded[i,a]=fam[seq[:,pos]]
            if epoch==pair_source:
                chosen=np.where(natural_expanded[i,a],0,1)
                assert (pair[ROWS,chosen]==seq[:,pos]).all()
                native_checks+=CAMERAS*length
                native_diff+=int(np.sum(trail[ROWS,3+chosen]!=seq[:,pos+1:]))
            for branch in (0,1):
                # If the native policy never requests the disallowed alternate,
                # blocking it cannot change any choice.
                eligible=(trail[:,3+branch]!=pair[:,1-branch,None]).all(1)
                native_pool_checks+=int(eligible.sum())
                assert np.array_equal(trail[eligible,branch],trail[eligible,3+branch])
        for a,b in [(0,4),(1,5),(6,7)]:assert np.array_equal(pairs[i,a],pairs[i,b])
    assert np.isfinite(scores).all()
    dest=out/f'run{seed}.npz'
    np.savez_compressed(dest,scores=scores,tails=tails,pairs=pairs,natural_expanded=natural_expanded,
                        arms=ARMS,scenes=SCENES,outcomes=OUTCOMES,routes=ROUTES,
                        object_ids=[x['object_id'] for x in items],categories=[int(x['class_idx']) for x in items])
    receipt=dict(seed=seed,checkpoint_hashes=hashes,verified_feature_files=n*2,max_archived_logit_error=err,
                 archived_decisions_checked=n*2*110,archived_decision_mismatches=mismatch,
                 native_continuation_actions_checked=native_checks,native_continuation_disagreements=native_diff,
                 identical_common_native_paths_when_alternative_unused=native_pool_checks,
                 output_sha256=digest(dest.read_bytes()))
    (out/f'validation{seed}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Completed run',seed,receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['archives','model_root','out']:parser.add_argument(arg,type=Path)
    parser.add_argument('seeds',nargs='+',type=int,choices=range(5))
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for seed in a.seeds:evaluate_run(a.archives,a.model_root,a.out,seed)
