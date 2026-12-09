"""Score identical policy-ranked cameras alone and with their common initial image."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()


import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARCH = ARCHIVE_ROOT / 'audit_2026-09-21_e22_e23/received'
GUIDANCE = ROOT / 'analysis_2026-11-30_earlier_view_guidance'
sys.path.insert(0, str(GUIDANCE))
from evaluate_guidance import take_pair
from evaluate import weights, outcomes, linear, read_images

# Each pair was ranked after its initial image. Preserve that ranking in both tests.
ARMS = [(10, 10), (100, 100), (100, 10), (10, 100)]  # (readout epoch, camera-ranking epoch)
METRICS = ('probability_pp', 'accuracy_pp', 'negative_loss_nats')
CONDITIONS = ('alone_expanded','alone_other','paired_expanded','paired_other',
              'gap_alone','gap_paired','change_with_initial')
def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def utility(logits, category):
    prob, loss, correct = outcomes(logits, category)
    return np.stack((100 * prob, 100 * correct, -loss), axis=-1)

def run(model_root, out):
    cells = np.empty((5, 160, 4, 7, 3))
    receipts, object_names, target_ids = [], None, None
    for seed in range(5):
        src = ARCH / f'paper_e22_seed{seed}_20260920'
        hashes = {r['file']:r['sha256'] for r in json.loads((src/'RECEIVED_FILES.json').read_text())['files']}
        for name in ('evaluation_plan.json','images.csv','source/paper_test_instances.csv','source/paper_pose_table.json'):
            assert sha((src/name).read_bytes()) == hashes[name]
        plan = json.loads((src/'evaluation_plan.json').read_text())
        assert plan['completed'] and plan['source_seed'] == seed
        with (src/'source/paper_test_instances.csv').open() as f:
            items = list(csv.DictReader(f))
        family = read_images(src, items)
        receipt = json.loads((GUIDANCE/f'results/validation{seed}.json').read_text())
        path = GUIDANCE/f'results/run{seed}.npz'
        assert sha(path.read_bytes()) == receipt['output_sha256']
        with np.load(path) as archive:
            ids, cats = archive['object_ids'].tolist(), archive['categories']
            assert ids == [i['object_id'] for i in items]
            assert np.array_equal(cats, [int(i['class_idx']) for i in items])
            scenes = list(archive['scenes'])
            assert list(archive['outcomes']) == ['probability','loss','correct']
            arms = [tuple(a) for a in archive['arms']]
            arm_ids = [arms.index((1,ep,rank)) for ep,rank in ARMS]
            pairs = archive['pairs'][:,arm_ids].astype(int)
            stored = archive['scores'][:,arm_ids,:]
        if seed == 0:
            object_names, target_ids = ids, cats
        assert ids == object_names and np.array_equal(cats,target_ids)
        assert np.array_equal(pairs[:,0],pairs[:,2]) and np.array_equal(pairs[:,1],pairs[:,3])
        w = {}
        for ep in (10,100):
            job = next(x for x in plan['jobs'] if x['epoch'] == ep)
            raw = (model_root/job['checkpoint'].split('MVSelect-main/')[1]).read_bytes()
            assert sha(raw) == job['sha256'] == receipt['checkpoint_hashes'][str(ep)]
            w[ep] = weights(raw)
        max_single_error, max_pair_error = 0., 0.
        starts = np.arange(114)
        for obj,item in enumerate(items):
            oid = ids[obj]; target = int(cats[obj]); fam = np.asarray(family[item['category'],oid])
            for ep in (10,100):
                name = f'vectors/epoch{ep}_class{target}_{oid}.npz'
                blob = (src/name).read_bytes()
                assert sha(blob) == hashes[name]
                with np.load(io.BytesIO(blob)) as bank:
                    features, logits = bank['features'], bank['single_logits']
                computed = linear(features,w[ep],'classifier')
                err = np.max(np.abs(computed-logits))
                assert err < 1e-4
                max_single_error = max(max_single_error,float(err))
                single = utility(logits,target)
                native = ARMS.index((ep,ep))
                assert np.array_equal(take_pair(features,starts[:,None],fam,w[ep]), pairs[obj,native])
                for arm,(readout,rank) in enumerate(ARMS):
                    if readout != ep:
                        continue
                    camera = pairs[obj,arm]
                    assert fam[camera[:,0]].all() and not fam[camera[:,1]].any() and not (camera==starts[:,None]).any()
                    alone = single[camera]
                    with_first = utility(linear(np.maximum(features[:,None,:],features[camera]),w[ep],'classifier'),target)
                    ref = stored[obj,arm][:,[scenes.index('early_E'),scenes.index('early_O')]]
                    ref = ref[:,:,[0,2,1]]*np.array([100,100,-1])
                    err = float(np.abs(ref-with_first).max())
                    assert err < .001 and np.array_equal(ref[:,:,1],with_first[:,:,1])
                    max_pair_error = max(max_pair_error,err)
                    alone_delta = alone[:,0]-alone[:,1]
                    paired_delta = with_first[:,0]-with_first[:,1]
                    cells[seed,obj,arm] = np.stack((alone[:,0],alone[:,1],with_first[:,0],with_first[:,1],
                                                    alone_delta,paired_delta,paired_delta-alone_delta)).mean(axis=1)
        receipts.append(dict(seed=seed,checkpoints=receipt['checkpoint_hashes'],E32_sha256=receipt['output_sha256'],
                             max_abs_single_logit_error=max_single_error,max_abs_paired_score_error=max_pair_error))
    assert np.isfinite(cells).all()
    labels = ['native_10','native_100','early_pair_at_100','late_pair_at_10']
    rows=[]
    for r,obj,arm in np.ndindex(cells.shape[:3]):
        rows.append([r,int(target_ids[obj]),object_names[obj],labels[arm],*cells[r,obj,arm].ravel()])
    fields=[c+'_'+m for c in CONDITIONS for m in METRICS]
    pd.DataFrame(rows,columns=['run','category','object','comparison',*fields]).to_csv(out/'object_estimates.csv.gz',index=False)
    for label,high,low in [('native_100_minus_10',1,0),('fixed_early_100_minus_10',2,0),('fixed_late_100_minus_10',1,3)]:
        cells = np.concatenate((cells,(cells[:,:,high]-cells[:,:,low])[:,:,None]),axis=2)
        labels.append(label)
    rng = np.random.default_rng(20261130)
    B=20000
    runs = rng.multinomial(5,[.2]*5,size=B)/5
    objects = np.zeros((B,160))
    for cat in range(32):
        group = target_ids == cat
        assert group.sum() == 5
        objects[:,group] = rng.multinomial(5,[.2]*5,size=B)/160
    samples = []
    for i in range(0,B,500):
        coeff = (runs[i:i+500,:,None]*objects[i:i+500,None,:]).reshape(-1,800)
        samples.append(coeff @ cells.reshape(800,-1))
    ci = np.quantile(np.concatenate(samples),[.025,.975],axis=0).reshape(2,*cells.shape[2:])
    means=cells.mean(axis=(0,1))
    summary = [[label,c,m,means[i,j,k],ci[0,i,j,k],ci[1,i,j,k]] for i,label in enumerate(labels)
               for j,c in enumerate(CONDITIONS) for k,m in enumerate(METRICS)]
    table = pd.DataFrame(summary,columns=['comparison','quantity','metric','estimate','lower95','upper95'])
    table.to_csv(out/'estimates.csv',index=False)
    by_run = cells.mean(axis=1)
    pd.DataFrame([[r,labels[i],*by_run[r,i].ravel()] for r,i in np.ndindex(by_run.shape[:2])],
                 columns=['run','comparison',*fields]).to_csv(out/'run_estimates.csv',index=False)
    audit=dict(runs=5,objects=160,starts=114,epochs=[10,100],primary_matched_pairs_per_checkpoint=5*160*114,
               all_candidate_scores_reproduced=True,bootstraps=B,bootstrap_seed=20261130,verified_runs=receipts,
               verified_feature_files=1600,new_training=False)
    (out/'receipt.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(table[table.comparison.isin(['native_10','native_100','native_100_minus_10']) &
                table.metric.eq('probability_pp')].round(3).to_string(index=False))
if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model_root',type=Path)
    run(p.parse_args().model_root,Path(__file__).resolve().parent)
