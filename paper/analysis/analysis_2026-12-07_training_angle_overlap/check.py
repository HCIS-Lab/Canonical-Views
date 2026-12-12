"""Audit the actual training sets and endpoint predictions of the recognition models in Supplementary Fig. 1 (Note 5)."""
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

from statistics import mean

out = Path(__file__).resolve().parent
root = out.parent
source = ARCHIVE_ROOT / 'audit_2026-09-16_e18/received'
conditions = ('early', 'late', 'late_cluster', 'late_spread', 'random_fixed')
run_rows, cat_rows, inputs = [], [], {}
test_hashes = set()

def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def read_camera(name):
    f = Path(name).stem.split('_')
    return tuple(float(v[1:]) for v in f[2:5])

def overlap(groups):
    counts = [Counter(angle for angles in group for angle in angles) for group in groups]
    total = sum(counts, Counter())
    total_overlap = sum(math.comb(n, 2) for n in total.values())
    same = [sum(math.comb(n, 2) for n in group.values()) for group in counts]
    between = (total_overlap - sum(same))/(math.comb(160,2)-32*10)
    # Direct intersection calculation verifies the multiplicity-based measure.
    for group, x in zip(groups,same):
        assert sum(len(a & b) for a,b in itertools.combinations(group,2)) == x
    return [x/10 for x in same], between, [max(group.values()) for group in counts]

for folder in sorted(source.glob('job*')):
    plan = json.loads((folder/'run_plan.json').read_text())
    s, t = plan['source_seed'], plan['recipient_seed']
    assert plan['completed'] and plan['scientific_result'] and not plan['software_smoke_test']
    with gzip.open(folder/'input_manifest.json.gz','rt') as f:
        m = json.load(f)
    train=m['train_objects']; test=m['endpoint_objects']
    test_hashes.add(plan['endpoint_viewsets_sha256'])
    assert len(train)==160 and len(test)==96 and canonical(train)==plan['training_design_sha256']
    ids={o['object_id']:o['class_idx'] for o in test}
    assert set(ids).isdisjoint(o['object_id'] for o in train)
    assert set(Counter(ids.values()).values())=={3}
    with (folder/'endpoint_predictions.csv').open() as f:
        scores = defaultdict(dict)
        for z in csv.DictReader(f):
            if int(z['epoch']) != 100 or z['condition'] not in conditions:
                continue
            oid=z['object_id']; cat=int(z['class_idx']); assert ids[oid]==cat
            cell=scores[int(z['stage']),z['condition']]
            k=oid,int(z['repeat']); assert k not in cell
            cell[k]=int(z['correct'])
    inputs[folder.name]={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in
                         ['run_plan.json','input_manifest.json.gz','endpoint_predictions.csv']}
    for cond in conditions:
        groups=[[] for _ in range(32)]
        for obj in train:
            cameras=set(map(read_camera,obj['sets'][cond]))
            assert len(cameras)==5 and set(obj['sets'][cond]).issubset(obj['candidates'])
            if cond in ('late_cluster','late_spread'):
                assert obj['set_statistics'][cond]['family_counts']==obj['set_statistics']['late']['family_counts']
            groups[obj['class_idx']].append(cameras)
        assert list(map(len,groups)) == [5]*32
        within,between,max_objects=overlap(groups)
        for c, x in enumerate(within):
            cat_rows.append(dict(source=s,recipient=t,condition=cond,category=c,mean_shared=x,max_objects_sharing=max_objects[c]))
        for stage in (0,30):
            score=scores[stage,cond]
            assert set(score)==set(itertools.product(ids,range(3)))
            run_rows.append(dict(source=s,recipient=t,condition=cond,stage=stage,
                                 same_category=mean(within),different_categories=between,
                                 accuracy=100*mean(score.values())))
assert len(inputs)==15 and len(test_hashes)==1 and len(run_rows)==150
for name,rows in [('run_summary.csv',run_rows),('training_sharing_by_category.csv',cat_rows)]:
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

report = {}
for c in conditions:
    rows=[r for r in run_rows if r['condition']==c]
    report[c]=dict(within=mean(r['same_category'] for r in rows),between=mean(r['different_categories'] for r in rows),
                   novice_acc=mean(r['accuracy'] for r in rows if r['stage']==0),experienced_acc=mean(r['accuracy'] for r in rows if r['stage']==30))
for c in ('late_cluster','late_spread'):
    pairs=[(a,b) for a in run_rows for b in run_rows if a['condition']==c and b['condition']=='late' and
           (a['source'],a['recipient'],a['stage'])==(b['source'],b['recipient'],b['stage']) and a['stage']==0]
    assert len(pairs)==15 and all(a['same_category']<b['same_category'] for a,b in pairs)
    gains=[mean(a['accuracy']-b['accuracy'] for a,b in pairs if a['source']==s) for s in range(5)]
    assert min(gains)>0
    report[c]['novice_gain_by_source']=gains
random=[r for r in cat_rows if r['condition']=='random_fixed']
report['random_range']=[min(r['mean_shared'] for r in random),max(r['mean_shared'] for r in random)]
report['random_max_objects']=max(r['max_objects_sharing'] for r in random)
(out/'receipt.json').write_text(json.dumps(dict(summary=report,input_hashes=inputs,common_endpoint_hash=test_hashes.pop(),
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),out/'run_summary.csv',out/'training_sharing_by_category.csv']},
    **{'new_training':False,'model_inference':False,'scope':'Descriptive audit of an existing training intervention'}),indent=2)+'\n')
print(json.dumps(report, indent=2))
