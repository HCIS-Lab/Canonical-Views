"""Describe type-mixture and within-type components of existing E27/E29 selections.

No model execution. This is an accounting decomposition, not causal mediation.
"""
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

from collections import defaultdict, Counter
import csv, gzip, io, json, tarfile, statistics, hashlib

import os

STUDY_DATA_DIR = Path(os.environ.get("CANONICAL_VIEWS_DATA", Path(__file__).resolve().parents[3] / "data")).expanduser()


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PREV = ARCHIVE_ROOT / 'revision_2026-11-07_learned_bias/analysis_shape'
ARCHIVE = Path(str(STUDY_DATA_DIR / "compare/paper_e30_verified_seed0_20261005/results_to_return.tar.gz"))
BANK = ARCHIVE_ROOT / 'audit_2026-09-22_selection_scope/code/paper_selection_descriptor_bank.csv.gz'
METRICS = ['ellipse_aspect_ratio', 'bilateral_symmetry', 'edge_entropy']
TYPES = ['expanded', 'expanded-like', 'foreshortened', 'foreshortened-like', 'remainder']
COND = ['free', 'no_expanded']
mean = statistics.mean
read = lambda b: list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
norm = lambda t: t.replace('_','-')

def save(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

bank=read(gzip.decompress(BANK.read_bytes()))
bank_by_key={(int(r['class_idx']),r['instance_id'],r['filename']):r for r in bank}
with tarfile.open(ARCHIVE,'r:gz') as z:
    def member(n): return read(gzip.decompress(z.extractfile(n).read()))
    images=member('paper_crossover_inputs/test_images.csv.gz')
    episodes={(s,c):member(f'paper_crossover_inputs/seed{s}_{c}_episodes.csv.gz') for s in range(3) for c in COND}

values,labels,by_obj={},{},defaultdict(list)
for r in images:
    obj=int(r['class_idx']),r['object_id'];key=(*obj,int(r['camera_index']))
    b=bank_by_key[(*obj,Path(r['relative_path']).name)]
    assert norm(r['view_type'])==norm(b['view_type'])
    values[key]=[float(b[m]) for m in METRICS];labels[key]=norm(r['view_type']);by_obj[obj].append(key)
assert len(values)==18240 and len(by_obj)==160

pools={};pool_types={};type_means={}
for obj,keys in by_obj.items():
    for c in COND:
        eligible=[k for k in keys if c=='free' or labels[k] not in TYPES[:2]]
        pools[c,obj]=eligible
        for t in TYPES:
            ks=[k for k in eligible if labels[k]==t]
            pool_types[c,obj,t]=ks
            if ks:type_means[c,obj,t]=[mean(values[k][j] for k in ks) for j in range(3)]

old=read((PREV/'per_object.csv').read_bytes())
old={(int(r['seed']),r['condition'],int(r['class_idx']),r['object_id']):r for r in old}
decomp=[];typerecords=[];objects=[];maxerr=0.;frequency_total=0;sensitivity=[]
for s in range(3):
    ep={}
    for c in COND:
        rows=[r for r in episodes[s,c] if int(r['epoch'])==100 and r['split']=='test']
        ep[c]={(int(r['class_idx']),r['object_id'],int(r['initial_camera'])):r for r in rows}
        assert len(ep[c])==len(rows)
    common=sorted(set(ep['free']) & set(ep['no_expanded']))
    assert len(common)==14678
    for c in COND:
        freq=defaultdict(Counter)
        ref_excluding_initial=defaultdict(lambda:[0.,0.,0.,0])
        for ctx in common:
            cams=[int(x) for x in ep[c][ctx]['selected_cameras'].split(';')]
            assert len(cams)==5 and len(set(cams))==5 and ctx[-1] not in cams
            for cam in cams:
                key=(*ctx[:2],cam);assert key in pools[c,ctx[:2]]
                freq[ctx[:2]][key]+=1
            ntype=Counter(labels[(*ctx[:2],cam)] for cam in cams)
            init=(*ctx[:2],ctx[-1]);initial_type=labels[init]
            dest=ref_excluding_initial[ctx[:2]];dest[3]+=1
            for t,n in ntype.items():
                nt=len(pool_types[c,ctx[:2],t]);den=nt-int(t==initial_type)
                assert den>=n
                for j in range(3):
                    mu=type_means[c,ctx[:2],t][j]
                    if t==initial_type:mu=(nt*mu-values[init][j])/den
                    dest[j]+=n*mu/5
        assert sum(sum(f.values()) for f in freq.values())==73390
        frequency_total+=73390
        for obj,f in freq.items():
            total=sum(f.values());ks=pools[c,obj]
            sel=[sum(values[k][j]*n for k,n in f.items())/total for j in range(3)]
            pool=[mean(values[k][j] for k in ks) for j in range(3)]
            ref=[0.,0.,0.]
            for t in TYPES:
                tk=pool_types[c,obj,t];n=sum(v for k,v in f.items() if labels[k]==t)
                p=n/total;q=len(tk)/len(ks)
                row=dict(seed=s,condition=c,class_idx=obj[0],object_id=obj[1],view_type=t,selected_share=p,pool_share=q,pool_count=len(tk),selected_count=n)
                for j,m in enumerate(METRICS):
                    mu=type_means[c,obj,t][j] if tk else 0.
                    a=sum(values[k][j]*v for k,v in f.items() if labels[k]==t)/total
                    ref[j]+=p*mu
                    row['pool_'+m]=mu if tk else ''
                    row['selected_type_mean_'+m]=a/p if p else ''
                    row['mixture_component_'+m]=(p-q)*mu
                    row['within_component_'+m]=a-p*mu
                typerecords.append(row)
            for j,m in enumerate(METRICS):
                target=float(old[(s,c,*obj)]['selected_'+m]);maxerr=max(maxerr,abs(sel[j]-target))
                assert abs(sel[j]-target)<1e-12
                objects.append(dict(seed=s,condition=c,class_idx=obj[0],object_id=obj[1],metric=m,selected=sel[j],pool=pool[j],same_type_random=ref[j],total_difference=sel[j]-pool[j],mixture_component=ref[j]-pool[j],within_component=sel[j]-ref[j]))
        for m in METRICS:
            rs=[r for r in objects if r['seed']==s and r['condition']==c and r['metric']==m]
            d=dict(seed=s,condition=c,metric=m)
            for k in ['selected','pool','same_type_random','total_difference','mixture_component','within_component']:d[k]=mean(r[k] for r in rs)
            assert abs(d['total_difference']-d['mixture_component']-d['within_component'])<1e-12
            decomp.append(d)
            j=METRICS.index(m)
            ref=mean(v[j]/v[3] for v in ref_excluding_initial.values())
            sensitivity.append(dict(seed=s,condition=c,metric=m,same_type_random_excluding_initial=ref,selected_minus_random_excluding_initial=d['selected']-ref,change_from_static_reference=ref-d['same_type_random']))

type_summary=[]
for c in COND:
    for s in range(3):
        for t in TYPES:
            rs=[r for r in typerecords if r['seed']==s and r['condition']==c and r['view_type']==t]
            d=dict(seed=s,condition=c,view_type=t)
            for k in ['selected_share','pool_share']+[p+m for m in METRICS for p in ['mixture_component_','within_component_']]:d[k]=mean(r[k] for r in rs)
            type_summary.append(d)

candidate_summary=[]
for t in TYPES:
    mu=[type_means['free',obj,t] for obj in by_obj if ('free',obj,t) in type_means]
    r=dict(view_type=t,objects_with_type=len(mu),candidate_count=sum(len(pool_types['free',obj,t]) for obj in by_obj))
    for j,m in enumerate(METRICS):r[m]=mean(v[j] for v in mu)
    candidate_summary.append(r)

summary={}
for c in COND:
    summary[c]={}
    for m in METRICS:
        rs=[r for r in decomp if r['condition']==c and r['metric']==m]
        summary[c][m]={k:mean(r[k] for r in rs) for k in ['selected','pool','same_type_random','total_difference','mixture_component','within_component']}
        summary[c][m]['per_seed']=[{k:r[k] for k in ['seed','total_difference','mixture_component','within_component']} for r in rs]

save('per_object_decomposition.csv',objects)
save('per_object_type_components.csv',typerecords)
save('per_run_decomposition.csv',decomp)
save('per_run_type_components.csv',type_summary)
save('candidate_type_means.csv',candidate_summary)
save('initial_exclusion_sensitivity.csv',sensitivity)
result=dict(status='passed',new_training=False,new_model_evaluation=False,scope='Descriptive explanation of existing shape comparison, authorized by current user request',source_archive=str(ARCHIVE),source_archive_sha256=sha(ARCHIVE),descriptor_bank=str(BANK),descriptor_sha256=sha(BANK),selected_observations=frequency_total,max_absolute_error_vs_independently_verified_object_means=maxerr,protocol='Same epoch100 objects and common initial cameras as previous comparison; five chosen images only. Within each object, selected-minus-eligible-pool mean is partitioned into type-mixture change and image choice within types. Uniform same-type expectation preserves observed type proportions. Average 160 objects then three seeds equally. An accounting identity, not causal mediation or time-resolved mechanism. Sensitivity removes the already-seen initial image from every random within-type expectation; each expected random set then has exactly the observed per-type counts without reusing the initial image.',summary=summary,candidate_type_means=candidate_summary,initial_image_exclusion_sensitivity=sensitivity)
(OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':result['status'],'max_validation_error':maxerr,'summary':summary,'candidate_type_means':candidate_summary},indent=2))
