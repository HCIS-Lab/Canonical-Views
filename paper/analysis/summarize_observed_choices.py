"""Summarize the rewards already logged for unrestricted training episodes."""
from pathlib import Path
import csv,gzip,io,hashlib,itertools,json,math,tarfile,sys
import pandas as pd
import numpy as np

def analyze(recovery,manifest,cameras,test_mapping,out):
    out.mkdir(parents=True, exist_ok=True)
    poses={}
    def pose(row):return tuple(float(row[k]) for k in ('elevation_deg','azimuth_deg','roll_deg'))
    with cameras.open() as f:
        for row in csv.DictReader(f):poses[pose(row)]=int(row['camera_index'])
    with gzip.open(test_mapping,'rt') as f:
        classes={row['category']:int(row['class_idx']) for row in csv.DictReader(f)}
    objects={}
    with gzip.open(manifest,'rt') as f:
        for row in csv.DictReader(f):
            if row['split']=='train' and row['included_by_current_paper_rule']=='1':
                key=(classes[row['category']],row['object_id'])
                obj=objects.setdefault(key,{})
                camera=poses[pose(row)]
                assert camera not in obj
                obj[camera]=(row['parser_view_type'].lower().replace('-','_') in ('expanded','expanded_like'),int(row['planar_flag']))
    assert len(objects)==800 and all(set(obj)==set(range(114)) for obj in objects.values())
    output=[];checks=[]
    for receipt in sorted(recovery.glob('job*_completion.json')):
        plan=json.loads(receipt.read_text());job=plan['job']
        if job['condition']!='free':continue
        seed=job['seed'];assert plan['training_complete']
        member=job['id']+'/strict_training_episodes.csv.gz'
        with tarfile.open(recovery/(receipt.name.replace('_completion.json','_results_to_return.tar.gz'))) as t:
            raw=t.extractfile(member).read()
        assert hashlib.sha256(raw).hexdigest()==plan['artifact_sha256'][member]
        keys=set();stats={}
        for row in csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)))):
            assert row['split']=='train'
            epoch=int(row['epoch']);key=(int(row['class_idx']),row['object_id']);entry=(epoch,*key)
            assert entry not in keys;keys.add(entry)
            cams=[int(c) for c in row['selected_cameras'].split(';')]
            start=int(row['initial_camera']);assert len(set([start,*cams]))==6
            table=objects[key];tags=[int(table[c][0]) for c in cams]
            assert sum(tags)==int(row['selected_expanded_family_count']) and table[start][0]==int(row['initial_expanded_family'])
            assert sum(table[c][1] for c in cams)==int(row['selected_planar_count'])
            probs=[float(row['initial_category_probability']),*map(float,row['step_category_probabilities'].split(';'))]
            gains=list(map(float,row['step_loss_reductions'].split(';')))
            for step,(label,gain) in enumerate(zip(tags,gains,strict=True),1):
                l0=-math.log(probs[step-1]);l1=-math.log(probs[step])
                assert abs(gain-(l0-l1))<2e-5,(gain,l0,l1)
                k=(epoch,step,label)
                agg=stats.setdefault(k,[0,0.,0.,0.,0.]);agg[0]+=1;agg[1]+=gain;agg[2]+=l0;agg[3]+=probs[step]-probs[step-1];agg[4]+=probs[step-1]
        assert len(keys)==plan['training_episodes']==80000
        assert set(itertools.product(range(1,101),objects))=={(ep,(c,k)) for ep,c,k in keys}
        for (ep,step,fam),z in sorted(stats.items()):output.append((seed,ep,step,fam,*z))
        checks.append(dict(run=seed,rows=len(keys),source_sha256=plan['artifact_sha256'][member]))
    assert sorted(z['run'] for z in checks)==[0,1,2]
    df=pd.DataFrame(output,columns=['seed','epoch','choice','expanded_family','n','sum_loss_reduction','sum_prior_loss','sum_probability_gain','sum_prior_probability'])
    df.to_csv(out/'observed_step_counts.csv',index=False)
    endpoints=[]
    for label,epochs in [('epoch 10',[10]),('epoch 100',[100]),('epochs 1 to 10',list(range(1,11))),('epochs 91 to 100',list(range(91,101)))]:
        d=df[df.epoch.isin(epochs)&(df.choice==5)].groupby(['seed','expanded_family']).sum(numeric_only=True)
        for (seed,fam),row in d.iterrows():endpoints.append([label,seed,fam,int(row.n),*(row[k]/row.n for k in ['sum_loss_reduction','sum_prior_loss','sum_probability_gain','sum_prior_probability'])])
    x=pd.DataFrame(endpoints,columns=['window','seed','expanded_family','n','loss_reduction','prior_loss','probability_gain','prior_probability']);x.to_csv(out/'observed_endpoints.csv',index=False);print(x.to_string(index=False))
    print(x.groupby(['window','expanded_family'])[['loss_reduction','prior_loss','probability_gain']].mean().round(6))
    (out/'observed_sources.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':analyze(*(Path(p) for p in sys.argv[1:]))
