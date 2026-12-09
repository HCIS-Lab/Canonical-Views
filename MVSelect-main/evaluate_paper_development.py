#!/usr/bin/env python3
"""E22: fixed-image/context evaluation across original-model checkpoints.

No training. Uses actual complete category vectors; outcome-independent contexts.
Geometric stability proxy is learned-feature variation on the existing grid, not
visible-surface overlap or a replication of a 5-degree optical-flow experiment.
"""
import argparse,csv,gzip,json,math,random,shutil,tarfile
from pathlib import Path
from evaluate_paper_context import sha,paths_for,make_model,load_model,features,metrics,family,DATA
HERE=Path(__file__).resolve().parent

def checkpoint_spec(reg,seed,epoch):
    src=reg['sources'][str(seed)]
    if str(epoch) in src['checkpoints']:return src['checkpoints'][str(epoch)]
    # Derive an intermediate checkpoint from the verified same-run folder, then
    # require its hash in that run's archived training plan. Never guess a hash.
    base=Path(src['checkpoints']['100']['relative_path'])
    relative=base.with_name(f'model_e{epoch}.pth')
    plan=HERE/Path(*base.parts[:2])/'training_plan.json'
    p=json.loads(plan.read_text());matches=[]
    for job in p['jobs']:
        for ck in job.get('checkpoints',[]):
            if ck['path'].endswith(str(relative)):matches.append(ck)
    if len(matches)!=1:raise ValueError(f'Missing unique recorded hash for {relative} in {plan}')
    return dict(relative_path=str(relative),sha256=matches[0]['sha256'])

def camera_index(path,pose):
    a=path.stem.split('_');return pose['_'.join(str(float(v[1:])) for v in a[2:5])]

def camera_vectors(paths):
    import numpy as np
    out=[]
    for p in paths:
        a=p.stem.split('_');e,z=map(math.radians,[float(a[2][1:]),float(a[3][1:])])
        out.append([math.cos(e)*math.sin(z),math.sin(e),math.cos(e)*math.cos(z)])
    return np.asarray(out)

def fixed_contexts(key,n,count):
    return [sorted(random.Random(f'E22-v1|{key}|{i}').sample(range(n),4)) for i in range(count)]

def q_values(selector,pooled,observed):
    emb=selector.emb_branch(observed.float() @ selector.cam_emb)
    visual=selector.feat_branch(pooled[:,:,None,None]).amax(dim=[2,3])
    return selector.value_head(emb+visual)

def evaluate_object(torch,model,selector,f,y,contexts,angles):
    """All candidate additions, exact two-choice completion from four images."""
    import numpy as np
    n,c=f.shape;rows=[];zs=[];context_logits=[];completed_logits=[];next_cameras=[]
    single=model.classifier(f);sp,sl,sy=metrics(np,single.cpu().numpy(),y)
    normal=torch.nn.functional.normalize(f,dim=1)
    cosine=(normal@normal.T).cpu().numpy()
    order=np.argsort(angles+np.eye(n)*100,axis=1)[:,:4]
    stability=np.asarray([np.mean((1-cosine[i,order[i]])/np.maximum(angles[i,order[i]]**2,1e-12)) for i in range(n)])
    for k,ctx in enumerate(contexts):
        ids=[i for i in range(n) if i not in ctx]
        pooled=f[ctx].amax(0); z0=model.classifier(pooled[None]);p0,l0,_=metrics(np,z0.cpu().numpy(),y)
        augmented=torch.maximum(f[ids],pooled)
        z1=model.classifier(augmented);p1,l1,pred=metrics(np,z1.cpu().numpy(),y)
        observed=torch.zeros(1,n,dtype=torch.bool,device=f.device);observed[:,ctx]=True
        q=q_values(selector,pooled[None],observed)[0]
        # Four already observed images leave two choices in the six-input policy.
        # Force this candidate first, then take the model's greedy legal choice.
        nextobserved=observed.expand(len(ids),-1).clone()
        nextobserved[torch.arange(len(ids),device=f.device),torch.tensor(ids,device=f.device)]=True
        qnext=q_values(selector,augmented,nextobserved).masked_fill(nextobserved,-torch.inf)
        nextids=qnext.argmax(1)
        z2=model.classifier(torch.maximum(augmented,f[nextids]));_,l2,_=metrics(np,z2.cpu().numpy(),y)
        novelty=(f[ids]-pooled).clamp(min=0)
        ratio=(novelty.sum(1)/f[ids].abs().sum(1).clamp(min=1e-12)).cpu().numpy()
        changed=(novelty>0).float().mean(1).cpu().numpy()
        qnp=q.cpu().numpy()
        for j,i in enumerate(ids):
            rows.append(dict(context_id=k,candidate_camera=i,next_camera=int(nextids[j]),single_probability=float(sp[i]),single_loss=float(sl[i]),
                context_probability=float(p0[0]),context_loss=float(l0[0]),added_probability=float(p1[j]),added_loss=float(l1[j]),prediction=int(pred[j]),
                probability_gain=float(p1[j]-p0[0]),loss_reduction=float(l0[0]-l1[j]),
                discounted_two_choice_return=float(l0[0]-l1[j]+.99*(l1[j]-l2[j])),q_value=float(qnp[i]),
                newly_supplied_feature_fraction=float(ratio[j]),changed_feature_coordinate_fraction=float(changed[j]),
                feature_instability_per_radian_squared=float(stability[i]),neighbor_mean_angle_degrees=float(np.degrees(angles[i,order[i]]).mean())))
        zs.append(z1.cpu().numpy());context_logits.append(z0.cpu().numpy()[0])
        completed_logits.append(z2.cpu().numpy());next_cameras.append(nextids.cpu().numpy())
    saved=dict(single_logits=single.cpu().numpy(),context_logits=np.asarray(context_logits),added_logits=np.asarray(zs),
               contexts=np.asarray(contexts),completed_logits=np.asarray(completed_logits),next_cameras=np.asarray(next_cameras),candidate_cameras=np.asarray([[i for i in range(n) if i not in ctx] for ctx in contexts]),
               neighbor_cameras=order,neighbor_angles_radians=np.take_along_axis(angles,order,axis=1),features=f.cpu().numpy())
    return rows,saved

def package(out,plan):
    (out/'evaluation_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with tarfile.open(out/'results_to_return.tar.gz','w:gz') as tf:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!='results_to_return.tar.gz':tf.add(p,arcname=str(p.relative_to(out)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-seed',type=int,choices=range(5),required=True)
    p.add_argument('--epochs',type=int,nargs='+',default=[10,30,60,100]);p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--contexts',type=int,default=10)
    p.add_argument('--data-root',type=Path,default=DATA);p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.output.exists():p.error('Use a fresh output folder; no previous output is overwritten')
    if sorted(set(a.epochs))!=a.epochs or not set(a.epochs)<=set(range(10,101,10)):p.error('Unique increasing saved epochs 10–100 required')
    if a.batch_size<1 or a.contexts<2:p.error('Positive batch size and at least two contexts required')
    reg=json.loads((HERE/'paper_mechanism_assets/registry.json').read_text());jobs=[]
    for ep in a.epochs:
        spec=checkpoint_spec(reg,a.source_seed,ep);path=HERE/spec['relative_path']
        if not path.exists() or sha(path)!=spec['sha256']:raise ValueError(f'Missing/wrong checkpoint: {path}')
        jobs.append(dict(epoch=ep,checkpoint=str(path),sha256=spec['sha256']))
    items=list(csv.DictReader((HERE/'paper_test_instances.csv').open()))
    if len(items)!=160 or len({(x['category'],x['object_id']) for x in items})!=160:raise ValueError('Expected exact core 160-object manifest')
    pose=json.loads((HERE/'paper_pose_table.json').read_text());mapping={}
    for item in items:
        key=item['category']+'/'+item['object_id'];paths=sorted(paths_for(item,a.data_root),key=lambda x:camera_index(x,pose))
        if [camera_index(x,pose) for x in paths]!=list(range(114)):raise ValueError('Camera-index mismatch')
        mapping[key]=paths
    if not a.execute:print(json.dumps(dict(preflight='passed',new_training=False,jobs=jobs,objects=160,contexts=a.contexts),indent=2));return
    import torch,numpy as np
    from src.models.mvselect import CamSelect
    device=torch.device(f'cuda:{a.gpu_id}');torch.cuda.set_device(device);torch.ones(1,device=device).sum().item()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=a.output.resolve();out.mkdir(parents=True);(out/'vectors').mkdir();(out/'source').mkdir()
    for name in ['evaluate_paper_development.py','evaluate_paper_context.py','paper_pose_table.json','paper_test_instances.csv']:
        shutil.copy2(HERE/name,out/'source'/name)
    shutil.copy2(HERE/'src/models/mvselect.py',out/'source/mvselect.py')
    plan=dict(protocol='E22_v1',completed=False,new_training=False,source_seed=a.source_seed,jobs=jobs,
              settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
              analysis_units='source runs and shared objects; candidate additions are repeated measurements',
              primary_contrast='epoch-100 minus epoch-10 change in expanded-family versus other-candidate added value; fixed four-image contexts',
              scope='Frozen-checkpoint inference on held-out objects; no training-mode reward reconstruction or visible-surface causality claim',
              stability='learned feature change over four nearest actual camera directions on the existing grid, angle-normalized; not optical flow',
              source_sha256={x.name:sha(x) for x in (out/'source').iterdir()})
    model,transform=make_model(torch,device);selector=CamSelect(114,512,aggregation='max').to(device).eval()
    counts=0
    try:
        with (out/'images.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['category','object_id','camera','filename','sha256'])
            for item in items:
                paths=mapping[item['category']+'/'+item['object_id']]
                for i,path in enumerate(paths):w.writerow([item['category'],item['object_id'],i,path.name,sha(path)])
        with torch.inference_mode(),gzip.open(out/'context_results.csv.gz','wt',newline='') as f:
            writer=None
            for job in jobs:
                load_model(torch,model,job['checkpoint'])
                state=torch.load(job['checkpoint'],map_location='cpu',weights_only=True)
                selector.load_state_dict({k[len('select_module.'):]:v for k,v in state.items() if k.startswith('select_module.')},strict=True)
                for item in items:
                    key=item['category']+'/'+item['object_id'];paths=mapping[key];y=int(item['class_idx'])
                    feats=features(torch,model,paths,transform,device,a.batch_size)
                    v=camera_vectors(paths);angles=np.arccos(np.clip(v@v.T,-1,1))
                    contexts=fixed_contexts(key,114,a.contexts)
                    rows,arrays=evaluate_object(torch,model,selector,feats,y,contexts,angles)
                    for r in rows:
                        i=r['candidate_camera'];r.update(source_seed=a.source_seed,epoch=job['epoch'],object_id=item['object_id'],class_idx=y,
                            filename=paths[i].name,family=family(paths[i].name),planar_flag=int('planar' in paths[i].name),context_cameras=' '.join(map(str,contexts[r['context_id']])))
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
                    writer.writerows(rows);counts+=len(rows)
                    np.savez_compressed(out/'vectors'/f'epoch{job["epoch"]}_class{y}_{item["object_id"]}.npz',**arrays)
                print(f'Completed source {a.source_seed}, epoch {job["epoch"]}; rows {counts}',flush=True)
        if counts!=len(jobs)*160*a.contexts*110:raise RuntimeError('Incomplete comparison grid')
        plan.update(completed=True,rows=counts)
    except Exception as err:plan['error']=repr(err);raise
    finally:package(out,plan);print(f'Return {out}/results_to_return.tar.gz')
if __name__=='__main__':main()
