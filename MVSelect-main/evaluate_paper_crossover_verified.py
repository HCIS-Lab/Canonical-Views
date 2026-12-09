#!/usr/bin/env python3
"""E30 validation amendment: frozen saved-set re-evaluation with archived-code parity.

Historical failures remain failures. Exact full-data agreement with both the
archived implementation and the previous E30 own-set logits is required before
exchanging sets. No training, selector execution, changed sets, or overwritten runs.
"""
from pathlib import Path
import argparse
import io
import json
import os
import platform
import shutil
import socket
import tarfile
import traceback
import numpy as np
import evaluate_paper_crossover as e30
import diagnose_paper_crossover as diagnostic

HERE=Path(__file__).resolve().parent
PROTOCOL='E30_saved_set_crossover_full_archived_validation_v2'

def exact(a,b,description):
    a=np.asarray(a);b=np.asarray(b)
    e30.require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and np.array_equal(a,b),
                description+' differs; stop and return the diagnostic archive. No tolerance is adjustable.')

def verify_bundle(bundle=HERE):
    cfg=json.loads((Path(bundle)/'paper_crossover_completion.json').read_text())
    e30.require(cfg['protocol']==PROTOCOL,'Wrong completion protocol')
    for filename,digest in cfg['required_sources'].items():
        e30.require(e30.sha(Path(bundle)/filename)==digest,'Changed evaluation dependency: '+filename)
    diagnostic.verify_bundle(bundle)
    return cfg

def verify_diagnostic(repo_root,cfg):
    p=e30.safe_join(repo_root,cfg['diagnostic_archive'])
    e30.require(p.is_file(),'Missing received diagnostic archive: '+str(p))
    e30.require(e30.sha(p)==cfg['diagnostic_archive_sha256'],'Diagnostic archive hash differs')
    with tarfile.open(p) as t:
        plan=json.load(t.extractfile('diagnostic_plan.json'))
    e30.require(plan['completed'] and not plan['crossover_evaluated'],'Diagnostic did not complete')

def runtime_check(cfg,device):
    import torch,torchvision,PIL
    actual=dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
                pillow=PIL.__version__,numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    e30.require(actual==cfg['versions'],'Use the same hank3d environment as the diagnostic: '+str(actual))
    e30.require(torch.cuda.get_device_name(device)==cfg['device'],
                'Use an allocated '+cfg['device']+' GPU, as in the diagnostic; do not change precision to force a pass.')
    return actual

def score_archived(model,aggregate,features,sequences,device,starts=None):
    """Archived full zero-mask aggregation, original six-object head batches."""
    import torch
    output=[dict(starts=[],logits=[]) for _ in features]
    with torch.no_grad():
        for offset in range(0,len(features),6):
            indices=list(range(offset,min(offset+6,len(features))))
            feat=torch.stack([features[i] for i in indices]).to(device)
            for cam in range(114):
                active=[(b,oi) for b,oi in enumerate(indices) if cam in sequences[oi] and (starts is None or cam in starts[oi])]
                if not active:continue
                seq=[sequences[oi][cam] for b,oi in active]
                for row in seq:e30.require(len(row)==len(set(row))==6 and row[0]==cam,'Invalid saved set')
                ix=torch.tensor([b for b,oi in active],device=device)
                mask=torch.zeros(len(active),114,device=device,dtype=torch.bool)
                mask.scatter_(1,torch.tensor(seq,device=device),True)
                # Archived MVCNN retains singleton spatial dimensions after its
                # per-image pooling; aggregate_feat expects B,V,C,H,W.
                logits=model.get_output(aggregate(feat[ix,...,None,None],mask,'max')).float().cpu().numpy()
                e30.require(np.isfinite(logits).all(),'Nonfinite archived scores')
                for (_,oi),z in zip(active,logits):
                    output[oi]['starts'].append(cam);output[oi]['logits'].append(z)
    for r in output:
        r['starts']=np.asarray(r['starts'],dtype=np.int64);r['logits']=np.asarray(r['logits'],dtype=np.float32)
        e30.require(len(r['starts'])>0,'Empty object evaluation')
    return output

def check_predictions(a,b,label):
    e30.require(len(a)==len(b),'Object count differs: '+label)
    for oi,(x,y) in enumerate(zip(a,b)):
        exact(x['starts'],y['starts'],f'{label}, object {oi}: initial cameras')
        exact(x['logits'],y['logits'],f'{label}, object {oi}: all category scores')

def previous_own(previous,condition,n_objects):
    z=previous['predictions'];result=[]
    for oi in range(n_objects):
        use=(z['recognizer']==condition)&(z['object_index']==oi)
        e30.require(bool(use.any()),'Missing previously recorded own-set object')
        result.append(dict(starts=z['initial_camera'][use],logits=z['logits'][use]))
    return result

def encode_verified(data,model,encoder,device,data_root,prior,hashes,rows):
    import torch
    features=[]
    for offset in range(0,len(data['keys']),6):
        indices=list(range(offset,min(offset+6,len(data['keys']))))
        images=diagnostic.load_images(data,indices,data_root,prior['images'],hashes).to(device)
        with torch.no_grad():original,_=model.get_feat(images,None,1)
        with torch.inference_mode():reconstructed=encoder(images.flatten(0,1)).reshape(len(indices),114,512)
        e30.require(bool(torch.isfinite(original).all()) and torch.equal(original.flatten(2),reconstructed),
                    f'Image features differ from archived implementation in batch {offset//6}; no cross-over result is valid.')
        features.extend(original.detach().flatten(2).cpu().unbind(0))
        rows.append(dict(batch_index=offset//6,n_objects=len(indices),n_images=len(indices)*114,max_feature_difference=0.0))
        print(f'Verified archived image features: {offset+len(indices)}/{len(data["keys"])} objects',flush=True)
    return features

def write_common_sets(out,data):
    rows=[]
    for source in e30.CONDITIONS:
        for oi,(cat,obj) in enumerate(data['keys']):
            for cam in data['common'][oi]:
                seq=data['sequences'][source][oi][cam]
                rows.append(dict(seed=data['seed'],selection_source=source,object_index=oi,class_idx=cat,object_id=obj,
                    initial_camera=cam,six_cameras=';'.join(map(str,seq)),
                    expanded_family_images=sum(data['images'][oi][c]['view_type'] in ('expanded','expanded_like') for c in seq)))
    e30.write_rows(out/'common_input_sets.csv.gz',rows)

def execute(args,cfg,data,paths,prior):
    import torch
    torch.cuda.set_device(args.gpu_id);device=torch.device('cuda',args.gpu_id)
    torch.empty(1,device=device);versions=runtime_check(cfg,device)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    defaults=(torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark,
              torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    plan=dict(protocol=PROTOCOL,seed=data['seed'],epoch=100,completed=False,validation_passed=False,
        historical_reproduction_passed=False,archived_full_data_parity_passed=False,
        previous_e30_own_logits_reproduced_exactly=False,exchange_evaluated=False,
        new_training=False,selector_evaluated=False,object_batch_size=6,n_objects=len(data['keys']),
        n_common_initial_camera_trials=sum(map(len,data['common'])),versions=versions,
        device=torch.cuda.get_device_name(device),hostname=socket.gethostname(),logical_gpu=args.gpu_id,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        validation_basis='Explicit v2 amendment: exact full-data archived-code parity plus exact prior E30 own-logit reproduction. Historical aggregate checks retained separately.',
        limitation='Historical aggregate loss/accuracy discrepancies remain unexplained; these are new fixed-checkpoint measurements, not exact reproductions of old training evaluations.',
        primary='Category-loss difference between E29 and unrestricted image sets, compared between recognizers.',
        script_sha256=e30.sha(__file__),original_evaluator_sha256=e30.sha(e30.__file__),
        registry_sha256=e30.sha(HERE/'paper_crossover_registry.json'),
        checkpoint_sha256={k:e30.sha(v) for k,v in paths.items()},checkpoint_paths={k:str(v) for k,v in paths.items()},
        thresholds=data['registry']['reproduction_tolerances'],amendment=cfg,
        cudnn_deterministic=True,cudnn_benchmark=False,cudnn_allow_tf32=True,matmul_allow_tf32=False)
    hashes={};features={};models={};states={};heads={};own={};archived_own={};validation=[];parity=[]
    try:
        e30.write_json(out/'evaluation_plan.json',plan)
        for filename in ['evaluate_paper_crossover_verified.py','evaluate_paper_crossover.py','diagnose_paper_crossover.py',
                         'paper_crossover_completion.json','paper_crossover_diagnostic.json','paper_crossover_registry.json',
                         'E30_VALIDATION_AMENDMENT.md']:
            shutil.copy2(HERE/filename,out/filename)
        for directory in ['paper_crossover_inputs','paper_crossover_diagnostic_source']:
            shutil.copytree(HERE/directory,out/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        e30.write_rows(out/'object_index.csv',[dict(object_index=i,class_idx=c,object_id=o) for i,(c,o) in enumerate(data['keys'])])
        for condition in e30.CONDITIONS:
            model,aggregate,state=diagnostic.load_archived(paths[condition],device)
            encoder,head=e30.load_recognizer(paths[condition],device)
            rows=[]
            feat=encode_verified(data,model,encoder,device,args.data_root or Path(data['registry']['data_root']),prior,hashes,rows)
            parity.extend(dict(recognizer=condition,**r) for r in rows)
            e30.write_rows(out/'feature_parity.csv',parity)
            new=e30.score_saved_sets(feat,head,data['sequences'][condition],device)
            archived=score_archived(model,aggregate,feat,data['sequences'][condition],device)
            e30.save_predictions(out/f'{condition}_own_parity_logits.npz',
                {('e30','saved'):new,('archived','saved'):archived},data)
            check_predictions(new,archived,'E30 versus archived own-set scores')
            check_predictions(new,previous_own(prior,condition,len(data['keys'])),'Current versus previous E30 own-set scores')
            own[condition]=new;archived_own[condition]=archived
            features[condition]=feat;models[condition]=model;states[condition]=state;heads[condition]=head
            validation.extend(e30.validate_own(new,data['references'][condition],plan['thresholds'],condition))
            diagnostic.verify_state_unchanged(model,state)
            del encoder;torch.cuda.empty_cache()
        e30.write_rows(out/'reproduction_by_object.csv',validation)
        bad=[r for r in validation if not r['passed']]
        plan.update(historical_reproduction_passed=not bad,historical_failed_objects=len(bad),
                    previous_e30_own_logits_reproduced_exactly=True,own_set_archived_parity_passed=True)
        e30.write_json(out/'historical_validation_report.json',dict(passed=not bad,thresholds=plan['thresholds'],
            objects_checked=len(validation),failed_objects=bad,amendment_does_not_relabel_these_failures=True))
        e30.save_predictions(out/'own_set_validation_logits.npz',{(k,k):v for k,v in own.items()},data)
        e30.write_json(out/'evaluation_plan.json',plan)
        print('Full-data own-set scores agree exactly between implementations and with prior E30. '
              f'Historical failures retained: {len(bad)}. Evaluating saved exchanged sets under the documented v2 amendment.',flush=True)
        cells={};archived_cells={}
        for model in e30.CONDITIONS:
            for source in e30.CONDITIONS:
                current=e30.filter_starts(own[model],data['common']) if model==source else e30.score_saved_sets(
                    features[model],heads[model],data['sequences'][source],device,starts=data['common'])
                # Preserve v1's own-cell head batch sizes: score every original
                # start first, then filter. Rebatching only the common starts can
                # change floating-point arithmetic despite identical image sets.
                old=e30.filter_starts(archived_own[model],data['common']) if model==source else score_archived(
                    models[model],aggregate,features[model],data['sequences'][source],device,starts=data['common'])
                cells[model,source]=current;archived_cells[model,source]=old
                e30.save_predictions(out/'crossover_logits.npz',cells,data)
                e30.save_predictions(out/'archived_crossover_logits.npz',archived_cells,data)
                check_predictions(current,old,f'{model} recognizer with {source} sets')
        plan.update(exchange_evaluated=True,archived_full_data_parity_passed=True)
        for label,model in models.items():
            diagnostic.verify_state_unchanged(model,states[label])
            e30.require(e30.sha(paths[label])==plan['checkpoint_sha256'][label],'Checkpoint changed during evaluation')
        object_rows,contrasts,summary=e30.summarize_cells(cells,data)
        summary.update(protocol=PROTOCOL,historical_reproduction_passed=plan['historical_reproduction_passed'],
                       historical_failed_objects=len(bad),validation_basis=plan['validation_basis'])
        e30.write_rows(out/'crossover_by_object.csv',object_rows);e30.write_rows(out/'paired_object_contrasts.csv',contrasts)
        e30.write_json(out/'summary.json',summary);write_common_sets(out,data)
        plan.update(completed=True,validation_passed=True,evaluated_cells=4,per_cell_trials=plan['n_common_initial_camera_trials'])
        print(f'E30 seed {data["seed"]} complete under the archived-code validation amendment.',flush=True)
        return True
    except BaseException as error:
        plan.update(completed=False,error=str(error),error_type=type(error).__name__)
        (out/'error.txt').write_text(traceback.format_exc());print('Stopped: '+str(error),flush=True)
        return False
    finally:
        if hashes:e30.write_rows(out/'image_hashes.csv',[dict(relative_path=k,sha256=v) for k,v in sorted(hashes.items())])
        e30.write_json(out/'evaluation_plan.json',plan)
        (torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark,
         torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32)=defaults
        print('Return '+str(e30.package_output(out)),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(0,1),required=True)
    p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--repo-root',type=Path,default=HERE)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.execute and a.output is None:p.error('--execute requires --output')
    if a.execute and a.output.exists():p.error('Output exists; preserve it and return its results_to_return.tar.gz. Do not start duplicate jobs.')
    try:
        cfg=verify_bundle();verify_diagnostic(a.repo_root,cfg)
        data=e30.load_inputs(a.seed);root=a.data_root or Path(data['registry']['data_root'])
        paths=e30.preflight(data,a.repo_root,root)
        dc=diagnostic.verify_bundle()
        prior=diagnostic.previous_return(e30.safe_join(a.repo_root,dc['seeds'][str(a.seed)]['original_e30_archive']),dc,a.seed)
        print('Preflight passed. Exact saved checkpoints, sets, diagnostic and prior E30 receipts verified. No training.',flush=True)
        if a.execute:return 0 if execute(a,cfg,data,paths,prior) else 2
    except (ValueError,FileNotFoundError,RuntimeError,OSError) as error:p.error(str(error))
    return 0

if __name__=='__main__':raise SystemExit(main())
