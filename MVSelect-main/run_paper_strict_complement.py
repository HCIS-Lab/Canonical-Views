#!/usr/bin/env python3
"""E29: exclude expanded-family images from all training inputs; retain all other types."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,tarfile

CONDITIONS=('free','expanded_family','remainder','remainder_matched')
BASE_ARGUMENTS=['--arch', 'resnet18', '--dataset', 'rgb', '--epochs', '100', '--non_roll', '--num_train_instances', '25', '--batch_size', '6', '--lr', '0.0005', '--select_lr', '0.0001', '--select_wd', '0.0001', '--base_lr_ratio', '1.0', '--other_lr_ratio', '1.0', '--weight_decay', '0.001', '--aggregation', 'max', '--dropcam', '0.5', '--gamma', '0.99', '--deterministic', 'true', '--skip_stage1', '--save_every_epoch', '10', '--paper_record_initial', '--steps', '5', '--td_target_mode', 'legal']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def job_spec(seed):
    if seed not in (0,1,2):raise ValueError('seed must be 0, 1 or 2')
    return dict(id=f'strict_no_expanded_seed{seed}',condition='foreshortened_family_remainder',seed=seed,target_mode='legal',arguments=BASE_ARGUMENTS+['--seed',str(seed),'--selector_view_limit','foreshortened_family_remainder'])

def validate_sources(root,registry):
    expected=dict(registry['core_source_sha256'])
    expected['paper_strict_views.py']=registry['strict_hook_sha256']
    bad=[name for name,digest in expected.items() if not (root/name).is_file() or sha(root/name)!=digest]
    if bad:raise RuntimeError('Training source differs from the audited E27 control: '+', '.join(bad)+'. Do not substitute defaults or rerun controls; return this message.')
    return len(expected)

def state_sha256(state):
    h=hashlib.sha256()
    for key,tensor in sorted(state.items()):
        h.update(key.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def install_initial_weight_check(root,seed):
    import torch
    registry=json.loads((Path(root)/'paper_strict_complement_registry.json').read_text())
    expected=registry['baseline_initial_weights'][str(seed)]
    original=torch.save
    def checked_save(state,destination,*args,**kwargs):
        if isinstance(destination,(str,Path)) and Path(destination).name=='model_e0.pth':
            if state_sha256(state)!=expected:
                raise RuntimeError('Initial weights differ from the existing E27 control; stopped before training. Return the archive.')
            print('Initial weights match the completed E27 control',flush=True)
        return original(state,destination,*args,**kwargs)
    torch.save=checked_save

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(0,1,2),required=True)
    p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();job=job_spec(a.seed)
    root=Path(__file__).resolve().parent
    registry=json.loads((root/'paper_strict_complement_registry.json').read_text())
    try:checked=validate_sources(root,registry)
    except RuntimeError as error:p.error(str(error))
    plan=dict(protocol='E29_strict_expanded_complement_v1',implementation_revision='20261004',planned_seeds=[0,1,2],completed=False,job=job,initial_view_restricted=True,training_feature_extraction_restricted=True,training_images_per_episode=6,extra_actions=5,common_test_images_unrestricted=True,test_rng_isolated=True,source_files_verified=checked,baseline_job=registry['baseline_jobs'][str(job['seed'])],expected_initial_weights_sha256=registry['baseline_initial_weights'][str(job['seed'])],primary_comparison='epoch-100 random-five held-out-instance accuracy versus strict unrestricted E27, paired by seed',secondary_comparisons=['policy-six and all-114 accuracy','view-type redistribution','comparison with strict remainder and expanded-family runs'],interpretation='Tests access to expanded-family images. Retains foreshortened-family images including planar end views; does not remove all planar views or isolate geometry from angular coverage.')
    if not a.execute:print(json.dumps(plan,indent=2));return
    if a.output.exists():p.error('Use a new output folder; existing results are never overwritten.')
    root=Path(__file__).resolve().parent
    probe='''import torch,sys
torch.cuda.set_device(int(sys.argv[1]))
sys.path.insert(0,sys.argv[2])
from paper_strict_views import slice_metadata
indices=torch.tensor([2,0],device='cuda')
metadata={'cpu':torch.arange(3),'gpu':torch.arange(3,device='cuda'),'img_fpaths':[['a','b','c']]}
result=slice_metadata(metadata,indices,3,1)
assert result['cpu'].tolist()==[2,0] and result['gpu'].tolist()==[2,0]
assert result['img_fpaths']==[['c','a']]
print('CUDA allocation and mixed-device metadata check passed',flush=True)
'''
    gpu=subprocess.run([sys.executable,'-c',probe,str(a.gpu_id),str(root)])
    if gpu.returncode:p.error('CUDA allocation or metadata-device preflight failed before training.')
    out=a.output.resolve();out.mkdir(parents=True);source=out/'source';source.mkdir()
    shutil.copytree(root/'src',source/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['main.py','paper_td_target.py','paper_strict_views.py','run_paper_strict_complement.py','paper_strict_complement_registry.json']:
        shutil.copy2(root/name,source/name)
    plan['source_sha256']={str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')}
    plan['cuda_visible_devices']=os.environ.get('CUDA_VISIBLE_DEVICES');plan['logical_gpu']=a.gpu_id
    work=out/job['id'];work.mkdir()
    boot=('import sys,torch,runpy;torch.cuda.set_device(int(sys.argv[1])); '
          'root=sys.argv[2]; condition=sys.argv[3]; seed=int(sys.argv[4]);sys.path.insert(0,root); '
          'from paper_strict_views import install;install(condition,seed); '
          'from run_paper_strict_complement import install_initial_weight_check;install_initial_weight_check(root,seed); '
          'sys.argv=[root+"/main.py"]+sys.argv[5:];runpy.run_path(sys.argv[0],run_name="__main__")')
    command=[sys.executable,'-u','-c',boot,str(a.gpu_id),str(source),job['condition'],str(job['seed'])]+job['arguments']
    plan['command']=command;(out/'training_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Progress: '+str(work/'console.log'),flush=True)
    with (work/'console.log').open('w') as f:result=subprocess.run(command,cwd=work,stdout=f,stderr=subprocess.STDOUT)
    plan['returncode']=result.returncode
    plan['checkpoints']=[dict(path=str(p),sha256=sha(p)) for p in work.rglob('model_e*.pth')]
    initial=list(work.rglob('model_e0.pth'))
    if len(initial)==1:
        import torch
        state=torch.load(initial[0],map_location='cpu',weights_only=True)
        h=hashlib.sha256()
        for key,tensor in sorted(state.items()):
            h.update(key.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.cpu().numpy().tobytes())
        plan['initial_weights_sha256']=h.hexdigest()
        plan['initial_weights_match_baseline']=h.hexdigest()==plan['expected_initial_weights_sha256']
    # Completion requires exactly one full exposure record for every training object/epoch.
    try:
        import csv,gzip
        from collections import Counter
        with gzip.open(work/'strict_training_episodes.csv.gz','rt') as f:rows=list(csv.DictReader(f))
        epochs=Counter(int(r['epoch']) for r in rows)
        if epochs!={e:800 for e in range(1,101)}:raise ValueError('Expected 800 complete training episodes per epoch')
        if any(int(r['outside_pool_count']) for r in rows):raise ValueError('An excluded image entered training')
        if any(int(r['initial_expanded_family']) or int(r['selected_expanded_family_count']) for r in rows):raise ValueError('An expanded-family image entered training')
        with (work/'strict_policy_by_object.csv').open() as f:obj=list(csv.DictReader(f))
        if Counter(int(r['epoch']) for r in obj)!={e:160 for e in range(1,101)}:raise ValueError('Incomplete policy evaluations')
        if any(float(r['expanded_share']) or float(r['expanded_like_share']) for r in obj):raise ValueError('An expanded-family image entered restricted policy evaluation')
        if not plan.get('initial_weights_match_baseline'):raise ValueError('Initial weights do not match the E27 control; return the archive before interpretation')
        plan['exposure_audit']=dict(training_episodes=len(rows),policy_object_rows=len(obj),outside_pool_count=0,expanded_family_training_images=0)
        plan['completed']=result.returncode==0 and len(list(work.rglob('model_e100.pth')))==1
    except (OSError,ValueError,KeyError) as e:plan['validation_error']=str(e)
    (out/'training_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with tarfile.open(out/'results_to_return.tar.gz','w:gz') as tar:
        for f in out.rglob('*'):
            if f.is_file() and (source in f.parents or f.name in ['training_plan.json','console.log','paper_epoch_metrics.jsonl','plot_error.txt'] or f.name.endswith('_meta.json') or f.name.startswith('strict_')):
                tar.add(f,arcname=str(f.relative_to(out)))
    print('Return '+str(out/'results_to_return.tar.gz'),flush=True)
    if not plan['completed']:raise SystemExit('Incomplete run; return the archive including console.log.')
if __name__=='__main__':main()
