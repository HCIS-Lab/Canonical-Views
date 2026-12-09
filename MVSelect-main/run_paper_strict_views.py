#!/usr/bin/env python3
"""E27 fully restricted training. One independent GPU job; no execution by default."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,tarfile

CONDITIONS=('free','expanded_family','remainder','remainder_matched')
BASE_ARGUMENTS=['--arch', 'resnet18', '--dataset', 'rgb', '--epochs', '100', '--non_roll', '--num_train_instances', '25', '--batch_size', '6', '--lr', '0.0005', '--select_lr', '0.0001', '--select_wd', '0.0001', '--base_lr_ratio', '1.0', '--other_lr_ratio', '1.0', '--weight_decay', '0.001', '--aggregation', 'max', '--dropcam', '0.5', '--gamma', '0.99', '--deterministic', 'true', '--skip_stage1', '--save_every_epoch', '10', '--paper_record_initial', '--steps', '5', '--td_target_mode', 'legal']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def job_spec(number):
    if not 1<=number<=12:raise ValueError('job must be 1–12 (seeds 0, 1 and 2)')
    condition=CONDITIONS[(number-1)%4];seed=(number-1)//4
    result=dict(arguments=BASE_ARGUMENTS+['--seed',str(seed)],target_mode='legal',seed=seed)
    if condition!='free':result['arguments']+=['--selector_view_limit','remainder' if condition=='remainder_matched' else condition]
    result.update(id=f'strict_{condition}_seed{seed}',condition=condition,job=number)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',type=int,choices=range(1,13),required=True)
    p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();job=job_spec(a.job)
    plan=dict(protocol='E27_strict_all_images_v1',implementation_revision='20260923_scalar_export_fix',planned_seeds=[0,1,2],completed=False,job=job,initial_view_restricted=True,training_feature_extraction_restricted=True,training_images_per_episode=6,extra_actions=5,common_test_images_unrestricted=True,matched_remainder_pool='fixed per object and seed; count equals its expanded-family pool; not angularly matched',test_rng_isolated=True)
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
    for name in ['main.py','paper_td_target.py','paper_strict_views.py','run_paper_strict_views.py']:
        shutil.copy2(root/name,source/name)
    plan['source_sha256']={str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')}
    plan['cuda_visible_devices']=os.environ.get('CUDA_VISIBLE_DEVICES');plan['logical_gpu']=a.gpu_id
    work=out/job['id'];work.mkdir()
    boot=('import sys,torch,runpy;torch.cuda.set_device(int(sys.argv[1])); '
          'root=sys.argv[2]; condition=sys.argv[3]; seed=int(sys.argv[4]);sys.path.insert(0,root); '
          'from paper_strict_views import install;install(condition,seed); '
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
    # Completion requires exactly one full exposure record for every training object/epoch.
    try:
        import csv,gzip
        from collections import Counter
        with gzip.open(work/'strict_training_episodes.csv.gz','rt') as f:rows=list(csv.DictReader(f))
        epochs=Counter(int(r['epoch']) for r in rows)
        if epochs!={e:800 for e in range(1,101)}:raise ValueError('Expected 800 complete training episodes per epoch')
        if any(int(r['outside_pool_count']) for r in rows):raise ValueError('An excluded image entered training')
        with (work/'strict_policy_by_object.csv').open() as f:obj=list(csv.DictReader(f))
        if Counter(int(r['epoch']) for r in obj)!={e:160 for e in range(1,101)}:raise ValueError('Incomplete policy evaluations')
        plan['exposure_audit']=dict(training_episodes=len(rows),policy_object_rows=len(obj),outside_pool_count=0)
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
