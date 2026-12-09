#!/usr/bin/env python3
"""Plan or run isolated training checks. Nothing trains without --execute."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

CONDITIONS = {
    'free': [],
    'expanded_family': ['--selector_view_limit', 'expanded_family'],
    'foreshortened_family': ['--selector_view_limit', 'foreshortened_family'],
    'foreshortened_family_remainder': ['--selector_view_limit', 'foreshortened_family_remainder'],
    'remainder': ['--selector_view_limit', 'remainder'],
    **{f'freeze_{e}': ['--freeze_epoch', str(e)] for e in [10, 20, 30, 40, 50]},
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


MODEL = 'tiny_vit_5m_224.in1k'

def commands(args):
    from types import SimpleNamespace
    from run_paper_training_checks import commands as original_commands
    jobs=original_commands(SimpleNamespace(suite='e01',conditions=[args.condition],modes=['legal'],seeds=[args.seed]))
    for job in jobs:
        job['id']='tinyvit_'+job['id']
        job['arguments'][job['arguments'].index('--arch')+1]='tinyvit'
        job['arguments'] += ['--tinyvit_model',MODEL,'--tinyvit_checkpoint']
    return jobs

def preflight(output, gpu_id):
    import torch, torchvision, timm
    from src.models.mvcnn import MVCNN
    from types import SimpleNamespace
    if timm.__version__ != '0.9.16':
        raise RuntimeError('Use timm==0.9.16 for this fixed protocol; no training started.')
    torch.cuda.set_device(gpu_id)
    torch.manual_seed(0)
    model=MVCNN(SimpleNamespace(num_cam=114,num_class=32),arch='tinyvit',aggregation='max',dataset_name='rgb',tinyvit_model=MODEL,tinyvit_checkpoint=True).cuda()
    cfg=model.base.pretrained_cfg
    if tuple(cfg['input_size'])!=(3,224,224) or tuple(cfg['mean'])!=(.485,.456,.406) or tuple(cfg['std'])!=(.229,.224,.225):
        raise RuntimeError('Unexpected pretrained image normalization; do not run training.')
    h=hashlib.sha256()
    for name,t in sorted(model.base.state_dict().items()):
        h.update(name.encode());h.update(t.detach().cpu().numpy().tobytes())
    # Synthetic smoke test checks the actual pretrained backbone, max pooling,
    # classifier, backward pass and GPU allocation. It is not a research result.
    model.train()
    features,_=model.get_feat(torch.rand(1,2,3,224,224,device='cuda'))
    scores=model.get_output(features.max(dim=1).values)
    torch.nn.functional.cross_entropy(scores,torch.tensor([0],device='cuda')).backward()
    grad=next(p.grad for p in model.base.parameters() if p.grad is not None)
    if tuple(features.shape)!=(1,2,320,1,1) or tuple(scores.shape)!=(1,32) or not torch.isfinite(grad).all() or grad.abs().sum()==0:
        raise RuntimeError('TinyViT forward/backward smoke test failed.')
    report=dict(passed=True,research_result=False,model=MODEL,pretraining='ImageNet-1k',torch=torch.__version__,torchvision=torchvision.__version__,timm=timm.__version__,pretrained_cfg=cfg,pretrained_backbone_sha256=h.hexdigest(),gpu=torch.cuda.get_device_name(gpu_id),feature_shape=list(features.shape),finite_nonzero_backbone_gradient=True,activation_checkpointing=True,full_batch_memory_test=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,default=str)+'\n')
    del model,features,scores,grad
    torch.cuda.empty_cache()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition', choices=['free','expanded_family'],default='free')
    p.add_argument('--seed',type=int,choices=range(5),default=0)
    p.add_argument('--gpu-id',type=int,default=0,help='Logical GPU within the scheduler allocation.')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--preflight',action='store_true',help='Test installed pretrained backbone and GPU; do not train.')
    args=p.parse_args()
    if args.preflight:
        if args.execute:p.error('Choose --preflight OR --execute.')
        if args.output.exists():p.error('Use a new report filename; existing reports are not overwritten.')
        print(json.dumps(preflight(args.output,args.gpu_id),indent=2,default=str));return
    jobs=commands(args)
    root = Path(__file__).resolve().parent
    if not args.execute:
        print(json.dumps(dict(experiment='E21',new_training=False,plan_only=True,pretraining='ImageNet-1k',jobs=jobs), indent=2))
        return
    if args.output.exists():
        p.error('Use a new output folder. Failed/finished jobs are not overwritten.')
    # This check runs in a separate process, before importing training modules.
    check = subprocess.run([sys.executable, '-c',
        'import torch,sys; d=int(sys.argv[1]); torch.cuda.set_device(d); '
        'torch.ones(1,device="cuda:"+str(d)).sum().item(); print("CUDA allocation passed")',
        str(args.gpu_id)])
    if check.returncode:
        p.error('GPU allocation failed. Run diagnose_paper_gpu.py first.')
    output = args.output.resolve()
    output.mkdir(parents=True)
    preflight_report=preflight(output/'tinyvit_preflight.json',args.gpu_id)
    source = output / 'source'
    source.mkdir()
    shutil.copytree(root / 'src', source / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['main.py', 'paper_td_target.py', 'run_paper_training_checks.py', 'run_paper_tinyvit.py', 'check_paper_tinyvit_memory.py']:
        shutil.copy2(root / name, source / name)
    versions = {str(x.relative_to(source)): sha(x) for x in source.rglob('*.py')}
    plan = dict(suite='e21',protocol_revision='full_precision_checkpointing_v1',activation_checkpointing=True,architecture='tinyvit',pretrained_model=MODEL,preflight=preflight_report,jobs=jobs,source_sha256=versions,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                logical_gpu=args.gpu_id, completed=False)
    (output / 'training_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    # main.py uses bare .cuda(); choose the logical device before executing it,
    # without rewriting the scheduler's CUDA_VISIBLE_DEVICES allocation.
    bootstrap = ('import torch,runpy,sys; torch.cuda.set_device(int(sys.argv[1])); '
                 'main=sys.argv[2]; sys.path.insert(0,str(__import__("pathlib").Path(main).parent)); '
                 'sys.argv=sys.argv[2:]; runpy.run_path(main,run_name="__main__")')
    # Test the real 6-object x 114-view batch and actual two-step training path.
    # A subprocess releases all diagnostic CUDA allocations before study training.
    memory_path = output / 'full_batch_memory.json'
    memory = subprocess.run([sys.executable, str(source / 'check_paper_tinyvit_memory.py'),
                             '--gpu-id', str(args.gpu_id), '--output', str(memory_path)])
    plan['memory_check_returncode'] = memory.returncode
    failed = bool(memory.returncode)
    if failed:
        print('Full-batch memory check failed; no study training started. Return full_batch_memory.json.', flush=True)
    for job in ([] if failed else jobs):
        work = output / job['id']
        work.mkdir()
        command = [sys.executable, '-u', '-c', bootstrap, str(args.gpu_id), str(source / 'main.py')] + job['arguments']
        job['command'] = command
        print(f'Starting {job["id"]}; progress: {work}/console.log', flush=True)
        with (work / 'console.log').open('w') as log:
            result = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
        job['returncode'] = result.returncode
        job['metadata'] = [str(x) for x in work.rglob('*_meta.json')]
        job['checkpoints'] = [dict(path=str(x), sha256=sha(x)) for x in work.rglob('model_e*.pth')]
        initial = list(work.rglob('model_e0.pth'))
        if len(initial) == 1:
            import torch
            state = torch.load(initial[0], map_location='cpu', weights_only=True)
            h = hashlib.sha256()
            for name, tensor in sorted(state.items()):
                h.update(name.encode()); h.update(str(tensor.dtype).encode())
                h.update(str(tuple(tensor.shape)).encode()); h.update(tensor.cpu().numpy().tobytes())
            job['initial_weights_sha256'] = h.hexdigest()
        (output / 'training_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        records=list(work.rglob('paper_epoch_metrics.jsonl'))
        epochs=[]
        if len(records)==1:
            epochs=[json.loads(line)['epoch'] for line in records[0].read_text().splitlines() if line.strip()]
        job['recorded_epochs']=epochs
        job['all_100_epochs_present']=(len(epochs)==100 and sorted(epochs)==list(range(1,101)))
        if result.returncode or len(job['metadata']) != 1 or not job['all_100_epochs_present']:
            failed = True
            print(f'Stopped at {job["id"]}; send its console.log.', flush=True)
            break
        print(f'Completed {job["id"]}', flush=True)
    plan['completed'] = not failed
    (output / 'training_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    # Return compact numerical results and exact source. Keep weights and large
    # per-camera selection files on the server until a specific request.
    bundle = output / 'results_to_return.tar.gz'
    with tarfile.open(bundle, 'w:gz') as tar:
        for path in sorted(output.rglob('*')):
            if path.is_file() and (path.name in ('training_plan.json', 'tinyvit_preflight.json', 'full_batch_memory.json', 'console.log', 'paper_epoch_metrics.jsonl', 'plot_error.txt')
                or path.name.endswith('_meta.json') or source in path.parents):
                tar.add(path, arcname=str(path.relative_to(output)))
    print(f'Return {bundle}. Keep checkpoints and *_selection.json files on the server.')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
