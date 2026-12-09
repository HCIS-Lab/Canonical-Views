#!/usr/bin/env python3
"""E28 frozen-feature oddity evaluation; no training, decoder fit or label tuning."""
from pathlib import Path
import argparse,csv,hashlib,json,tarfile
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def oddity_scores(features,target):
    x=np.asarray(features,dtype=np.float64);n=len(x)
    if n not in (3,4):raise ValueError('MOCHI trial must retain all three or four images')
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if (norm<=0).any() or not np.isfinite(x).all():raise ValueError('Invalid feature vector')
    x=x/norm;sim=x@x.T;score=(sim.sum(1)-np.diag(sim))/(n-1)
    tied=np.flatnonzero(np.isclose(score,score.min(),rtol=0,atol=1e-12))
    credit=float(target in tied)/len(tied)
    return dict(predicted_index=int(tied[0]),tie_count=len(tied),accuracy_credit=credit,chance_adjusted_credit=(credit-1/n)/(1-1/n),oddity_margin=float(np.sort(score)[1]-np.sort(score)[0]),mean_pairwise_similarity=score.tolist())

def load_encoder(path,device):
    import torch
    from torchvision.models import resnet18
    state=torch.load(path,map_location='cpu',weights_only=True)
    if 'state_dict' in state:state=state['state_dict']
    state={k.removeprefix('module.'):v for k,v in state.items()}
    if 'classifier.weight' not in state or tuple(state['classifier.weight'].shape)!=(32,512):raise ValueError('Expected the paper ResNet-18 / 32-category checkpoint')
    network=resnet18(weights=None)
    base=torch.nn.Sequential(*list(network.children())[:-2])
    base.load_state_dict({k[len('base.'):]:v for k,v in state.items() if k.startswith('base.')},strict=True)
    encoder=torch.nn.Sequential(base,torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten()).to(device).eval()
    for p in encoder.parameters():p.requires_grad_(False)
    return encoder

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--run-folder',type=Path,required=True)
    p.add_argument('--completion-receipt',type=Path,help='Completion audit for a v2 run whose training finished but final formatting failed.')
    p.add_argument('--epoch',type=int,choices=[0,10,20,30,40,50,60,70,80,90,100],default=100)
    p.add_argument('--gpu-id',type=int,default=0);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    config=json.loads((a.run_folder/'training_plan.json').read_text())
    if config.get('protocol')!='E27_strict_all_images_v1':p.error('Use an E27 strict run folder so all conditions share the new protocol.')
    matching=list(a.run_folder.rglob(f'model_e{a.epoch}.pth'))
    if len(matching)!=1:p.error(f'Expected one model_e{a.epoch}.pth, found {len(matching)}; wait for the run to complete.')
    ck=matching[0];record=next((r for r in config.get('checkpoints',[]) if Path(r['path']).name==ck.name),None)
    completion=None
    if not config.get('completed'):
        if not a.completion_receipt:p.error('Training is not audited complete. Run recover_paper_strict_views.py and supply --completion-receipt; do not retrain a completed model.')
        from recover_paper_strict_views import verify_completion
        try:completion=verify_completion(a.run_folder,a.completion_receipt)
        except (OSError,ValueError,KeyError) as e:p.error('Completion audit rejected: '+str(e))
    if not record:p.error('Checkpoint missing from original training receipt.')
    if sha(ck)!=record['sha256']:p.error('Checkpoint hash does not match the training receipt.')
    receipt=json.loads((a.data/'download_receipt.json').read_text())
    if not receipt.get('completed') or sha(a.data/'trials.jsonl')!=receipt['trials_sha256'] or sha(a.data/'images.json')!=receipt['images_manifest_sha256']:p.error('Incomplete or modified MOCHI manifest')
    job=config['job'];plan=dict(protocol='E28_MOCHI_ResNet_feature_similarity_v1',completed=False,condition=job['condition'] if a.epoch else 'ImageNet_initialization',seed=job['seed'],epoch=a.epoch,checkpoint=str(ck),checkpoint_sha256=record['sha256'],dataset_revision=receipt['revision'],new_training=False,readout='Mean off-diagonal cosine similarity of pooled 512-dimensional pre-classifier features; smallest mean is oddity.',preprocessing='RGB; bilinear resize to 224 x 224; paper ImageNet mean/std; no augmentation',trial_manifest_sha256=receipt['trials_sha256'],metric='Raw accuracy and per-trial chance adjustment, stratified by dataset and condition. All 3/4 images retained. Ties receive fractional accuracy.',label_free_feature_extraction=True)
    if completion:
        plan['completion_audit_sha256']=sha(a.completion_receipt)
        plan['training_original_returncode']=config['returncode']
        plan['training_completion_basis']='verified 100 epochs; legacy formatting failed after training'
    if not a.execute:print(json.dumps(plan,indent=2));return
    if a.output.exists():p.error('Use a new output folder.')
    import torch
    from PIL import Image
    from torchvision import transforms as T
    torch.cuda.set_device(a.gpu_id);device=torch.device('cuda',a.gpu_id)
    torch.manual_seed(280923);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    encoder=load_encoder(ck,device);transform=T.Compose([T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    trials=[json.loads(line) for line in (a.data/'trials.jsonl').read_text().splitlines()]
    images=json.loads((a.data/'images.json').read_text());features={};a.output.mkdir(parents=True)
    (a.output/'evaluation_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with torch.inference_mode():
        for start in range(0,len(images),a.batch_size):
            group=images[start:start+a.batch_size];batch=[]
            for item in group:
                file=a.data/item['path']
                if sha(file)!=item['sha256']:raise RuntimeError('Modified benchmark image '+str(file))
                with Image.open(file) as im:batch.append(transform(im.convert('RGB')))
            vectors=encoder(torch.stack(batch).to(device)).float().cpu().numpy()
            for item,vector in zip(group,vectors):features[item['path']]=vector
            if start%1024==0:print(f'Encoded {min(start+len(group),len(images))}/{len(images)} images',flush=True)
    rows=[]
    for t in trials:
        result=oddity_scores([features[x] for x in t['images']],t['oddity_index'])
        result['mean_pairwise_similarity']=json.dumps(result['mean_pairwise_similarity'])
        rows.append(dict(index=t['index'],dataset=t['dataset'],condition=t['condition'],trial=t['trial'],n_images=t['n_images'],target=t['oddity_index'],**result))
    with (a.output/'trial_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summaries=[]
    for key in sorted({(r['dataset'],r['condition']) for r in rows}):
        rr=[r for r in rows if (r['dataset'],r['condition'])==key]
        summaries.append(dict(dataset=key[0],condition=key[1],n_trials=len(rr),accuracy_pct=100*float(np.mean([r['accuracy_credit'] for r in rr])),chance_adjusted_accuracy=float(np.mean([r['chance_adjusted_credit'] for r in rr])),n_tied_trials=sum(r['tie_count']>1 for r in rr)))
    with (a.output/'condition_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    np.savez_compressed(a.output/'image_features.npz',paths=np.array(list(features)),features=np.stack(list(features.values())))
    plan.update(completed=True,n_trials=len(rows),n_images=len(features),script_sha256=sha(__file__),torch_version=torch.__version__,raw_accuracy_pct=100*float(np.mean([r['accuracy_credit'] for r in rows])),condition_macro_chance_adjusted_accuracy=float(np.mean([r['chance_adjusted_accuracy'] for r in summaries])))
    (a.output/'evaluation_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with tarfile.open(a.output/'results_to_return.tar.gz','w:gz') as tar:
        for f in a.output.iterdir():
            if f.name!='results_to_return.tar.gz':tar.add(f,arcname=f.name)
        tar.add(__file__,arcname=Path(__file__).name)
        if a.completion_receipt:tar.add(a.completion_receipt,arcname='training_completion_audit.json')
        tar.add(a.run_folder/'training_plan.json',arcname='training_plan.json')
        for f in ['download_receipt.json','trials.jsonl','images.json']:tar.add(a.data/f,arcname='benchmark_manifest/'+f)
    print('Return '+str(a.output/'results_to_return.tar.gz'))
if __name__=='__main__':main()
