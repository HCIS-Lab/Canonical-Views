"""Opt-in E27/E29: restrict initial image, actions and training feature extraction.

Installed by the strict-view and strict-complement launchers. Existing launchers are unchanged.
No holdout image or result is used to construct the eligible pools.
"""
from pathlib import Path
from contextlib import contextmanager
import csv,gzip,hashlib,inspect,json,random,textwrap
import numpy as np
import torch
import torch.nn.functional as F

CONDITIONS=('free','expanded_family','remainder','remainder_matched','foreshortened_family_remainder')

def masks(meta,device):
    # Match the historical parser's precedence, including its short flag.
    short=meta['short_list'].to(device).bool()
    long=meta['long_list'].to(device).bool() & ~short
    shortlike=meta['short_like_list'].to(device).bool() & ~short & ~long
    longlike=meta['long_like_list'].to(device).bool() & ~short & ~long & ~shortlike
    return long,longlike,short,shortlike,~(long|longlike|short|shortlike)

def allowed_pool(meta,condition,seed,device):
    long,longlike,short,shortlike,rem=masks(meta,device)
    expanded=long|longlike
    if condition=='free':return torch.ones_like(rem)
    if condition=='expanded_family':return expanded
    if condition=='foreshortened_family_remainder':return ~expanded
    if condition=='remainder':return rem
    if condition!='remainder_matched':raise ValueError(condition)
    result=torch.zeros_like(rem)
    for b in range(len(rem)):
        names=[Path(meta['img_fpaths'][i][b]).name for i in range(rem.shape[1])]
        candidates=torch.where(rem[b])[0].tolist()
        # Outcome-independent pool, fixed for each object and seed, not resampled.
        candidates.sort(key=lambda i:hashlib.sha256(f'{seed}|{names[i]}'.encode()).digest())
        k=int(expanded[b].sum())
        if len(candidates)<k:raise ValueError('Remainder pool smaller than expanded-family pool')
        result[b,candidates[:k]]=True
    return result

def strict_features(original,imgs,allowed,*args,**kwargs):
    if allowed.shape!=imgs.shape[:2] or not allowed.any(1).all():raise ValueError('Invalid feature-extraction mask')
    # Excluded images never pass through training BatchNorm.
    indices=allowed.flatten().nonzero().flatten()
    subset=imgs.flatten(0,1)[indices].unsqueeze(0)
    feat,aux=original(subset,*args,**kwargs)
    selected=feat.flatten(0,1)
    full=selected.new_zeros((imgs.shape[0]*imgs.shape[1],)+selected.shape[1:])
    full=full.index_copy(0,indices,selected)
    return full.unflatten(0,imgs.shape[:2]),aux

def sample_initial(allowed):
    if not allowed.any(1).all():raise ValueError('Empty initial-view pool')
    return torch.multinomial(allowed.float(),1).squeeze(1)

def action_pool(keep,allowed,steps):
    if (allowed.sum(1)<steps+1).any():raise ValueError('Insufficient distinct allowed images for initial plus choices')
    result=keep.to(allowed.device).bool() & allowed
    # Avoid repeated images after dropcam depletes a small pool.
    small=result.sum(1)<steps+1
    result[small]=allowed[small]
    return result

@contextmanager
def isolated_eval(epoch,tag,device):
    py=random.getstate();npstate=np.random.get_state()
    cuda=[device.index or 0] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=cuda):
            seed=700000+int(epoch)*100+tag
            torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
            yield
    finally:random.setstate(py);np.random.set_state(npstate)

def append_rows(path,rows):
    if not rows:return
    path=Path(path);exists=path.exists()
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'at',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists:writer.writeheader()
        writer.writerows(rows)

def episode_rows(meta,tgt,initial,actions,allowed,epoch,split):
    seq=torch.stack([initial]+[a.long().argmax(1) for a in actions],dim=1)
    if not allowed.gather(1,seq).all():raise RuntimeError('Excluded image in a recognition episode')
    if any(len(set(s))!=len(s) for s in seq.tolist()):raise RuntimeError('Repeated camera in a six-image episode')
    types=masks(meta,seq.device);out=[]
    for b,indices in enumerate(seq.tolist()):
        names=[Path(meta['img_fpaths'][i][b]).name for i in indices]
        planar=[int('_planar' in n) for n in names]
        expanded=[int((types[0]|types[1])[b,i]) for i in indices]
        out.append(dict(epoch=epoch,split=split,class_idx=int(tgt[b]),object_id=names[0].split('_')[0],eligible_cameras=int(allowed[b].sum()),initial_camera=indices[0],selected_cameras=';'.join(map(str,indices[1:])),selected_planar_count=sum(planar[1:]),selected_expanded_family_count=sum(expanded[1:]),initial_planar=planar[0],initial_expanded_family=expanded[0],outside_pool_count=0))
    return out

def slice_metadata(meta,indices,batch_size,num_views):
    """Subset an evaluation batch without assuming metadata shares the GPU.

    DataLoader metadata normally stays on CPU while camera eligibility and
    network tensors are on GPU. Each tensor must receive indices on its own
    device. Image paths are view-major Python lists, not batch-major tensors.
    """
    cpu_indices=indices.detach().to(device='cpu',dtype=torch.long)
    positions=cpu_indices.tolist()
    result={}
    for key,value in meta.items():
        if key=='img_fpaths':
            result[key]=[[value[i][b] for b in positions] for i in range(num_views)]
        elif torch.is_tensor(value) and value.ndim>0 and value.shape[0]==batch_size:
            result[key]=value.index_select(0,cpu_indices.to(value.device))
        else:
            result[key]=value
    return result

def install(condition,seed):
    """Patch only the isolated process launched for E27; fail on source drift."""
    from src.trainer import BaseTrainer
    from src.trainer_mvcnn import ClassifierTrainer
    from src.models.mvcnn import MVCNN
    if getattr(ClassifierTrainer,'_paper_strict_installed',False):raise RuntimeError('Strict intervention already installed')
    ClassifierTrainer._paper_strict_installed=True
    original_train=ClassifierTrainer.train;original_test=ClassifierTrainer.test
    original_feat=MVCNN.get_feat;original_rollout=BaseTrainer.rollout
    original_expand=BaseTrainer.expand_episode
    source=textwrap.dedent(inspect.getsource(original_expand))
    needle='torch.randint(0, N, (B,))'
    if source.count(needle)!=1:raise RuntimeError('Initial-view source changed; re-audit before running')
    source=source.replace(needle,'_paper_initial(self)')
    def initial(trainer):
        idx=sample_initial(trainer._paper_allowed)
        trainer._paper_initial=idx;trainer._paper_actions=[];trainer._paper_losses=[];trainer._paper_rewards=[];trainer._paper_values=[]
        return idx
    namespace=dict(original_expand.__globals__,_paper_initial=initial)
    exec(compile(source,'<E27 initial-view intervention>','exec'),namespace)
    BaseTrainer.expand_episode=namespace['expand_episode']

    def get_feat(self,imgs,*args,**kwargs):
        if self.training and hasattr(self,'_paper_allowed'):
            return strict_features(lambda subset,*a,**kw:original_feat(self,subset,*a,**kw),imgs,self._paper_allowed,*args,**kwargs)
        return original_feat(self,imgs,*args,**kwargs)
    MVCNN.get_feat=get_feat

    def keep(self,keep_cams,meta):
        allowed=allowed_pool(meta,condition,seed,next(self.model.parameters()).device)
        return action_pool(keep_cams,allowed,self.args.steps)
    ClassifierTrainer.selector_keep_cams=keep

    class Loader:
        def __init__(self,loader,trainer,epoch):self.loader=loader;self.trainer=trainer;self.epoch=epoch
        def __len__(self):return len(self.loader)
        def __getattr__(self,k):return getattr(self.loader,k)
        def __iter__(self):
            for batch in self.loader:
                imgs,tgt,keep,meta=batch
                tr=self.trainer;device=next(tr.model.parameters()).device
                allowed=allowed_pool(meta,condition,seed,device)
                if (allowed.sum(1)<tr.args.steps+1).any():raise RuntimeError('Pool too small')
                tr._paper_allowed=allowed;tr.model._paper_allowed=allowed
                tr._paper_meta=meta;tr._paper_epoch=self.epoch
                yield batch
    def train(self,epoch,loader,*args,**kwargs):
        if kwargs.get('all_cameras',False):raise ValueError('E27 uses one initial image per training object')
        self._paper_epoch=epoch
        return original_train(self,epoch,Loader(loader,self,epoch),*args,**kwargs)
    ClassifierTrainer.train=train

    def rollout(self,step,state,tgt,eps):
        result=original_rollout(self,step,state,tgt,eps)
        self._paper_actions.append(result[3][2].detach())
        self._paper_losses.append(result[0].detach())
        self._paper_rewards.append(result[1].detach())
        self._paper_values.append((result[3][1]*result[3][2]).sum(1).detach())
        if step==self.args.steps-1:
            rows=episode_rows(self._paper_meta,tgt,self._paper_initial,self._paper_actions,self._paper_allowed,self._paper_epoch,'train')
            for b,row in enumerate(rows):
                loss=[float(x[b]) for x in self._paper_losses];reward=[float(x[b]) for x in self._paper_rewards]
                row['initial_category_probability']=float(np.exp(-(loss[0]+reward[0])))
                row['step_category_probabilities']=';'.join(str(float(np.exp(-v))) for v in loss)
                row['step_loss_reductions']=';'.join(map(str,reward))
                row['step_predicted_values']=';'.join(str(float(v[b])) for v in self._paper_values)
            append_rows('strict_training_episodes.csv.gz',rows)
        return result
    BaseTrainer.rollout=rollout

    def policy_test(self,loader,epoch):
        self.model.eval();device=next(self.model.parameters()).device
        per_object=[];total_count=None;total_meta={'longest':0,'longest_like':0,'short':0,'short_like':0,'to_eye_deg_bar':[0]*18,'inplane_deg_bar':[0]*19}
        select_json={};labels=['Expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder']
        with torch.no_grad(),isolated_eval(epoch,1,device):
            for imgs,tgt,keep_cams,meta in loader:
                imgs,tgt=imgs.to(device),tgt.to(device);B,N=imgs.shape[:2]
                allowed=allowed_pool(meta,condition,seed,device);pool=action_pool(keep_cams,allowed,self.args.steps)
                feat,_=self.model.get_feat(imgs,None,self.args.down)
                totals=feat.new_zeros(B);losses=totals.clone();starts=totals.clone()
                counts=torch.zeros(B,N,dtype=torch.long,device=device)
                for cam in range(N):
                    use=allowed[:,cam];ix=use.nonzero().flatten()
                    if not len(ix):continue
                    init=F.one_hot(torch.full((len(ix),),cam,device=device),N)
                    overall,(_,_,actions,_)=self.model.do_steps(feat[ix],init,self.args.steps,pool[ix])
                    output=self.model.get_output(overall)
                    totals[ix]+=(output.argmax(1)==tgt[ix]).float();losses[ix]+=F.cross_entropy(output,tgt[ix],reduction='none');starts[ix]+=1
                    for act in actions:counts[ix]+=act.long()
                    # Record intact episodes at baseline/decadal evaluations.
                    sub=slice_metadata(meta,ix,B,N)
                    erows=episode_rows(sub,tgt[ix],torch.full((len(ix),),cam,device=device),actions,allowed[ix],epoch,'test')
                    if epoch==1 or epoch%10==0:append_rows('strict_test_episodes.csv.gz',erows)
                typ=masks(meta,device)
                for b in range(B):
                    row=dict(epoch=epoch,class_idx=int(tgt[b]),object_id=Path(meta['img_fpaths'][0][b]).name.split('_')[0],n_initial_cameras=int(starts[b]),n_choices=int(counts[b].sum()),accuracy_pct=float(100*totals[b]/starts[b]),category_loss=float(losses[b]/starts[b]))
                    planar=torch.tensor(['_planar' in Path(meta['img_fpaths'][i][b]).name for i in range(N)],device=device)
                    row['planar_share']=float(counts[b,planar].sum()/counts[b].sum())
                    for name,mask in zip(labels,typ):row[name.lower().replace('-','_')+'_share']=float(counts[b,mask[b]].sum()/counts[b].sum())
                    per_object.append(row)
                    for ci in range(N):
                        weight=float(counts[b,ci])*114/float(starts[b])
                        eye=min(8,int(float(meta['to_eye_deg'][b,ci])//10))
                        angle=float(meta['inplane_deg'][b,ci])/10
                        upright=9 if angle>9 else 8 if angle==9 else int(angle)
                        total_meta['to_eye_deg_bar'][eye]+=weight
                        total_meta['inplane_deg_bar'][upright]+=weight
                    cat=int(tgt[b]);select_json.setdefault(cat,{name:[] for name in labels})
                    for name,mask in zip(labels,typ):
                        for ci in mask[b].nonzero().flatten().tolist():select_json[cat][name]+=[meta['img_fpaths'][ci][b]]*int(counts[b,ci])
                if total_count is None:total_count=counts.sum(0)
                else:total_count+=counts.sum(0)
        append_rows('strict_policy_by_object.csv',per_object)
        # The usual plot metadata standardizes every object to 114 starts.
        # Exact raw counts and unequal start denominators remain in the CSV.
        for key,name in [('longest','expanded'),('longest_like','expanded_like'),('short','foreshortened'),('short_like','foreshortened_like')]:
            total_meta[key]=sum(r[name+'_share'] for r in per_object)*114*self.args.steps
        total_meta['denominator']='Each test object receives equal weight; 114-start equivalent counts'
        prec=float(np.mean([r['accuracy_pct'] for r in per_object]));loss=float(np.mean([r['category_loss'] for r in per_object]))
        perclass=[float(np.mean([r['accuracy_pct'] for r in per_object if r['class_idx']==c])) for c in range(32)]
        print(f'Strict initial-plus-selected test accuracy {prec:.4f}%; n_objects={len(per_object)}',flush=True)
        return loss,[torch.tensor(prec,dtype=torch.float64)],perclass,(total_meta,total_count,len(per_object)*114*self.args.steps,select_json)

    def test(self,loader,init_cam=None,return_miss_ins=False,feature_file_name=False,epoch=0):
        if return_miss_ins or feature_file_name:raise ValueError('E27 uses explicit episode exports, not legacy feature/missed-object export')
        if init_cam is not None:return policy_test(self,loader,epoch)
        with isolated_eval(epoch,2,next(self.model.parameters()).device):return original_test(self,loader,init_cam,epoch=epoch)
    ClassifierTrainer.test=test
    for tag,name in [(3,'random_select_test'),(4,'restricted_view_test')]:
        original=getattr(ClassifierTrainer,name)
        def wrap(self,*a,_original=original,_tag=tag,**kw):
            ep=kw.get('epoch',getattr(self,'_paper_epoch',0))
            with isolated_eval(ep,_tag,next(self.model.parameters()).device):return _original(self,*a,**kw)
        setattr(ClassifierTrainer,name,wrap)
