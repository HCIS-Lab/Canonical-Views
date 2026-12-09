"""E23 training-only quotas. Imported only by the isolated E23 launcher."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big')


def episode_quota(object_key, epoch, seed):
    """Exactly one allowed group action per two encounters (two epochs)."""
    if epoch < 1:
        raise ValueError('Training epochs start at one')
    pair = (epoch - 1) // 2
    first = stable_seed('quota', seed, object_key, pair) % 2
    return int((epoch - 1) % 2 == first)


def random_group(object_key, size, n, seed):
    return sorted(random.Random(stable_seed('control-group', seed, object_key)).sample(range(n), size))


def eligible_mask(keep, group, used, quota):
    """Never reopen a capped group, including when dropout empties the pool."""
    allowed = (~group) | (used < quota)[:, None]
    limited = keep.bool() & allowed
    empty = ~limited.any(1)
    limited = limited.clone()
    limited[empty] = allowed[empty]
    if not limited.any(1).all():
        raise ValueError('No action obeys the quota')
    return limited, empty


def train_episode(trainer, feat, keep, tgt, eps, misc, meta, epoch, config):
    import torch
    import torch.nn.functional as F
    from src.models.mvselect import update_ema_variables
    from paper_td_target import next_action_value
    B, N = feat.shape[:2]
    device = feat.device
    expanded = (meta['long_list'] | meta['long_like_list']).to(device).bool()
    keys = [f'{int(tgt[b])}:{Path(meta["img_fpaths"][0][b]).name.split("_", 1)[0]}' for b in range(B)]
    group = expanded.clone()
    if config['condition'] == 'random_cap':
        group.zero_()
        for b,key in enumerate(keys):
            group[b, random_group(key, int(expanded[b].sum()), N, config['seed'])] = True
    quota = torch.tensor([episode_quota(k, epoch, config['seed']) for k in keys], device=device)
    if config['condition'] == 'free':
        quota.fill_(trainer.args.steps)
    used = torch.zeros(B, dtype=torch.long, device=device)
    # Preserve the original random-initial-image draw and unrestricted initial image.
    initial = F.one_hot(torch.randint(0, N, (B,)), N).to(device)
    observed = initial.clone()
    action_sum, return_avg = misc
    value_losses, rewards, actions, fallback_counts = [], [], [], torch.zeros(B,dtype=torch.long,device=device)
    for step in range(trainer.args.steps):
        mask, fallback = eligible_mask(keep.to(device), group, used, quota)
        fallback_counts += fallback.long()
        task_loss, reward, done, (_, value, action, _) = trainer.rollout(step, (feat, observed, mask), tgt, eps)
        if not ((action & ~mask).sum() == 0):
            raise RuntimeError('Action violates eligibility')
        used += (action & group).sum(1)
        if not (used <= quota).all():
            raise RuntimeError('Quota violated; abort rather than accept invalid results')
        following = observed + action
        nextmask, _ = eligible_mask(keep.to(device), group, used, quota)
        with torch.no_grad():
            _, (_, values_next, _, _) = trainer.target_model(feat, following, nextmask)
            target = next_action_value(values_next, following, nextmask, done, 'legal')
        value_losses.append(F.smooth_l1_loss((value * action).sum(1), reward + trainer.args.gamma * target))
        action_sum += action.detach().sum(0)
        observed = following
        rewards.append(reward);actions.append(action)
    value_loss = torch.stack(value_losses).mean()
    loss = value_loss + task_loss.mean()
    R = torch.zeros(B, device=device); returns = []
    for reward in reversed(rewards):
        R = reward + trainer.args.gamma * R;returns.append(R)
    returns = torch.stack(list(reversed(returns))).mean(1)
    return_avg = returns if return_avg is None else returns * .05 + return_avg * .95
    update_ema_variables(trainer.model.select_module, trainer.target_model)
    chosen = torch.stack(actions).sum(0)
    rows=[]
    for b,key in enumerate(keys):
        rows.append(dict(epoch=epoch,object_key=key,quota=int(quota[b]),group_count=int(group[b].sum()),
            expanded_candidates=int(expanded[b].sum()),initial_camera=int(initial[b].argmax()),
            initial_expanded=int((initial[b].bool() & expanded[b]).any()),
            selected_expanded=int((chosen[b] * expanded[b]).sum()), selected_capped_group=int(used[b]),
            actions=trainer.args.steps,unique_classifier_images=int(observed[b].bool().sum()),
            dropout_fallbacks=int(fallback_counts[b]),
            action_cameras=' '.join(str(int(a[b].long().argmax())) for a in actions)))
    return loss, (action_sum, return_avg, value_loss), rows


def install(config):
    """Patch the trainer only in this process; existing main/source files stay intact."""
    import torch
    import src.trainer_mvcnn as mod
    Original = mod.ClassifierTrainer
    class SuppressionTrainer(Original):
        def __init__(self, model, logdir, args):
            # Original.__init__ uses the module-global ClassifierTrainer in
            # explicit super(...); replacing that global would recurse.
            mod.BaseTrainer.__init__(self, model, logdir, args)
            self._selector_limit_warned = False
            if args.steps != 5 or args.td_target_mode != 'legal' or args.selector_view_limit != 'all':
                raise ValueError('E23 requires five actions, legal target, unrestricted static pool')
            self.e23_config = config
            self.e23_path = Path(logdir)
            (self.e23_path/'suppression_protocol.json').write_text(json.dumps(config,indent=2)+'\n')
        def train(self, epoch, dataloader, *args, **kwargs):
            self.e23_epoch = epoch
            self.e23_seen = set()
            result=super().train(epoch, dataloader, *args, **kwargs)
            if len(self.e23_seen) != len(dataloader.dataset):
                raise RuntimeError('Not exactly one quota episode per training object in this epoch')
            return result
        def selector_keep_cams(self, keep, meta):
            if self.model.training:
                self.e23_meta = meta
            # Deliberately uncapped test policy; common random/all-image tests are primary.
            return super().selector_keep_cams(keep, meta)
        def expand_episode(self, feat, keep, tgt, eps, misc, all_cameras=False):
            if all_cameras:
                raise ValueError('E23 training requires one random initial image per object')
            loss, stats, rows = train_episode(self,feat,keep,tgt,eps,misc,self.e23_meta,self.e23_epoch,config)
            for r in rows:
                if r['object_key'] in self.e23_seen:raise RuntimeError('Repeated training object in one epoch')
                self.e23_seen.add(r['object_key'])
            p=self.e23_path/'suppression_exposure.csv'
            new=not p.exists()
            with p.open('a',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));
                if new:w.writeheader()
                w.writerows(rows)
            return loss,stats
        def random_select_test(self, dataloader, epoch=0, num_selections=5):
            # Common object-specific draws, identical across conditions/seeds/epochs.
            # Cache each object's 114 features once; record actual prediction units.
            self.model.eval(); correct=[0]*32; totals=[0]*32; total_loss=0.;n=0
            p=self.e23_path/'common_random_predictions.csv.gz';new=not p.exists()
            with gzip.open(p,'at',newline='') as out, torch.no_grad():
                fields=['epoch','object_key','draw','cameras','target','prediction','correct_probability','loss']
                w=csv.DictWriter(out,fieldnames=fields)
                if new:w.writeheader()
                for imgs,tgt,keep,meta in dataloader:
                    device=next(self.model.parameters()).device
                    feat,_=self.model.get_feat(imgs.to(device),None,self.args.down)
                    for b,y in enumerate(tgt.tolist()):
                        key=f'{y}:{Path(meta["img_fpaths"][0][b]).name.split("_",1)[0]}'
                        for draw in range(10):
                            ids=sorted(random.Random(stable_seed('common-test',key,draw)).sample(range(feat.shape[1]),num_selections))
                            logits=self.model.get_output(feat[b,ids].amax(0,keepdim=True))
                            logp=logits.log_softmax(1)[0,y];pred=int(logits.argmax(1));loss=float(-logp)
                            correct[y]+=int(pred==y);totals[y]+=1;total_loss+=loss;n+=1
                            w.writerow(dict(epoch=epoch,object_key=key,draw=draw,cameras=' '.join(map(str,ids)),target=y,prediction=pred,correct_probability=float(logp.exp()),loss=loss))
            # main.py calls .item() when writing the epoch history.
            return total_loss/n,[torch.tensor(100.*sum(correct)/n)],[100.*c/max(t,1) for c,t in zip(correct,totals)],(None,None,None,None)
    mod.ClassifierTrainer=SuppressionTrainer
