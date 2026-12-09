#!/usr/bin/env python3
"""Saved-model inference for E10 and probability-scale replacement (no training).

Run in MVSelect-main. Each output directory is immutable. CPU preflight is the
default; --execute requires CUDA. Companion images are sampled without using
prediction outcomes. This pilot does NOT measure visible-surface overlap.
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

import os

STUDY_DATA_DIR = Path(os.environ.get("CANONICAL_VIEWS_DATA", Path(__file__).resolve().parents[1] / "data")).expanduser()


HERE = Path(__file__).resolve().parent
DATA = Path(str(STUDY_DATA_DIR / "modelnet_32_60_1_23"))
EXPERIMENT = 'resnet18steps5_train_ins25_lr0.0005base1.0other1.0select_wd0.0001select0.0001_e100'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def family(name):
    if 'short' in name and 'like' not in name:
        return 'foreshortened'
    if 'planar' in name and 'short' not in name:
        return 'expanded'
    if 'like' in name and 'short' in name:
        return 'foreshortened_like'
    if 'like' in name:
        return 'expanded_like'
    return 'remainder'


def contexts(names, object_id, count, seed):
    # Shared across models and checkpoints. Never pick contexts by their scores.
    return [sorted(random.Random(f'{seed}|{object_id}|{i}').sample(sorted(names), 4))
            for i in range(count)]


def read_replacements(path, epochs):
    """Reconstruct exact five-image contexts from the five selected-image rows.

    Do not infer rollouts from flattened selection frequencies. The original
    CSV records every selected image in each actual rollout, with repeats for
    its five substitutes. Retain only requested epochs; stream the large CSV.
    """
    groups = {}
    with Path(path).open(newline='') as f:
        for row in csv.DictReader(f):
            if int(row['epoch']) not in epochs:
                continue
            if row['context'] != 'agent_only' or row['checkpoint_protocol'] != 'final_classifier_fixed':
                raise ValueError('Expected the original final-classifier/agent-only replacement protocol')
            key = (row['run'], int(row['epoch']), int(row['rollout_index']))
            g = groups.setdefault(key, {'run': key[0], 'epoch': key[1], 'rollout': key[2],
                'object_id': row['instance_id'], 'category': row['class_name'],
                'target': int(row['target']), 'checkpoint': row['checkpoint_path'],
                'initial_cam': int(row['initial_cam']), 'selected': set(), 'pairs': []})
            if (g['object_id'], g['target'], g['checkpoint']) != (row['instance_id'], int(row['target']), row['checkpoint_path']):
                raise ValueError('Inconsistent rollout records')
            if int(row['context_size']) != 5 or int(row['agent_set_size']) != 5:
                raise ValueError('Expected five distinct agent-selected images')
            g['selected'].add(row['filename'])
            g['pairs'].append((row['filename'], row['replacement_filename'],
                float(row['full_correct_logit']), float(row['replacement_correct_logit']),
                float(row['full_prediction_margin']), float(row['replacement_prediction_margin']),
                int(row['full_prediction']), int(row['replacement_prediction'])))
    if not groups:
        raise ValueError('No replacement rows at the requested epochs')
    for g in groups.values():
        g['selected'] = sorted(g['selected'])
        pairs = [(x[0], x[1]) for x in g['pairs']]
        substitutes = {x[1] for x in g['pairs']}
        if len(g['selected']) != 5 or len(pairs) != 25 or len(set(pairs)) != 25 or len(substitutes) != 5:
            raise ValueError('Incomplete rollout: expected 5 selected x 5 replacement images')
        if set(g['selected']) & substitutes:
            raise ValueError('Replacement overlaps original selected set')
    return groups


def paths_for(item, root):
    folder = root / item['category'] / 'test'
    paths = sorted(p for p in folder.glob(item['object_id'] + '_*.png')
                   if float(p.stem.split('_')[4][1:]) == 0)
    if len(paths) != 114:
        raise ValueError(f'Expected 114 images: {folder}/{item["object_id"]}; found {len(paths)}')
    return paths


def image_manifest(items, root, out):
    mapping = {}
    with (out / 'image_manifest.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['category', 'object_id', 'filename', 'sha256'])
        for item in items:
            paths = paths_for(item, root)
            mapping[item['object_id']] = paths
            for p in paths:
                w.writerow([item['category'], item['object_id'], p.name, sha(p)])
    return mapping


def duplicates(root, out):
    """Compare actual RGB pixels and bytes, without treating IDs as proof."""
    from PIL import Image, ImageChops
    report = []
    for oid in ['31f34cbd9385944181faebbdea6bd9be', '323f0787810ef9a285a030bdc6cb9884']:
        left = {p.name.split('_', 1)[1]: p for p in (root/'bench'/'train').glob(oid+'_*.png')}
        right = {p.name.split('_', 1)[1]: p for p in (root/'chair'/'train').glob(oid+'_*.png')}
        # Filenames include object-specific axis flags; also compare by camera angles.
        def pose(p): return tuple(p.stem.split('_')[2:5])
        left = {pose(p): p for p in left.values()}; right = {pose(p): p for p in right.values()}
        common = sorted(left.keys() & right.keys())
        same_bytes = same_pixels = 0
        for key in common:
            a, b = left[key], right[key]
            same_bytes += sha(a) == sha(b)
            with Image.open(a) as x, Image.open(b) as y:
                x, y = x.convert('RGB'), y.convert('RGB')
                same_pixels += x.size == y.size and ImageChops.difference(x, y).getbbox() is None
        report.append(dict(object_id=oid, categories=['bench', 'chair'],
            bench_views=len(left), chair_views=len(right), matched_camera_pairs=len(common),
            identical_bytes=same_bytes, identical_RGB_pixels=same_pixels,
            status='complete' if len(common)==114 else 'incomplete',
            limitation='Pixel equality verifies rendered inputs; it does not compare original mesh/texture files.'))
    (out/'duplicate_image_audit.json').write_text(json.dumps(report, indent=2)+'\n')


def make_model(torch, device):
    from torchvision import models, transforms
    class Recognizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Sequential(*list(models.resnet18(weights=None).children())[:-2])
            self.avgpool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = torch.nn.Linear(512, 32)
    m = Recognizer().to(device).eval()
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
    return m, transform


def load_model(torch, model, checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'state_dict' in state:
        state = state['state_dict']
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith('select_module.')}
    model.load_state_dict(state, strict=True)
    model.eval()


def features(torch, model, paths, transform, device, batch_size):
    from PIL import Image
    chunks = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for p in paths[start:start+batch_size]:
            with Image.open(p) as im:
                batch.append(transform(im.convert('RGB')))
        x = torch.stack(batch).to(device)
        chunks.append(model.avgpool(model.base(x)).flatten(1))
    return torch.cat(chunks)


def metrics(np, logits, target):
    z = np.asarray(logits, dtype='float64')
    m = z.max(axis=-1)
    logp = z[..., target] - m - np.log(np.exp(z-m[..., None]).sum(axis=-1))
    return np.exp(logp), -logp, z.argmax(axis=-1)


def validate_original_scores(np, z, margin, prediction, target, full, replacement, pair):
    """Keep the original acceptance rule; collect mismatches without censoring them."""
    values = np.asarray([z[full,target],z[replacement,target],margin[full],margin[replacement]],dtype='float64')
    original = np.asarray(pair[2:6],dtype='float64')
    if not np.isfinite(values).all() or not np.isfinite(original).all():
        raise ValueError('Non-finite original or recomputed scores; output is invalid')
    err = float(np.max(np.abs(values-original)))
    labels_match = bool(prediction[full]==pair[6] and prediction[replacement]==pair[7])
    return err, labels_match, bool(err<=0.002 and labels_match)


def package(out, plan):
    (out/'evaluation_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    paths = [p for p in out.rglob('*') if p.is_file() and p.name != 'results_to_return.tar.gz']
    with tarfile.open(out/'results_to_return.tar.gz', 'w:gz') as tf:
        for p in paths:
            tf.add(p, arcname=str(p.relative_to(out)))
    print(f'Return: {out}/results_to_return.tar.gz', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['companions', 'replacement'])
    p.add_argument('--source-seed', type=int, choices=range(5), default=0)
    p.add_argument('--epoch', type=int, choices=[10, 100], default=100)
    p.add_argument('--contexts', type=int, default=10)
    p.add_argument('--seed', type=int, default=180926)
    p.add_argument('--gpu-id', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--data-root', type=Path, default=DATA)
    p.add_argument('--replacement-csv', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): p.error('Choose a new output folder; no previous result will be overwritten.')
    if args.contexts < 2 or args.batch_size < 1: p.error('contexts >= 2 and batch-size >= 1 required')
    items = list(csv.DictReader((HERE/'paper_test_instances.csv').open()))
    if len(items)!=160 or len({x['object_id'] for x in items})!=160:
        raise ValueError('Expected the 160 distinct paper test objects')
    jobs = []; groups = None
    if args.mode == 'companions':
        reg = json.loads((HERE/'paper_mechanism_assets/registry.json').read_text())
        src = reg['sources'][str(args.source_seed)]
        bankpath = HERE/'paper_mechanism_assets'/src['bank']
        if sha(bankpath) != src['bank_sha256']: raise ValueError('Selection bank hash mismatch')
        bank = json.loads(bankpath.read_text())
        objects = {x['object_id']: x for x in bank['objects']}
        spec = src['checkpoints'][str(args.epoch)]
        ck = HERE/spec['relative_path']
        if not ck.is_file() or sha(ck)!=spec['sha256']: raise ValueError(f'Missing/wrong checkpoint: {ck}')
        jobs = [{'source_seed':args.source_seed, 'checkpoint':str(ck), 'sha256':spec['sha256']}]
    else:
        source = args.replacement_csv
        if source is None:
            candidates = [HERE/'meta_logs'/EXPERIMENT/'view_contribution/agent_only_final_classifier_cams_10_repl5_seed42/selected_to_unselected_replacements.csv',
                          HERE/'meta_logs/rgb'/EXPERIMENT/'view_contribution/agent_only_final_classifier_cams_10_repl5_seed42/selected_to_unselected_replacements.csv']
            source = next((x for x in candidates if x.is_file()), None)
        if source is None or not source.is_file(): p.error('Original replacement CSV missing; supply --replacement-csv with its actual path')
        groups = read_replacements(source, {args.epoch})
        for ck in sorted({g['checkpoint'] for g in groups.values()}):
            if not Path(ck).is_file(): raise ValueError(f'Missing original checkpoint: {ck}')
            jobs.append({'checkpoint':ck, 'sha256':sha(ck)})
        if len(jobs)!=5: raise ValueError(f'Expected five original source models; found {len(jobs)}')
    for item in items: paths_for(item, args.data_root)
    torch = device = None
    if args.execute:
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use an allocated GPU server')
        device = torch.device(f'cuda:{args.gpu_id}'); torch.cuda.set_device(device)
        torch.ones(1, device=device).sum().item()
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True)
    plan = dict(protocol='E10_context_pilot_v1' if args.mode=='companions' else 'replacement_probability_audit_v2',
        new_training=False, completed=False, execution_requested=args.execute, jobs=jobs,
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        script_sha256=sha(__file__), instances_sha256=sha(HERE/'paper_test_instances.csv'),
        units='models and objects; repeated contexts/pairs are not independent training runs',
        image_features='ResNet-18, spatial mean; maximum across images; original 32-category linear head',
        softmax_temperature=1, calibrated_probabilities=False)
    if groups is not None:
        plan.update(original_csv=str(source), original_csv_sha256=sha(source), rollouts=len(groups),
            original_row_count=sum(len(g['pairs']) for g in groups.values()),
            original_scores_must_match_absolute_tolerance=0.002,
            validation_policy='Collect every comparison, preserve all mismatches, do not accept failed reproduction',
            accepted_for_manuscript=False)
    else:
        plan.update(bank_sha256=sha(bankpath), companions=4, focal_candidates_per_context=110,
            surfaces_measured=False, context_selection='random, shared across models, outcome-independent')
    (args.output/'evaluation_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if not args.execute:
        print('Preflight passed. No inference or training. Use --execute with a DIFFERENT output directory.')
        return
    import numpy as np
    mapping = image_manifest(items, args.data_root, args.output)
    duplicates(args.data_root, args.output)
    model, transform = make_model(torch, device)
    (args.output/'logits').mkdir()
    counts = 0; largest_error = 0.
    validation_errors=[]; validation_failed=0; prediction_mismatches=0; model_validation=[]
    with torch.inference_mode():
        if args.mode=='companions':
            load_model(torch, model, jobs[0]['checkpoint'])
            fields=['source_seed','epoch','object_id','class_idx','context_id','focal_filename',
                'family','planar_flag','selection_count','single_probability','context_probability',
                'combined_probability','probability_gain','loss_reduction','correctness_gain']
            with gzip.open(args.output/'context_trials.csv.gz','wt',newline='') as f:
                w=csv.writer(f);w.writerow(fields)
                for oi,item in enumerate(items):
                    oid=item['object_id']; y=int(item['class_idx']);paths=mapping[oid]
                    names=[x.name for x in paths]; pos={n:i for i,n in enumerate(names)}
                    if sorted(objects[oid]['candidates'])!=names: raise ValueError('Selection-bank image mismatch')
                    freq=objects[oid]['early_counts' if args.epoch==10 else 'late_counts']
                    fs=features(torch,model,paths,transform,device,args.batch_size)
                    solo=model.classifier(fs).cpu().numpy();sp,sl,sc=metrics(np,solo,y)
                    cs=contexts(names,oid,args.contexts,args.seed);cl=[];added=[];fi=[];ci=[]
                    for i,context in enumerate(cs):
                        cf=fs[[pos[n] for n in context]].max(0).values
                        base=model.classifier(cf).cpu().numpy();bp,bl,bc=metrics(np,base,y);cl.append(base)
                        focal=[j for j,n in enumerate(names) if n not in context]
                        logits=model.classifier(torch.maximum(fs[focal],cf)).cpu().numpy()
                        pp,ll,cc=metrics(np,logits,y)
                        added.append(logits);fi.extend(focal);ci.extend([i]*len(focal))
                        for k,j in enumerate(focal):
                            w.writerow([args.source_seed,args.epoch,oid,y,i,names[j],family(names[j]),
                                int('_planar' in names[j]),freq.get(names[j],0),sp[j],float(bp),pp[k],
                                pp[k]-bp,bl-ll[k],int(cc[k]==y)-int(bc==y)])
                            counts+=1
                    np.savez_compressed(args.output/'logits'/f'{oid}.npz',
                        filenames=np.asarray(names),single_logits=solo,context_logits=np.asarray(cl),
                        combined_logits=np.concatenate(added),context_id=np.asarray(ci),focal_index=np.asarray(fi),
                        companion_indices=np.asarray([[pos[n] for n in c] for c in cs]),class_idx=y)
                    print(f'E10 seed {args.source_seed}: {oi+1}/160 objects',flush=True)
        else:
            by_ck=defaultdict(lambda:defaultdict(list))
            for g in groups.values():by_ck[g['checkpoint']][g['object_id']].append(g)
            fields=['run','epoch','object_id','class_idx','rollout_index','filename','replacement_filename',
                'view_family','full_probability','replacement_probability','probability_difference',
                'full_loss','replacement_loss','loss_increase','full_correct','replacement_correct',
                'raw_logit_difference_recomputed','raw_margin_difference_recomputed',
                'original_max_score_error','original_predictions_match','original_validation_pass']
            mismatch_fields=['run','object_id','rollout_index','filename','replacement_filename',
                'full_score_original','replacement_score_original','full_margin_original','replacement_margin_original',
                'full_score_recomputed','replacement_score_recomputed','full_margin_recomputed','replacement_margin_recomputed',
                'full_prediction_original','replacement_prediction_original','full_prediction_recomputed','replacement_prediction_recomputed',
                'max_score_error','predictions_match']
            with gzip.open(args.output/'replacement_probabilities.csv.gz','wt',newline='') as f, \
                    gzip.open(args.output/'original_score_mismatches.csv.gz','wt',newline='') as mf:
                w=csv.writer(f);w.writerow(fields)
                mw=csv.writer(mf);mw.writerow(mismatch_fields)
                for job_idx,job in enumerate(jobs):
                    load_model(torch,model,job['checkpoint'])
                    job_errors=[];job_failed=0;job_pred_failed=0
                    for oi,item in enumerate(items):
                        oid=item['object_id']; y=int(item['class_idx']); paths=mapping[oid]
                        gs=by_ck[job['checkpoint']].get(oid,[])
                        if not gs:raise ValueError(f'Missing replacement object {oid}')
                        names=[x.name for x in paths];pos={n:i for i,n in enumerate(names)}
                        fs=features(torch,model,paths,transform,device,args.batch_size)
                        sets=[]; refs=[]
                        for g in sorted(gs,key=lambda g:g['rollout']):
                            full=len(sets);sets.append([pos[n] for n in g['selected']])
                            for pair in g['pairs']:
                                a,b=pair[:2]; ix=len(sets)
                                sets.append([pos[n] for n in g['selected'] if n!=a]+[pos[b]])
                                refs.append((g,pair,full,ix))
                        z=model.classifier(fs[torch.tensor(sets,device=device)].max(1).values).cpu().numpy()
                        if not np.isfinite(z).all():raise ValueError(f'Non-finite logits: run {job_idx}, object {oid}')
                        # Save all 32 scores BEFORE comparison, including every failing case.
                        np.savez_compressed(args.output/'logits'/f'run{job_idx}_{oid}.npz',
                            logits=z,filenames=np.asarray(names),input_indices=np.asarray(sets),class_idx=y)
                        pr,loss,pred=metrics(np,z,y);marg=np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2]
                        for g,pair,a,b in refs:
                            err,labels_match,passed=validate_original_scores(np,z,marg,pred,y,a,b,pair)
                            largest_error=max(largest_error,float(err))
                            validation_errors.append(err);job_errors.append(err)
                            validation_failed+=int(not passed);job_failed+=int(not passed)
                            prediction_mismatches+=int(not labels_match);job_pred_failed+=int(not labels_match)
                            if not passed:
                                mw.writerow([g['run'],oid,g['rollout'],pair[0],pair[1],*pair[2:6],
                                    z[a,y],z[b,y],marg[a],marg[b],*pair[6:8],pred[a],pred[b],err,int(labels_match)])
                            w.writerow([g['run'],args.epoch,oid,y,g['rollout'],pair[0],pair[1],family(pair[0]),
                                pr[a],pr[b],pr[a]-pr[b],loss[a],loss[b],loss[b]-loss[a],int(pred[a]==y),
                                int(pred[b]==y),float(z[a,y]-z[b,y]),float(marg[a]-marg[b]),err,int(labels_match),int(passed)]);counts+=1
                        if (oi+1)%10==0:
                            print(f'Replacement model {job_idx+1}/{len(jobs)}: {oi+1}/160 objects; '
                                  f'{job_failed} validation failures retained',flush=True)
                    model_validation.append(dict(model_index=job_idx,checkpoint_sha256=job['sha256'],
                        rows=len(job_errors),failed_comparisons=job_failed,prediction_mismatches=job_pred_failed,
                        max_score_error=max(job_errors),score_error_percentiles=np.percentile(job_errors,[50,95,99,100]).tolist()))
                    print(f'Replacement: {job_idx+1}/{len(jobs)} models',flush=True)
    plan.update(completed=True,rows=counts,max_original_score_error=largest_error if groups is not None else None)
    if groups is not None:
        if counts!=plan['original_row_count']:raise ValueError('Incomplete comparison count; do not use output')
        plan.update(inference_complete=True,original_score_validation_passed=validation_failed==0,
            failed_comparisons=validation_failed,prediction_mismatches=prediction_mismatches,
            score_error_percentiles=np.percentile(validation_errors,[50,95,99,100]).tolist(),
            model_validation=model_validation,accepted_for_manuscript=False)
        if validation_failed:
            print('Inference complete, but original-score validation FAILED. All mismatches are retained. '
                  'Return the archive for audit; do not use probabilities as verified paper results.',flush=True)
    package(args.output,plan)


if __name__=='__main__':
    main()
