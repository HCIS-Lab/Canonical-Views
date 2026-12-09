#!/usr/bin/env python3
"""E30: exchange actual saved image sets between frozen E27 and E29 recognizers.

No selector inference, training, new image sampling or checkpoint modification.
Default invocation is read-only preflight. Use --execute for one seed on CUDA.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import sys
import tarfile
import traceback
import numpy as np

PROTOCOL = 'E30_saved_set_crossover_v1'
CONDITIONS = ('free', 'no_expanded')
HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_join(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and '..' not in p.parts, 'Unsafe relative path: ' + str(p))
    return Path(root) / p


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    require(bool(rows), 'Refusing to write an empty results table')
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    # Replace our own status atomically; never alter input receipts or checkpoints.
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def parse_sequence(row):
    seq = [int(row['initial_camera'])] + [int(x) for x in row['selected_cameras'].split(';')]
    require(len(seq) == len(set(seq)) == 6 and all(0 <= x < 114 for x in seq),
            'Expected six distinct valid camera indices')
    return seq


def load_inputs(seed, bundle=HERE):
    bundle = Path(bundle)
    registry = json.loads((bundle / 'paper_crossover_registry.json').read_text())
    require(registry['protocol'] == PROTOCOL and registry['epoch'] == 100,
            'Wrong evaluation protocol or checkpoint epoch')
    require(seed in registry['seeds'], 'Unknown seed')
    inputs = bundle / 'paper_crossover_inputs'
    for name, digest in registry['input_files'].items():
        p = safe_join(inputs, name)
        require(p.is_file() and sha(p) == digest, 'Changed/missing bundled record: ' + name)
    image_rows = read_rows(inputs / registry['images'])
    image_groups = defaultdict(list)
    for row in image_rows:
        key = (int(row['class_idx']), row['object_id'])
        require(row['category'] == registry['classes'][key[0]], 'Category-index mismatch')
        safe_join(Path('.'), row['relative_path'])
        image_groups[key].append(row)
    keys = sorted(image_groups)
    require(len(keys) == registry['n_objects'] == 160, 'Expected all 160 test objects')
    require(Counter(c for c, _ in keys) == Counter({c: 5 for c in range(32)}),
            'Expected five held-out objects per category')
    images = []
    for key in keys:
        rows = sorted(image_groups[key], key=lambda r: int(r['camera_index']))
        require([int(r['camera_index']) for r in rows] == list(range(114)),
                'Missing or duplicate camera index')
        require(len({r['relative_path'] for r in rows}) == 114, 'Repeated image path')
        images.append(rows)
    key_index = {key: i for i, key in enumerate(keys)}
    sequences, references = {}, {}
    for label in CONDITIONS:
        spec = registry['runs'][str(seed)][label]
        plan = json.loads((inputs / spec['plan']).read_text())
        expected = 'free' if label == 'free' else 'foreshortened_family_remainder'
        require(plan['job']['seed'] == seed and plan['job']['condition'] == expected,
                'Training condition/seed mismatch')
        require(plan['initial_weights_sha256'] == spec['initial_tensor_sha256'],
                'Initialization receipt mismatch')
        records = [r for r in plan['checkpoints'] if Path(r['path']).name == 'model_e100.pth']
        require(len(records) == 1 and records[0]['sha256'] == spec['checkpoint_sha256'],
                'Final checkpoint receipt mismatch')
        if label == 'free':
            receipt = json.loads((inputs / f'seed{seed}_free_completion.json').read_text())
            require(receipt['training_complete'] and receipt['verified_epochs'] == 100 and
                    receipt['training_plan_sha256'] == sha(inputs / spec['plan']),
                    'E27 recovery receipt does not verify this completed run')
        else:
            require(plan['completed'] and plan['returncode'] == 0 and
                    plan['initial_weights_match_baseline'], 'E29 is not verified complete')
        seqs = [dict() for _ in keys]
        for row in read_rows(inputs / spec['episodes']):
            require(int(row['epoch']) == 100 and row['split'] == 'test', 'Not an endpoint test sequence')
            oi = key_index[(int(row['class_idx']), row['object_id'])]
            seq = parse_sequence(row)
            require(seq[0] not in seqs[oi], 'Duplicate initial camera for object')
            require(int(row['outside_pool_count']) == 0, 'Recorded out-of-pool image')
            seqs[oi][seq[0]] = seq
        refs = {}
        for row in read_rows(inputs / spec['reference']):
            oi = key_index[(int(row['class_idx']), row['object_id'])]
            require(oi not in refs and int(row['epoch']) == 100, 'Duplicate/wrong-epoch reference')
            require(math.isfinite(float(row['category_loss'])) and float(row['category_loss']) >= 0,
                    'Invalid reference loss')
            require(0 <= float(row['accuracy_pct']) <= 100, 'Invalid reference accuracy')
            refs[oi] = row
        require(set(refs) == set(range(160)), 'Missing reference object')
        for oi, rows in enumerate(images):
            allowed = {i for i, r in enumerate(rows) if label == 'free' or
                       r['view_type'] not in ('expanded', 'expanded_like')}
            require(set(seqs[oi]) == allowed, 'Missing or extra eligible initial cameras')
            require(int(refs[oi]['n_initial_cameras']) == len(allowed) and
                    int(refs[oi]['n_choices']) == 5 * len(allowed), 'Reference denominator mismatch')
            for seq in seqs[oi].values():
                require(set(seq) <= allowed, 'Excluded image in saved set')
            expanded_count = sum(rows[i]['view_type'] in ('expanded', 'expanded_like')
                                 for seq in seqs[oi].values() for i in seq[1:])
            planar_count = sum(int(rows[i]['planar']) for seq in seqs[oi].values() for i in seq[1:])
            n = 5 * len(allowed)
            require(abs(expanded_count / n - float(refs[oi]['expanded_share']) -
                        float(refs[oi]['expanded_like_share'])) < 1e-6, 'Saved type counts mismatch')
            require(abs(planar_count / n - float(refs[oi]['planar_share'])) < 1e-6,
                    'Saved planarity counts mismatch')
        sequences[label], references[label] = seqs, refs
    a, b = [registry['runs'][str(seed)][c]['initial_tensor_sha256'] for c in CONDITIONS]
    require(a == b, 'Seed pair did not start from identical model tensors')
    common = [sorted(set(sequences['free'][i]) & set(sequences['no_expanded'][i])) for i in range(160)]
    require(all(common) and all(set(c) == set(sequences['no_expanded'][i]) for i, c in enumerate(common)),
            'Common-start comparison unexpectedly drops an E29 start')
    return dict(registry=registry, keys=keys, images=images, sequences=sequences,
                references=references, common=common, seed=seed)


def preflight(data, repo_root, data_root):
    missing = [str(safe_join(data_root, row['relative_path']))
               for rows in data['images'] for row in rows
               if not safe_join(data_root, row['relative_path']).is_file()]
    require(not missing, f'Missing {len(missing)} dataset images; first: {missing[:3]}')
    checkpoints = {}
    for label in CONDITIONS:
        spec = data['registry']['runs'][str(data['seed'])][label]
        p = safe_join(repo_root, spec['checkpoint'])
        require(p.is_file(), 'Missing existing final checkpoint: ' + str(p))
        require(sha(p) == spec['checkpoint_sha256'], 'Checkpoint hash differs: ' + str(p))
        checkpoints[label] = p
    return checkpoints


def metric_arrays(logits, targets):
    z = np.asarray(logits, dtype=np.float64)
    target = np.asarray(targets, dtype=np.int64)
    require(z.ndim == 2 and z.shape[0] == len(target) and np.isfinite(z).all(), 'Invalid category scores')
    require(np.all((target >= 0) & (target < z.shape[1])), 'Invalid category target')
    shifted = z - z.max(axis=1, keepdims=True)
    loss = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(z)), target]
    return dict(category_loss=loss, correct_probability=np.exp(-loss),
                accuracy_pct=100.0 * (z.argmax(axis=1) == target))


def validate_own(predictions, references, thresholds, condition):
    rows = []
    for oi in sorted(references):
        result = predictions[oi]
        stats = metric_arrays(result['logits'], np.full(len(result['starts']), int(references[oi]['class_idx'])))
        ref = references[oi]
        actual_acc = float(stats['accuracy_pct'].mean())
        actual_loss = float(stats['category_loss'].mean())
        acc_diff = actual_acc - float(ref['accuracy_pct'])
        loss_diff = actual_loss - float(ref['category_loss'])
        passed = abs(acc_diff) <= thresholds['accuracy_atol_pp'] and abs(loss_diff) <= (
            thresholds['loss_atol'] + thresholds['loss_rtol'] * abs(float(ref['category_loss'])))
        rows.append(dict(recognizer=condition, class_idx=int(ref['class_idx']), object_id=ref['object_id'],
                         n_initial_cameras=len(result['starts']), saved_accuracy_pct=float(ref['accuracy_pct']),
                         reproduced_accuracy_pct=actual_acc, accuracy_difference_pp=acc_diff,
                         saved_category_loss=float(ref['category_loss']), reproduced_category_loss=actual_loss,
                         category_loss_difference=loss_diff, passed=passed))
    return rows


def load_recognizer(path, device):
    import torch
    from torchvision.models import resnet18
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'state_dict' in state:
        state = state['state_dict']
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    require(tuple(state['classifier.weight'].shape) == (32, 512) and
            tuple(state['classifier.bias'].shape) == (32,), 'Not the paper 32-category ResNet-18')
    network = resnet18(weights=None)  # No download and no replacement pretrained weights.
    base = torch.nn.Sequential(*list(network.children())[:-2])
    base.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith('base.')}, strict=True)
    encoder = torch.nn.Sequential(base, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).to(device).eval()
    head = torch.nn.Linear(512, 32).to(device).eval()
    head.load_state_dict({k: state['classifier.' + k] for k in ('weight', 'bias')}, strict=True)
    for model in (encoder, head):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return encoder, head


def encode_images(data, encoder, device, data_root, image_hashes, object_batch_size):
    import torch
    from PIL import Image
    from torchvision import transforms as T
    transform = T.Compose([T.Resize([224, 224]), T.ToTensor(),
                           T.Normalize((.485, .456, .406), (.229, .224, .225))])
    cache = []
    with torch.inference_mode():
        for offset in range(0, len(data['keys']), object_batch_size):
            groups = data['images'][offset:offset + object_batch_size]
            batch = []
            for rows in groups:
                for row in rows:
                    path = safe_join(data_root, row['relative_path'])
                    content = path.read_bytes()
                    digest = hashlib.sha256(content).hexdigest()
                    previous = image_hashes.setdefault(row['relative_path'], digest)
                    require(previous == digest, 'Image changed between recognizers: ' + str(path))
                    with Image.open(io.BytesIO(content)) as image:
                        require(image.size == (224, 224), 'Unexpected image dimensions: ' + str(path))
                        batch.append(transform(image.convert('RGB')))
            tensor = torch.stack(batch).to(device)
            features = encoder(tensor).reshape(len(groups), 114, 512)
            require(bool(torch.isfinite(features).all()), 'Non-finite image features')
            cache.extend(features.detach().cpu().unbind(0))
            print(f'Encoded {offset + len(groups)}/{len(data["keys"])} objects', flush=True)
    return cache


def score_saved_sets(features, head, sequences, device, starts=None, object_batch_size=6):
    """Reconstruct the original zero-masked maximum pooling and small head batches."""
    import torch
    output = [dict(starts=[], logits=[]) for _ in features]
    with torch.inference_mode():
        for offset in range(0, len(features), object_batch_size):
            indices = list(range(offset, min(offset + object_batch_size, len(features))))
            feat = torch.stack([features[i] for i in indices]).to(device)
            for initial in range(114):
                active = [(b, oi) for b, oi in enumerate(indices) if initial in sequences[oi]
                          and (starts is None or initial in starts[oi])]
                if not active:
                    continue
                pooled = []
                for b, oi in active:
                    seq = sequences[oi][initial]
                    require(len(seq) == 6 and len(set(seq)) == 6 and seq[0] == initial,
                            'Invalid saved recognition set')
                    # Historical pooling zeroes unselected views before the max.
                    pooled.append(feat[b, seq].amax(dim=0).clamp_min(0))
                logits = head(torch.stack(pooled)).float().cpu().numpy()
                require(np.isfinite(logits).all(), 'Non-finite category scores')
                for (_, oi), z in zip(active, logits):
                    output[oi]['starts'].append(initial)
                    output[oi]['logits'].append(z)
    for row in output:
        row['starts'] = np.asarray(row['starts'], dtype=np.int64)
        row['logits'] = np.asarray(row['logits'], dtype=np.float32)
        require(len(row['starts']) > 0, 'No evaluations for an object')
    return output


def filter_starts(predictions, common):
    filtered = []
    for oi, record in enumerate(predictions):
        lookup = {int(c): i for i, c in enumerate(record['starts'])}
        require(set(common[oi]) <= set(lookup), 'A common start is missing from own predictions')
        ix = [lookup[c] for c in common[oi]]
        filtered.append(dict(starts=np.asarray(common[oi], dtype=np.int64), logits=record['logits'][ix]))
    return filtered


def save_predictions(path, cells, data):
    model, source, objects, cameras, scores = [], [], [], [], []
    for (recognizer, selection), predictions in cells.items():
        for oi, result in enumerate(predictions):
            n = len(result['starts'])
            model.extend([recognizer] * n)
            source.extend([selection] * n)
            objects.extend([oi] * n)
            cameras.extend(result['starts'].tolist())
            scores.extend(result['logits'])
    target = np.array([data['keys'][oi][0] for oi in objects], dtype=np.int64)
    np.savez_compressed(path, recognizer=np.asarray(model), selection_source=np.asarray(source),
                        object_index=np.asarray(objects, dtype=np.int64),
                        initial_camera=np.asarray(cameras, dtype=np.int64), target=target,
                        logits=np.asarray(scores, dtype=np.float32))


def summarize_cells(cells, data):
    object_rows = []
    measures = ('category_loss', 'accuracy_pct', 'correct_probability')
    means = {}
    for (recognizer, selection), predictions in cells.items():
        for oi, result in enumerate(predictions):
            cat, obj = data['keys'][oi]
            require(result['starts'].tolist() == data['common'][oi], 'Unmatched initial-camera plan')
            metrics = metric_arrays(result['logits'], np.full(len(result['starts']), cat))
            value = {m: float(metrics[m].mean()) for m in measures}
            means[recognizer, selection, oi] = value
            object_rows.append(dict(seed=data['seed'], recognizer=recognizer, selection_source=selection,
                                    object_index=oi, class_idx=cat, object_id=obj,
                                    n_initial_cameras=len(result['starts']), **value))
    contrasts = []
    for oi, (cat, obj) in enumerate(data['keys']):
        delta = {}
        for model in CONDITIONS:
            delta[model] = {m: means[model, 'no_expanded', oi][m] - means[model, 'free', oi][m]
                            for m in measures}
            contrasts.append(dict(seed=data['seed'], class_idx=cat, object_id=obj, contrast=
                                  model + '_recognizer__E29_sets_minus_unrestricted_sets', **delta[model]))
        contrasts.append(dict(seed=data['seed'], class_idx=cat, object_id=obj,
                              contrast='interaction__E29_recognizer_minus_unrestricted_recognizer',
                              **{m: delta['no_expanded'][m] - delta['free'][m] for m in measures}))
    cell_summary = []
    for model in CONDITIONS:
        for source in CONDITIONS:
            rr = [r for r in object_rows if r['recognizer'] == model and r['selection_source'] == source]
            cell_summary.append(dict(recognizer=model, selection_source=source, n_objects=len(rr),
                                     **{m: float(np.mean([r[m] for r in rr])) for m in measures}))
    contrast_summary = []
    for name in sorted({r['contrast'] for r in contrasts}):
        rr = [r for r in contrasts if r['contrast'] == name]
        contrast_summary.append(dict(contrast=name, n_objects=len(rr),
                                     **{m: float(np.mean([r[m] for r in rr])) for m in measures}))
    return object_rows, contrasts, dict(seed=data['seed'], cells=cell_summary, contrasts=contrast_summary,
        uncertainty='One seed pair only. Combine all three independent seed pairs for inference; camera starts are repeated observations.')


def package_output(out):
    archive = out / 'results_to_return.tar.gz'
    temp = out / 'results_to_return.tar.gz.tmp'
    with tarfile.open(temp, 'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in (archive, temp):
                tar.add(p, arcname=str(p.relative_to(out)))
    temp.replace(archive)
    return archive


def run_evaluation(data, checkpoints, data_root, out, gpu_id, object_batch_size, bundle=HERE):
    import torch
    import torchvision
    import PIL
    import shutil
    torch.cuda.set_device(gpu_id)
    device = torch.device('cuda', gpu_id)
    require(torch.cuda.is_available(), 'CUDA is unavailable; use an allocated GPU')
    torch.empty(1, device=device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Atomic mkdir prevents two jobs using the same shared output folder.
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(protocol=PROTOCOL, seed=data['seed'], epoch=100, completed=False,
                validation_passed=False, new_training=False, selector_evaluated=False,
                object_batch_size=object_batch_size, n_objects=len(data['keys']),
                n_common_initial_camera_trials=sum(map(len, data['common'])),
                common_starts='Exact intersection of saved allowed initial cameras, matched by category-qualified object ID.',
                primary='Category-loss difference between E29 and unrestricted image sets, compared between recognizers.',
                thresholds=data['registry']['reproduction_tolerances'],
                limitation='Only per-object accuracy and mean loss were originally saved; individual historical logits cannot be verified.',
                script_sha256=sha(__file__), registry_sha256=sha(Path(bundle) / 'paper_crossover_registry.json'),
                checkpoint_sha256={k: sha(v) for k, v in checkpoints.items()},
                checkpoint_paths={k: str(v) for k, v in checkpoints.items()},
                data_root=str(data_root), versions=dict(python=platform.python_version(), torch=torch.__version__,
                torchvision=torchvision.__version__, pillow=PIL.__version__, numpy=np.__version__, cuda=torch.version.cuda),
                device=torch.cuda.get_device_name(device), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                logical_gpu=gpu_id, cudnn_deterministic=True, cudnn_benchmark=False,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    write_json(out / 'evaluation_plan.json', plan)
    image_hashes, features, heads, own = {}, {}, {}, {}
    try:
        shutil.copy2(__file__, out / 'evaluate_paper_crossover.py')
        shutil.copy2(Path(bundle) / 'paper_crossover_registry.json', out / 'paper_crossover_registry.json')
        shutil.copytree(Path(bundle) / 'paper_crossover_inputs', out / 'paper_crossover_inputs')
        write_rows(out / 'object_index.csv', [dict(object_index=i, class_idx=c, object_id=o)
                   for i, (c, o) in enumerate(data['keys'])])
        validation = []
        for label in CONDITIONS:
            print(f'Seed {data["seed"]}: encoding frozen {label} recognizer', flush=True)
            encoder, head = load_recognizer(checkpoints[label], device)
            features[label] = encode_images(data, encoder, device, data_root, image_hashes, object_batch_size)
            heads[label] = head
            del encoder
            torch.cuda.empty_cache()
            own[label] = score_saved_sets(features[label], head, data['sequences'][label], device,
                                         object_batch_size=object_batch_size)
            validation.extend(validate_own(own[label], data['references'][label], plan['thresholds'], label))
        write_rows(out / 'image_hashes.csv', [dict(relative_path=k, sha256=v) for k, v in sorted(image_hashes.items())])
        write_rows(out / 'reproduction_by_object.csv', validation)
        save_predictions(out / 'own_set_validation_logits.npz', {(k, k): v for k, v in own.items()}, data)
        bad = [r for r in validation if not r['passed']]
        write_json(out / 'validation_report.json', dict(passed=not bad, thresholds=plan['thresholds'],
                   objects_checked=len(validation), failed_objects=bad,
                   max_accuracy_difference_pp=max(abs(r['accuracy_difference_pp']) for r in validation),
                   max_category_loss_difference=max(abs(r['category_loss_difference']) for r in validation)))
        require(not bad, f'Historical reproduction failed for {len(bad)} recognizer/object pairs. '
                        'Cross-over not evaluated. Return the diagnostic archive; do not change tolerances.')
        plan['validation_passed'] = True
        write_json(out / 'evaluation_plan.json', plan)
        print('Both recognizers reproduce recorded object-level accuracy and loss. Evaluating exchanged sets.', flush=True)
        cells = {}
        for model in CONDITIONS:
            for source in CONDITIONS:
                cells[model, source] = filter_starts(own[model], data['common']) if model == source else score_saved_sets(
                    features[model], heads[model], data['sequences'][source], device,
                    starts=data['common'], object_batch_size=object_batch_size)
        object_rows, contrasts, summary = summarize_cells(cells, data)
        write_rows(out / 'crossover_by_object.csv', object_rows)
        write_rows(out / 'paired_object_contrasts.csv', contrasts)
        save_predictions(out / 'crossover_logits.npz', cells, data)
        write_json(out / 'summary.json', summary)
        set_rows = []
        for source in CONDITIONS:
            for oi, (cat, obj) in enumerate(data['keys']):
                for cam in data['common'][oi]:
                    seq = data['sequences'][source][oi][cam]
                    set_rows.append(dict(seed=data['seed'], selection_source=source, object_index=oi,
                        class_idx=cat, object_id=obj, initial_camera=cam,
                        six_cameras=';'.join(map(str, seq)),
                        expanded_family_images=sum(data['images'][oi][c]['view_type'] in ('expanded', 'expanded_like') for c in seq)))
        write_rows(out / 'common_input_sets.csv.gz', set_rows)
        require(all(sha(p) == plan['checkpoint_sha256'][k] for k, p in checkpoints.items()),
                'Checkpoint changed during evaluation')
        plan.update(completed=True, evaluated_cells=4, per_cell_trials=plan['n_common_initial_camera_trials'])
        print('Cross-over complete for seed ' + str(data['seed']), flush=True)
        return True
    except BaseException as error:
        plan.update(completed=False, error=str(error), error_type=type(error).__name__)
        (out / 'error.txt').write_text(traceback.format_exc())
        print('Stopped: ' + str(error), file=sys.stderr, flush=True)
        return False
    finally:
        if image_hashes and not (out / 'image_hashes.csv').exists():
            write_rows(out / 'image_hashes.csv', [dict(relative_path=k, sha256=v) for k, v in sorted(image_hashes.items())])
        write_json(out / 'evaluation_plan.json', plan)
        print('Return ' + str(package_output(out)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--seed', type=int, choices=(0, 1, 2))
    select.add_argument('--preflight-all', action='store_true', help='Check all three pairs without GPU use or output creation.')
    parser.add_argument('--repo-root', type=Path, default=HERE)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--object-batch-size', type=int, default=6, help='Default matches the original test batches; lower only for memory constraints.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.preflight_all and args.execute:
        parser.error('--preflight-all is read-only; execute one --seed per job.')
    if not 1 <= args.object_batch_size <= 6:
        parser.error('--object-batch-size must be between 1 and 6')
    if args.execute and args.output is None:
        parser.error('--execute requires --output')
    if args.execute and args.output.exists():
        receipt = args.output / 'evaluation_plan.json'
        status = json.loads(receipt.read_text()).get('completed') if receipt.exists() else 'unknown'
        parser.error(f'Output folder already exists (completed={status}): {args.output}. '
                     'Do not start a duplicate job. If complete, return its results_to_return.tar.gz; '
                     'if failed, return that diagnostic archive. Existing files are preserved.')
    try:
        for seed in range(3) if args.preflight_all else [args.seed]:
            data = load_inputs(seed)
            root = args.data_root or Path(data['registry']['data_root'])
            checkpoints = preflight(data, args.repo_root, root)
            print(f'Preflight passed: seed {seed}, two verified final checkpoints, 160 objects, '
                  f'{sum(map(len, data["common"]))} common initial-camera trials. No training.', flush=True)
            if args.execute:
                passed = run_evaluation(data, checkpoints, root, args.output.resolve(), args.gpu_id, args.object_batch_size)
                if not passed:
                    return 2
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
