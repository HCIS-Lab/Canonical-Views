"""Run the matched, exhaustive held-out final-view comparison using the archived E22 features."""
import argparse
from collections import OrderedDict
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np

CAMERAS = 114
EPOCHS = (10, 30, 60, 100)
ENDS = (10, 100)
ARMS = [(epoch, epoch) for epoch in EPOCHS] + [(10, 100), (100, 10)]
NAMES = ('before_probability', 'before_loss', 'before_correct', 'expanded_count',
         'expanded_probability_gain', 'other_probability_gain', 'expanded_loss_reduction',
         'other_loss_reduction', 'expanded_accuracy_gain', 'other_accuracy_gain',
         'chosen_expanded', 'chosen_probability_gain', 'chosen_loss_reduction', 'chosen_accuracy_gain')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rebuild(storage, offset, shape, strides, *_):
    return storage, offset, shape, strides


class TensorMetadata(pickle.Unpickler):
    """Read only the storage metadata used by these verified contiguous PyTorch weights."""
    def find_class(self, module, name):
        allowed = {('torch', 'FloatStorage'): '<f4', ('torch', 'LongStorage'): '<i8',
                   ('collections', 'OrderedDict'): OrderedDict, ('torch._utils', '_rebuild_tensor_v2'): rebuild}
        return allowed[(module, name)]

    def persistent_load(self, data):
        kind, dtype, key, _, length = data
        assert kind == 'storage'
        return dtype, key, length


def weights(file_bytes):
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
        meta = next(s for s in z.namelist() if s.endswith('/data.pkl'))
        root = meta.removesuffix('data.pkl')
        state = TensorMetadata(io.BytesIO(z.read(meta))).load()
        result = {}
        for name, (storage, offset, shape, stride) in state.items():
            if not name.startswith(('classifier.', 'select_module.')):
                continue
            dtype, key, length = storage
            buf = np.frombuffer(z.read(root + 'data/' + key), dtype=dtype)
            assert len(buf) == length and offset == 0 and np.prod(shape) == length
            value = buf.reshape(shape)
            assert value.strides == tuple(value.itemsize * s for s in stride) and np.isfinite(value).all()
            result[name.removeprefix('select_module.')] = value.squeeze(axis=(2, 3)) if len(shape) == 4 else value
    return result


def linear(x, w, prefix):
    return x @ w[prefix + '.weight'].T + w[prefix + '.bias']


def policy_choice(pooled, seen, w):
    camera = np.maximum(0, linear(seen.astype(np.float32) @ w['cam_emb'], w, 'emb_branch.0'))
    image = np.maximum(0, linear(pooled, w, 'feat_branch.0'))
    values = linear(camera + image, w, 'value_head')
    return np.where(seen, -np.inf, values).argmax(axis=1)


def sequences(features, w):
    ids = np.arange(CAMERAS)
    seen = np.eye(CAMERAS, dtype=bool)
    pooled = features.copy()
    actions = [ids]
    for _ in range(5):
        choice = policy_choice(pooled, seen, w)
        assert not seen[ids, choice].any()
        actions.append(choice)
        seen[ids, choice] = True
        pooled = np.maximum(pooled, features[choice])
    return np.stack(actions, axis=1).astype(np.uint8)


def outcomes(logits, target):
    z = logits.astype(np.float64)
    m = z.max(axis=-1)
    loss = (m - z[..., target]) + np.log(np.exp(z - m[..., None]).sum(axis=-1))
    return np.exp(-loss), loss, (z.argmax(axis=-1) == target).astype(float)


def score(features, w, target, family, ordered):
    prefix = ordered[:, :5]
    selected = ordered[:, 5]
    rows = np.arange(CAMERAS)
    available = np.ones((CAMERAS, CAMERAS), dtype=bool)
    available[rows[:, None], prefix] = False
    assert available[rows, selected].all() and (available.sum(axis=1) == 109).all()
    expanded, other = available & family, available & ~family
    assert expanded.any(axis=1).all() and other.any(axis=1).all()
    pooled = features[prefix].max(axis=1)
    p0, loss0, hit0 = outcomes(linear(pooled, w, 'classifier'), target)
    # Bound temporary memory; compute all legal alternatives for each initial view.
    all_scores = []
    for i in range(0, CAMERAS, 24):
        additions = np.maximum(pooled[i:i+24, None, :], features)
        z = linear(additions.reshape(-1, features.shape[1]), w, 'classifier').reshape(-1, CAMERAS, 32)
        all_scores.append(z)
    p, loss, hit = outcomes(np.concatenate(all_scores), target)
    differences = [p - p0[:, None], loss0[:, None] - loss, hit - hit0[:, None]]
    values = [p0, loss0, hit0, expanded.sum(axis=1)]
    for change in differences:
        values.extend([(change * mask).sum(axis=1) / mask.sum(axis=1) for mask in (expanded, other)])
    values.extend([family[selected], *[change[rows, selected] for change in differences]])
    return np.column_stack(values)


def load_object(source, receipts, epoch, target, oid, w):
    name = f'vectors/epoch{epoch}_class{target}_{oid}.npz'
    raw = (source / name).read_bytes()
    assert digest(raw) == receipts[name]
    with np.load(io.BytesIO(raw)) as z:
        f = z['features']
        assert f.shape == (CAMERAS, 512) and f.dtype == np.float32 and np.min(f) >= 0 and np.isfinite(f).all()
        logit_error = float(np.max(np.abs(linear(f, w, 'classifier') - z['single_logits'])))
        # Reproduce the archived E22 greedy next camera after a forced candidate.
        ctx = z['contexts'][0]
        ids = z['candidate_cameras'][0]
        seen = np.zeros((len(ids), CAMERAS), dtype=bool)
        seen[:, ctx] = True
        seen[np.arange(len(ids)), ids] = True
        pooled = np.maximum(f[ctx].max(0), f[ids])
        greedy = policy_choice(pooled, seen, w)
        policy_errors = int(np.sum(greedy != z['next_cameras'][0]))
        added_error = float(np.max(np.abs(linear(pooled, w, 'classifier') - z['added_logits'][0])))
        return f, max(logit_error, added_error), policy_errors


def read_images(source, items):
    pose = json.loads((source/'source/paper_pose_table.json').read_text())
    groups = {(x['category'], x['object_id']): [] for x in items}
    with (source/'images.csv').open() as handle:
        for row in csv.DictReader(handle):
            name = row['filename']
            angles = '_'.join(str(float(s[1:])) for s in name.split('_')[2:5])
            camera = int(row['camera'])
            group = groups[row['category'], row['object_id']]
            assert camera == pose[angles] == len(group)
            group.append('short' not in name and ('like' in name or 'planar' in name))
    assert all(len(g) == CAMERAS for g in groups.values())
    return groups


def evaluate(source, model_root, seed, out):
    plan = json.loads((source/'evaluation_plan.json').read_text())
    assert plan['completed'] and plan['source_seed'] == seed
    receipts = {x['file']: x['sha256'] for x in json.loads((source/'RECEIVED_FILES.json').read_text())['files']}
    for name in ['evaluation_plan.json', 'images.csv', 'source/paper_test_instances.csv', 'source/paper_pose_table.json']:
        assert digest((source/name).read_bytes()) == receipts[name]
    models = {}
    logs = {}
    hashes = {}
    for job in plan['jobs']:
        epoch = job['epoch']
        path = model_root / job['checkpoint'].split('MVSelect-main/')[1]
        state = path.read_bytes()
        assert digest(state) == job['sha256']
        hashes[epoch] = job['sha256']
        models[epoch] = weights(state)
        entries = [json.loads(line) for line in (path.parent/'paper_epoch_metrics.jsonl').read_text().splitlines()]
        logs[epoch] = next(x for x in entries if x['epoch'] == epoch)
    assert set(models) == set(EPOCHS)
    with (source/'source/paper_test_instances.csv').open() as handle:
        items = list(csv.DictReader(handle))
    assert len(items) == 160 and len(set((x['category'], x['object_id']) for x in items)) == 160
    groups = read_images(source, items)
    output = np.empty((len(items), len(ARMS), CAMERAS, len(NAMES)), dtype=float)
    traces = np.empty((len(items), len(EPOCHS), CAMERAS, 6), dtype=np.uint8)
    err = 0.
    policy_errors = 0
    for i, item in enumerate(items):
        target, oid = int(item['class_idx']), item['object_id']
        features = {}
        family = np.asarray(groups[item['category'], oid])
        for j, epoch in enumerate(EPOCHS):
            f, residual, mismatches = load_object(source, receipts, epoch, target, oid, models[epoch])
            err, policy_errors = max(err, residual), policy_errors + mismatches
            features[epoch] = f
            traces[i, j] = sequences(f, models[epoch])
        for j, (policy, recognizer) in enumerate(ARMS):
            output[i, j] = score(features[recognizer], models[recognizer], target, family, traces[i, EPOCHS.index(policy)])
    hist = []
    for j, epoch in enumerate(EPOCHS):
        log = logs[epoch]
        counts = np.bincount(traces[:, j, :, 1:].ravel(), minlength=CAMERAS)
        actual_hits = output[:, j, :, 2] + output[:, j, :, -1]
        accuracy = float(100 * actual_hits.mean())
        actual_loss = float((output[:, j, :, 1] - output[:, j, :, -2]).mean())
        count_error = int(np.abs(counts - np.asarray(log['selection_counts_by_camera'])).sum())
        class_rates = [100 * actual_hits[[int(item['class_idx']) == c for item in items]].mean() for c in range(32)]
        hist.append(dict(epoch=epoch, choices=int(counts.sum()), camera_count_abs_error=count_error,
                         replay_accuracy=accuracy, logged_accuracy=log['policy_accuracy_pct'],
                         max_class_accuracy_error_pp=float(np.max(np.abs(np.array(class_rates)-log['per_class_accuracy']))),
                         replay_loss=actual_loss, logged_loss=log['policy_loss']))
    assert np.isfinite(output).all()
    np.savez_compressed(out/f'run{seed}.npz', data=output, sequences=traces, columns=NAMES, epochs=EPOCHS, arms=ARMS,
                        object_ids=[x['object_id'] for x in items], categories=[int(x['class_idx']) for x in items])
    check = dict(seed=seed, checkpoint_sha256=hashes, verified_feature_files=640, max_archived_logit_error=err,
                 archived_greedy_checks=len(items)*len(EPOCHS)*110, archived_greedy_mismatches=policy_errors,
                 original_endpoint_replay=hist)
    (out/f'validation{seed}.json').write_text(json.dumps(check, indent=2)+'\n')
    print(json.dumps(check), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives', type=Path)
    p.add_argument('model_root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seeds', nargs='+', type=int, choices=range(5))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        evaluate(a.archives/f'paper_e22_seed{seed}_20260920', a.model_root, seed, a.output)
