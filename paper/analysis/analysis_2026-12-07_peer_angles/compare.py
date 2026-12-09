"""Run from any directory using Python with numpy and pandas."""
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import hashlib
import json

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
ARCH = ARCHIVE_ROOT / 'audit_2026-09-21_e22_e23/received'
PRIOR = ROOT / 'analysis_2026-12-07_same_camera'
BANK = ARCHIVE_ROOT / 'audit_2026-09-22_selection_scope/code/paper_selection_descriptor_bank.csv.gz'
CUES = ['ellipse_aspect_ratio', 'bilateral_symmetry', 'edge_entropy']
METRICS = ['accuracy', 'probability', 'four_plus_one_accuracy']
CAM = np.arange(114)
PAIR_A, PAIR_B = np.triu_indices(114, k=1)
VARIANTS = {'primary': (.25, .10, .25), 'tighter': (.15, .05, .125),
            'common_cues': (.25, 1, 100), 'common_cues_and_general': (.25, .10, .25)}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive(seed):
    return ARCH / f'paper_e22_seed{seed}_20260920'


def rank(x):
    return pd.Series(x).rank().to_numpy() / len(x)


def match(z, peers, general, limits, common_only=False):
    cue_limit, rank_limit, share_limit = limits
    p, g = rank(peers), rank(general)
    a, b = PAIR_A, PAIR_B
    diff = np.abs(z[a] - z[b])
    keep = ((diff.max(axis=1) <= cue_limit) &
            (np.abs(p[a] - p[b]) >= .25) &
            (np.abs(g[a] - g[b]) <= rank_limit) &
            (np.abs(general[a] - general[b]) <= share_limit))
    if common_only:
        keep &= ((np.maximum(p[a], p[b]) >= .90) & (np.minimum(p[a], p[b]) <= .75) &
                 (np.maximum(peers[a], peers[b]) >= 100 / 114))
    a, b = a[keep], b[keep]
    order = np.lexsort((b, a, -np.abs(p[a] - p[b]), (diff[keep] ** 2).sum(axis=1)))
    used = set()
    pairs = []
    for i in order:
        x, y = int(a[i]), int(b[i])
        if x in used or y in used:
            continue
        used.update([x, y])
        pairs.append((x, y) if p[x] > p[y] else (y, x))
    return np.array(pairs, dtype=int).reshape(-1, 2)


def predictions(path, cat):
    with np.load(path) as z:
        single, added = z['single_logits'], z['added_logits']
        candidates, contexts = z['candidate_cameras'], z['contexts']
    assert single.shape == (114, 32) and added.shape == (10, 110, 32)
    assert np.isfinite(single).all() and np.isfinite(added).all()
    assert np.array_equal(np.sort(np.column_stack((contexts, candidates)), axis=1),
                          np.broadcast_to(CAM, (10, 114)))
    ex = np.exp(single.astype(float) - single.max(axis=1, keepdims=True))
    hit = np.full((10, 114), np.nan)
    hit[np.arange(10)[:, None], candidates] = added.argmax(axis=2) == cat
    return (single.argmax(axis=1) == cat) * 100., ex[:, cat] / ex.sum(axis=1) * 100., hit * 100.


def block_interval(cells):
    # Empty category/run cells can occur with tighter calipers. Equal-weight available categories within each run.
    assert cells.shape == (5, 32) and np.isfinite(cells).any(axis=1).all()
    rng = np.random.default_rng(763019)
    run_draw = rng.integers(0, 5, (10000, 5, 1))
    cat_draw = rng.integers(0, 32, (10000, 1, 32))
    return np.quantile(np.nanmean(cells[run_draw, cat_draw], axis=2).mean(axis=1), [.025, .975]).tolist()


def residualize(x):
    return x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + x.mean(axis=(0, 1), keepdims=True)


def main():
    receipt = json.loads((PRIOR / 'analysis_receipt.json').read_text())
    counts_file = PRIOR / 'object_camera_counts.csv.gz'
    assert digest(counts_file) == receipt['outputs'][counts_file.name]
    assert digest(BANK) == receipt['descriptor_bank_sha256']
    counts = pd.read_csv(counts_file, dtype={'object_id': str}).query('first_epoch == 81 and last_epoch == 100')
    src = archive(0)
    objects = pd.read_csv(src / 'source/paper_test_instances.csv', dtype={'object_id': str}).sort_values(['class_idx', 'object_id'])
    images = pd.read_csv(src / 'images.csv', dtype={'object_id': str})
    bank = pd.read_csv(BANK, dtype={'instance_id': str})
    views = images.merge(bank, left_on=['object_id','filename'], right_on=['instance_id','filename'], validate='one_to_one')
    views = views.sort_values(['class_idx','object_id','camera'])
    assert len(views) == 160 * 114 and objects['class_idx'].tolist() == list(np.repeat(np.arange(32), 5))
    assert views.object_id.tolist() == list(np.repeat(objects.object_id, 114))
    assert np.array_equal(views.camera, np.tile(CAM, 160))
    raw = views[CUES].to_numpy().reshape(160, 114, 3)
    std = raw.std(axis=1, keepdims=True)
    z = (raw - raw.mean(axis=1, keepdims=True)) / np.where(std == 0, 1, std)
    assert np.isfinite(z).all()
    pairs_out, fixed_effects, checkpoints = [], [], {}
    fe_common = []
    for seed in range(5):
        src = archive(seed)
        saved = {r['file']:r['sha256'] for r in json.loads((src / 'RECEIVED_FILES.json').read_text())['files']}
        for name in ['images.csv', 'evaluation_plan.json', 'source/paper_test_instances.csv']:
            assert digest(src / name) == saved[name]
        assert saved['images.csv'] == digest(archive(0) / 'images.csv')
        assert saved['source/paper_test_instances.csv'] == digest(archive(0) / 'source/paper_test_instances.csv')
        plan = json.loads((src / 'evaluation_plan.json').read_text())
        assert plan['source_seed'] == seed and plan['completed'] and not plan['new_training']
        checkpoints[seed] = next(j['sha256'] for j in plan['jobs'] if j['epoch'] == 100)
        c = counts[counts.seed == seed].sort_values(['class_idx', 'object_id', 'camera'])
        assert list(c.object_id) == list(views.object_id) and np.array_equal(c.camera, views.camera)
        assert np.array_equal(c.class_idx, views.class_idx) and np.all(c.all_choices == 11400)
        freq = c.choices_of_camera.to_numpy().reshape(160, 114) / 114
        np.testing.assert_allclose(freq.sum(axis=1), 100)
        category_sum = freq.reshape(32, 5, 114).sum(axis=1)
        target_correct, target_ranks, target_common = [], [], []
        for i, obj in enumerate(objects.itertuples(index=False)):
            cat, oid = int(obj.class_idx), obj.object_id
            peer = (category_sum[cat] - freq[i]) / 4
            # Round peer/global shares to preserve exact count ties after float arithmetic.
            peer = peer.round(10)
            general = ((freq.sum(axis=0) - category_sum[cat]) / 155).round(10)
            name = f'vectors/epoch100_class{cat}_{oid}.npz'
            assert digest(src/name) == saved[name]
            correct, probability, add = predictions(src/name, cat)
            target_correct.append(correct)
            target_ranks.append(rank(peer))
            target_common.append((rank(peer) >= .90) & (peer >= 100 / 114))
            for label, limits in VARIANTS.items():
                for hi, lo in match(z[i], peer, general, limits, common_only=label.startswith("common_")):
                    ctx = np.isfinite(add[:, hi]) & np.isfinite(add[:, lo])
                    assert ctx.any()
                    row = dict(variant=label, seed=seed, category=cat, object_id=oid,
                               high_camera=hi, low_camera=lo, contexts=int(ctx.sum()),
                               peer_high=peer[hi], peer_low=peer[lo], general_high=general[hi], general_low=general[lo])
                    for k, cue in enumerate(CUES):
                        row[cue+'_difference_sd'] = z[i, hi, k] - z[i, lo, k]
                    for m, high, low in zip(METRICS, [correct[hi],probability[hi],add[ctx,hi].mean()],
                                             [correct[lo],probability[lo],add[ctx,lo].mean()]):
                        row[m+'_high'], row[m+'_low'] = high, low
                    pairs_out.append(row)
        x = np.stack([np.asarray(target_ranks), *z.transpose(2,0,1), *(z**2).transpose(2,0,1),
                      z[:,:,0]*z[:,:,1],z[:,:,0]*z[:,:,2],z[:,:,1]*z[:,:,2]],axis=2)
        coef = np.linalg.lstsq(residualize(x).reshape(-1,10), residualize(np.asarray(target_correct)).ravel(), rcond=None)[0]
        fixed_effects.append(coef[0]*.5)
        x[:,:,0] = target_common
        coef_common = np.linalg.lstsq(residualize(x).reshape(-1,10), residualize(np.asarray(target_correct)).ravel(), rcond=None)[0]
        fe_common.append(coef_common[0])
    pairs = pd.DataFrame(pairs_out)
    pairs.to_csv(OUT/'matched_pairs.csv.gz', index=False)
    result = {}
    for label, p in pairs.groupby('variant'):
        objects_avg = p.groupby(['seed','category','object_id']).mean(numeric_only=True)
        cats = objects_avg.groupby(['seed','category']).mean()
        runs = cats.groupby('seed').mean()
        assert len(cats) == 160 if label == 'primary' else len(cats) <= 160
        r = dict(pairs=len(p), object_run_cells=len(objects_avg), unique_objects=p.object_id.nunique(),
                 category_run_cells=len(cats), categories=p.category.nunique(), mean_shared_contexts=float(p.contexts.mean()),
                 peer_share=[runs.peer_high.mean(),runs.peer_low.mean()],
                 general_share=[runs.general_high.mean(),runs.general_low.mean()],
                 cue_mean_difference_sd={k: float(runs[k+'_difference_sd'].mean()) for k in CUES})
        for m in METRICS:
            diff = (cats[m+'_high'] - cats[m+'_low']).unstack().reindex(index=range(5),columns=range(32)).to_numpy()
            r[m] = dict(high=runs[m+'_high'].mean(), low=runs[m+'_low'].mean(), difference=np.nanmean(diff,axis=1).mean(),
                        interval=block_interval(diff), by_seed=np.nanmean(diff,axis=1).tolist())
        result[label] = r
    result['exact_camera_and_object_effects'] = dict(by_seed=fixed_effects, mean=np.mean(fixed_effects))
    result['exact_camera_and_object_effects_common'] = dict(by_seed=fe_common, mean=np.mean(fe_common))
    (OUT/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    provenance = dict(checkpoints_epoch100=checkpoints, matched_prediction_vectors_verified=800,
                      analysis='Saved selections linked to saved predictions; no new training or inference.',
                      counts_sha256=digest(counts_file), descriptors_sha256=digest(BANK),
                      hashes={f:digest(OUT/f) for f in ['analysis_plan.md','compare.py','results.json','matched_pairs.csv.gz']})
    (OUT/'analysis_receipt.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
