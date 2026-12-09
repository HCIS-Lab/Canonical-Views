"""Independently check source identities, matching, and the reported point estimates."""
import hashlib
import json
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import re

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
root = out.parent
rec = json.loads((out / 'analysis_receipt.json').read_text())
results = json.loads((out / 'results.json').read_text())
for name, expected in rec['hashes'].items():
    assert hashlib.sha256((out/name).read_bytes()).hexdigest() == expected
prior = json.loads((ARCHIVE_ROOT / 'audit_2026-09-23_recovery/raw/primary10/receipt.json').read_text())
runs = {r['seed']: r for r in prior['runs'] if r['condition'] == 'free'}
pair_frame = pd.read_csv(out/'matched_pairs.csv.gz')
pose = json.loads((ARCHIVE_ROOT / 'audit_2026-09-19_e20_e21/camera_flags.json').read_text())['pose']
for seed, ck in rec['checkpoints_epoch100'].items():
    arch = root/f'audit_2026-09-21_e22_e23/received/paper_e22_seed{seed}_20260920'
    job = next(j for j in json.loads((arch/'evaluation_plan.json').read_text())['jobs'] if j['epoch']==100)
    assert runs[int(seed)]['relative_path'].split('/meta_logs/')[0]+'/' in job['checkpoint']
    assert ck == json.loads((root/f'analysis_2026-11-30_held_out_choices/results/validation{seed}.json').read_text())['checkpoint_sha256']['100']
    views = pd.read_csv(arch/'images.csv')
    for row in views.itertuples():
        angles = re.search(r'_e([+-]?[\d.]+)_a([+-]?[\d.]+)_r([+-]?[\d.]+)_',row.filename).groups()
        assert pose['_'.join(str(float(v)) for v in angles)] == row.camera
for variant, frame in pair_frame.groupby('variant'):
    counts = frame.groupby(['seed','category','object_id']).size()
    keys=['seed','category','object_id']
    endpoints = pd.concat([frame[keys+[c]].rename(columns={c:'camera'}) for c in ['high_camera','low_camera']])
    assert not endpoints.duplicated().any()
    if variant.startswith('common_'):
        assert frame.peer_high.min() >= 100/114
    assert frame.contexts.between(1,10).all()
    # Sum raw differences with explicit nested weights.
    n_obj = counts.groupby(level=[0,1]).size()
    n_cat = n_obj.groupby(level=0).size()
    for m in ['accuracy','probability','four_plus_one_accuracy']:
        est=0.
        for g, rows in frame.groupby(keys):
            est += (rows[m+'_high']-rows[m+'_low']).sum()/(len(rows)*n_obj[g[:2]]*n_cat[g[0]]*5)
        assert abs(est-results[variant][m]['difference']) < 1e-9
print('Verified matching checkpoint and history runs, all camera poses, unique pair endpoints, coverage and all 12 accuracy/probability contrasts.')
