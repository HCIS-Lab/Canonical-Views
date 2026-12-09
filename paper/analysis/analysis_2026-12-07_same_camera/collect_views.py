"""Reconstruct per-object camera choice counts for the six Figure 3d runs."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

ARCHIVE_ROOT = Path(os.environ.get("CANONICAL_VIEWS_ARCHIVE", Path(__file__).resolve().parents[1])).expanduser()

import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis_2026-11-30_elongation_timing'))
from analyze import ARCHIVE, BANK, KEY, METRICS, read_counts

def collect(job):
    rec, path, out = job
    bank = pd.read_csv(BANK).rename(columns={'instance_id': 'object_id'})
    pose = json.loads((ARCHIVE_ROOT / 'audit_2026-09-19_e20_e21/camera_flags.json').read_text())['pose']
    def camera(name):
        vals = re.search(r'_e([+-]?[\d.]+)_a([+-]?[\d.]+)_r([+-]?[\d.]+)_', name).groups()
        return pose['_'.join(str(float(x)) for x in vals)]
    bank['camera'] = bank.filename.map(camera)
    assert len(bank)==18240 and not bank.duplicated(KEY+['camera']).any()
    ordered = bank.sort_values(KEY+['camera'])
    med = ordered.groupby(KEY)[METRICS].transform('median')
    cue = ((ordered[METRICS[0]]>med[METRICS[0]]) & (ordered[METRICS[1]]>med[METRICS[1]]) & (ordered[METRICS[2]]<med[METRICS[2]])).to_numpy().reshape(160,114)
    source = pd.read_csv(ROOT/'analysis_2026-11-30_joint_shape/joint_median_with_cameras.csv')
    source = source[source.seed==rec['seed']].set_index('epoch')
    table = np.zeros((100,160,114),dtype=np.uint16)
    epochs = []
    for ep,hist in read_counts(path,rec,bank):
        epochs.append(ep)
        counts = np.zeros(len(bank),dtype=np.int32)
        counts[list(hist)] = list(hist.values())
        a = counts[ordered.index].reshape(160,114)
        np.testing.assert_array_equal(a.sum(axis=1),np.full(160,570))
        row = source.loc[ep]
        np.testing.assert_allclose([(a*cue).sum()/a.sum(),(a.sum(axis=0)*cue.mean(axis=0)).sum()/a.sum()],[row.selected,row.shared_camera],atol=1e-12,rtol=0)
        table[ep-1] = a
    assert epochs==list(range(1,101))
    ids=ordered[KEY].drop_duplicates()
    np.savez_compressed(out/f'counts_seed{rec["seed"]}.npz', counts=table, cue=cue, category=ids.class_idx.to_numpy(), object_id=ids.object_id.to_numpy(dtype='U'))
    return rec['seed']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    receipt=json.loads((ROOT/'analysis_2026-11-30_joint_shape/analysis_receipt.json').read_text())
    assert hashlib.sha256(BANK.read_bytes()).hexdigest()==receipt['descriptor_bank_sha256']
    jobs=[]
    for rec in json.loads((ARCHIVE/'receipt.json').read_text())['runs']:
        if rec['seed'] in receipt['seeds']:
            assert rec['sha256']==receipt['history_sha256'][str(rec['seed'])]
            path=args.raw_root/rec['relative_path']
            jobs.append((rec,path if path.is_file() else Path(str(path)+'.gz'),args.output))
    args.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print('Verified full histories',list(pool.map(collect,jobs)),flush=True)

if __name__=='__main__':main()
