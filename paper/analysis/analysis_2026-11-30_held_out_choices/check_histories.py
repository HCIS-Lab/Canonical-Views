"""Compare the replayed choices with each held-out object's original camera histories."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import numpy as np

from evaluate import EPOCHS


def read_histories(path):
    wanted = False
    with gzip.open(path, 'rb') as f:
        for line in f:
            match = re.match(rb'^    "(\d+)": \{', line)
            if match:
                epoch = int(match[1])
                wanted = epoch in EPOCHS
                lines = []
            if wanted:
                lines.append(line)
                if line.rstrip() in (b'    },', b'    }'):
                    yield epoch, json.loads(b'{'+b''.join(lines).strip().rstrip(b',')+b'}')[str(epoch)]
                    wanted = False


def check(archive, models, out, seed):
    source = archive/f'paper_e22_seed{seed}_20260920'
    job = json.loads((source/'evaluation_plan.json').read_text())['jobs'][0]
    logdir = (models/job['checkpoint'].split('MVSelect-main/')[1]).parent
    path, = (logdir.parents[2]/'meta_logs').rglob('*_selection.json.gz')
    logged_seed = json.loads((logdir/'paper_epoch_metrics.jsonl').read_text().splitlines()[0])['seed']
    assert logged_seed == seed
    text = next(logdir.glob('*_log.txt')).open()
    with text:
        config = '\n'.join(text.readline() for _ in range(4))
    batch_size = int(re.search(r"'batch_size': (\d+)",config)[1])
    with np.load(out/f'run{seed}.npz') as z:
        ids = z['object_ids'].tolist()
        seq, data = z['sequences'], z['data']
    with (source/'images.csv').open() as f:
        byfile = {row['filename']:(row['object_id'],int(row['camera'])) for row in csv.DictReader(f)}
    def family(name):
        if 'short' in name:
            return 'Foreshortened-like' if 'like' in name else 'Foreshortened'
        if 'planar' in name:
            return 'Expanded'
        return 'Expanded-like' if 'like' in name else 'Remainder'
    types = {(oid,cam):family(name) for name,(oid,cam) in byfile.items()}
    rows = []
    for epoch, classes in read_histories(path):
        j = EPOCHS.index(epoch)
        streams = defaultdict(list)
        for groups in classes.values():
            for label, names in groups.items():
                for name in names:
                    oid, cam = byfile[Path(name).name]
                    assert label == types[oid,cam]
                    streams[oid,label].append(cam)
        for i, oid in enumerate(ids):
            predicted = defaultdict(list)
            for cam in seq[i,j,:,1:].ravel():
                predicted[types[oid,cam]].append(cam)
            original = {label:cams for (key,label),cams in streams.items() if key==oid}
            assert sum(map(len,original.values()))==570
            rows.append((seed,epoch,oid,dict(predicted)==original))
    assert len(rows)==640
    with (out/f'histories{seed}.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['seed','epoch','object_id','all_grouped_streams_match']);w.writerows(rows)
    # Historical implementation averaged batch means, including the shorter last batch.
    objloss = (data[:,:4,:,1]-data[:,:4,:,-2]).mean(axis=2)
    batchloss=np.mean([objloss[i:i+batch_size].mean(axis=0) for i in range(0,len(ids),batch_size)],axis=0)
    print(seed, 'matched objects by epoch', [sum(r[3] for r in rows if r[1]==e) for e in EPOCHS], 'batch means',batchloss,flush=True)
    (out/f'batch_loss{seed}.json').write_text(json.dumps(dict(batch_size=batch_size,loss=batchloss.tolist()))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archives',type=Path);p.add_argument('model_root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    for seed in range(5):check(a.archives,a.model_root,a.output,seed)
