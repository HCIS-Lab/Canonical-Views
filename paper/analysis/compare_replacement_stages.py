"""Compare the accuracy gain from using widely spaced replacements at two training stages."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def summarize(input_file, output_dir):
    data = pd.read_csv(input_file)
    objects = data[['class_idx', 'object_id']].drop_duplicates().sort_values(['class_idx', 'object_id'])
    assert len(objects) == 96 and (objects.groupby('class_idx').size() == 3).all()
    index = pd.MultiIndex.from_product([range(5), range(3), objects.object_id],
                                       names=['source_seed', 'recipient_seed', 'object_id'])
    rng = np.random.default_rng(20260916)
    draws = 20000
    sources = rng.integers(0, 5, (draws, 5))
    recipients = rng.integers(0, 3, (draws, 3))
    selected_objects = (3*np.arange(32)[None, :, None] + rng.integers(0, 3, (draws, 32, 3))).reshape(draws, 96)

    summaries = []
    cells = []
    for epoch in (20, 100):
        values = data[data.epoch == epoch].pivot(index=list(index.names), columns=['stage', 'condition'], values='accuracy_pct').loc[index]
        gain_start = values[0, 'late_spread'] - values[0, 'late']
        gain_prior = values[30, 'late_spread'] - values[30, 'late']
        cell = pd.DataFrame(dict(no_prior_gain=gain_start, prior_gain=gain_prior,
                                 difference=gain_start-gain_prior)).reset_index()
        cell['epoch'] = epoch
        cell['class_idx'] = cell.object_id.map(objects.set_index('object_id').class_idx)
        cells.append(cell)
        for name in ('no_prior_gain', 'prior_gain', 'difference'):
            x = cell[name].to_numpy().reshape(5, 3, 96)
            boot = []
            for batch in range(0, draws, 500):
                sl = slice(batch, batch+500)
                boot.extend(x[sources[sl, :, None, None], recipients[sl, None, :, None],
                              selected_objects[sl, None, None, :]].mean(axis=(1, 2, 3)))
            lo, hi = np.quantile(boot, [.025, .975])
            summaries.append(dict(epoch=epoch, contrast=name, accuracy_points=x.mean(), lower95=lo, upper95=hi))
    pd.DataFrame(summaries).to_csv(output_dir/'record_11_stage_accuracy.csv', index=False)
    pd.concat(cells).to_csv(output_dir/'record_11_paired_accuracy_cells.csv.gz', index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('object_endpoints', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    summarize(args.object_endpoints, args.output_dir)
