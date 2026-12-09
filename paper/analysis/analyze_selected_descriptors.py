#!/usr/bin/env python3
"""Reproduce E27/E29 final selected-image descriptors from existing CSV records.

Standard-library only; no model execution. Outputs stay beside this script by
default.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import tarfile


METRICS = ('ellipse_aspect_ratio', 'bilateral_symmetry', 'edge_entropy')
CONDITIONS = ('free', 'no_expanded')
EXPECTED = {
    'free': {'mean': (2.818585, .8072095, .7565503),
             'sd': (.020351, .0097765, .0100863),
             'pool': (2.738097, .681925, .801375)},
    'no_expanded': {'mean': (2.466110, .7763083, .7776077),
                    'sd': (.043112, .0340042, .0136208),
                    'pool': (2.589643, .643813, .822128)},
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_record(path):
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'sha256': sha256(path.read_bytes())}


def parse_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def object_key(row):
    return int(row['class_idx']), row['object_id']


def context_key(row):
    return (*object_key(row), int(row['initial_camera']))


def canonical_label(label):
    return label.replace('_', '-')


def parse_cameras(value):
    return tuple(int(v) for v in value.split(';'))


def average_vectors(vectors):
    vectors = list(vectors)
    return tuple(math.fsum(v[i] for v in vectors) / len(vectors)
                 for i in range(len(METRICS)))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help="E30 results_to_return.tar.gz")
    parser.add_argument('--descriptor-bank', type=Path, required=True, help="Selection descriptor bank CSV (gzip)")
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'running',
        'scope': 'Author-approved descriptive analysis of existing data; not a new experiment.',
        'new_training': False, 'new_gpu_evaluation': False,
        'manuscripts_or_checklists_edited': False,
        'runtime': {'python': sys.version, 'platform': platform.platform(),
                    'dependencies': 'Python standard library only'},
        'sources': {'archive': file_record(args.archive),
                    'descriptor_bank': file_record(args.descriptor_bank)},
        'archive_members': {}, 'checks': {}, 'episodes': {},
        'protocol': {
            'conditions': {'free': 'E27 unrestricted', 'no_expanded': 'E29 no-expanded-family'},
            'seeds': [0, 1, 2], 'epoch': 100, 'split': 'test',
            'join': 'episode camera_index -> test_images row -> exact (class_idx, object_id, filename) descriptor key; never camera_index == numeric filename view_index',
            'labels': 'Replace underscores with hyphens in view_type; excluded family is expanded and expanded-like.',
            'contexts': 'Intersect (class_idx, object_id, initial_camera) within each paired seed.',
            'selected': 'Exactly five recorded selected images per common context; initial image excluded. Preserve all repeated selections and their frequencies across contexts; do not deduplicate.',
            'weighting': 'Mean of five descriptors in each context, then equal-weight contexts within object, then equal-weight 160 objects within run, then equal-weight three paired runs.',
            'sd': 'Sample SD of three run means, ddof=1; not image- or object-level uncertainty.',
            'pool_baseline': 'Uniform over every eligible candidate image within each object, then equal-weight 160 objects. Free: all images. No-expanded: neither expanded nor expanded-like. Static candidate pool, including eligible initial images; no context-dependent removal or random sampling.',
            'independent_seed0': 'Separately parse common_input_sets.csv.gz six_cameras, remove the first (initial) position, reconstruct camera-to-filename maps by sorting exact filenames within each class/object, independently aggregate all five image occurrences with scalar sums per object, and compare ordered camera lists, per-object means and run means to episode analysis.',
            'inference': 'Descriptive means, sample SDs, and paired differences only. No significance tests or equivalence claims.',
            'expected_value_tolerance': 'Half of the last reported decimal place, plus 1e-12 floating-point allowance; expected values only validate outputs, never enter calculations.',
        },
    }

    def check(name, condition, **details):
        audit['checks'][name] = {'passed': bool(condition), **details}
        if not condition:
            raise ValueError(f'Validation failed: {name}; {details}')

    try:
        names = ['paper_crossover_inputs/test_images.csv.gz', 'common_input_sets.csv.gz']
        names += [f'paper_crossover_inputs/seed{s}_{c}_episodes.csv.gz'
                  for s in range(3) for c in CONDITIONS]
        raw = {}
        with tarfile.open(args.archive, 'r:gz') as archive:
            counts = Counter(m.name for m in archive.getmembers())
            for name in names:
                check(f'unique_archive_member:{name}', counts[name] == 1, count=counts[name])
                compressed = archive.extractfile(name).read()
                raw[name] = gzip.decompress(compressed)
                audit['archive_members'][name] = {
                    'compressed_bytes': len(compressed), 'compressed_sha256': sha256(compressed),
                    'csv_bytes': len(raw[name]), 'csv_sha256': sha256(raw[name]),
                }

        images = parse_csv(raw[names[0]])
        bank_bytes = gzip.decompress(args.descriptor_bank.read_bytes())
        bank = parse_csv(bank_bytes)
        audit['sources']['descriptor_bank']['csv_sha256'] = sha256(bank_bytes)
        bank_by_key = {}
        for row in bank:
            key = (int(row['class_idx']), row['instance_id'], row['filename'])
            if key in bank_by_key:
                raise ValueError(f'Duplicate descriptor identity: {key}')
            bank_by_key[key] = row
        objects = sorted({object_key(r) for r in images})
        check('test_images_count', len(images) == 18240, actual=len(images), expected=18240)
        check('object_count', len(objects) == 160, actual=len(objects), expected=160)
        check('category_count', len({o[0] for o in objects}) == 32)
        check('five_objects_per_category', set(Counter(o[0] for o in objects).values()) == {5})
        check('descriptor_keys_unique', len(bank_by_key) == len(bank), rows=len(bank))
        image_map, vectors, labels = {}, {}, {}
        missing, label_mismatches, planar_mismatches = [], [], []
        position_not_view_index = 0
        matched_bank_keys = set()
        for row in images:
            key = (*object_key(row), int(row['camera_index']))
            if key in image_map:
                raise ValueError(f'Duplicate image camera key: {key}')
            image_map[key] = row
            descriptor_key = (*object_key(row), Path(row['relative_path']).name)
            d = bank_by_key.get(descriptor_key)
            if d is None:
                missing.append(descriptor_key)
                continue
            matched_bank_keys.add(descriptor_key)
            labels[key] = canonical_label(row['view_type'])
            if labels[key] != canonical_label(d['view_type']):
                label_mismatches.append(descriptor_key)
            if row['planar'] != d['planar_flag']:
                planar_mismatches.append(descriptor_key)
            vectors[key] = tuple(float(d[m]) for m in METRICS)
            position_not_view_index += int(key[-1] != int(d['view_index']))
        audit['joins'] = {
            'image_rows': len(images), 'bank_rows': len(bank),
            'matched_image_rows': len(vectors), 'missing_count': len(missing),
            'missing_keys': missing, 'unused_bank_rows': len(bank_by_key) - len(matched_bank_keys),
            'normalized_label_mismatches': len(label_mismatches),
            'planar_flag_mismatches': len(planar_mismatches),
            'camera_index_differs_from_numeric_view_index_rows': position_not_view_index,
            'image_labels_raw': dict(Counter(r['view_type'] for r in images)),
            'bank_labels_raw': dict(Counter(r['view_type'] for r in bank)),
        }
        check('no_missing_descriptor_joins', not missing, missing_count=len(missing))
        check('normalized_labels_agree', not label_mismatches)
        check('planar_flags_agree', not planar_mismatches)
        check('finite_descriptors', all(math.isfinite(x) for v in vectors.values() for x in v))
        check('dataset_position_not_view_index', position_not_view_index > 0,
              differing_rows=position_not_view_index)
        check('camera_indices_complete', all(
            {k[2] for k in image_map if k[:2] == obj} == set(range(114)) for obj in objects))

        pools, pool_means = {}, {}
        for condition in CONDITIONS:
            for obj in objects:
                keys = [k for k in image_map if k[:2] == obj and
                        (condition == 'free' or labels[k] not in {'expanded', 'expanded-like'})]
                pools[(condition, obj)] = {k[2] for k in keys}
                pool_means[(condition, obj)] = average_vectors(vectors[k] for k in keys)
        audit['candidate_pool_counts'] = {
            c: {'total': sum(len(pools[c, o]) for o in objects),
                'per_object_count_frequencies': dict(Counter(len(pools[c, o]) for o in objects))}
            for c in CONDITIONS}

        per_object, per_run, episode_selections = [], [], {}
        primary_object_means, common_by_seed = {}, {}
        for seed in range(3):
            episodes = {}
            for condition in CONDITIONS:
                name = f'paper_crossover_inputs/seed{seed}_{condition}_episodes.csv.gz'
                rows = parse_csv(raw[name])
                filtered = [r for r in rows if int(r['epoch']) == 100 and r['split'] == 'test']
                by_context = {context_key(r): r for r in filtered}
                check(f'unique_episode_contexts:{seed}:{condition}', len(by_context) == len(filtered))
                check(f'episode_objects:{seed}:{condition}', {k[:2] for k in by_context} == set(objects))
                check(f'eligible_count_matches_pool:{seed}:{condition}', all(
                    int(r['eligible_cameras']) == len(pools[condition, k[:2]]) for k, r in by_context.items()))
                check(f'initial_contexts_equal_eligible_pool:{seed}:{condition}', all(
                    {k[2] for k in by_context if k[:2] == obj} == pools[condition, obj] for obj in objects))
                check(f'outside_pool_log_zero:{seed}:{condition}', all(int(r['outside_pool_count']) == 0 for r in filtered))
                episodes[condition] = by_context
                audit['episodes'][f'{seed}:{condition}'] = {
                    'raw_rows': len(rows), 'epoch100_test_rows': len(filtered),
                    'filtered_out_rows': len(rows) - len(filtered),
                    'duplicate_contexts': len(filtered) - len(by_context)}
            common = sorted(set(episodes['free']) & set(episodes['no_expanded']))
            common_by_seed[seed] = set(common)
            check(f'common_contexts:{seed}', len(common) == 14678, actual=len(common), expected=14678)
            for condition in CONDITIONS:
                context_means = defaultdict(list)
                frequencies = defaultdict(Counter)
                repeated_within = 0
                selected_label_counts = Counter()
                for key in common:
                    row = episodes[condition][key]
                    selected = parse_cameras(row['selected_cameras'])
                    if len(selected) != 5 or key[2] in selected:
                        raise ValueError(f'Invalid selected/initial camera list: {seed}, {condition}, {key}')
                    if not all(cam in pools[condition, key[:2]] for cam in selected):
                        raise ValueError(f'Selected image outside eligible pool: {seed}, {condition}, {key}')
                    expanded_count = sum(labels[(*key[:2], cam)] in {'expanded', 'expanded-like'} for cam in selected)
                    planar_count = sum(int(image_map[(*key[:2], cam)]['planar']) for cam in selected)
                    if expanded_count != int(row['selected_expanded_family_count']) or planar_count != int(row['selected_planar_count']):
                        raise ValueError(f'Logged selection label counts disagree: {seed}, {condition}, {key}')
                    episode_selections[seed, condition, key] = selected
                    context_means[key[:2]].append(average_vectors(vectors[(*key[:2], c)] for c in selected))
                    frequencies[key[:2]].update(selected)
                    selected_label_counts.update(labels[(*key[:2], c)] for c in selected)
                    repeated_within += len(selected) - len(set(selected))
                for obj in objects:
                    selected_mean = average_vectors(context_means[obj])
                    primary_object_means[seed, condition, obj] = selected_mean
                    record = {'seed': seed, 'condition': condition, 'class_idx': obj[0], 'object_id': obj[1],
                              'common_contexts': len(context_means[obj]),
                              'selected_observations': sum(frequencies[obj].values()),
                              'unique_selected_images': len(frequencies[obj]),
                              'eligible_pool_images': len(pools[condition, obj])}
                    for i, m in enumerate(METRICS):
                        record[f'selected_{m}'] = selected_mean[i]
                        record[f'pool_{m}'] = pool_means[condition, obj][i]
                        record[f'selected_minus_pool_{m}'] = selected_mean[i] - pool_means[condition, obj][i]
                    per_object.append(record)
                run = {'seed': seed, 'condition': condition, 'objects': len(objects),
                       'common_contexts': len(common), 'selected_observations': 5 * len(common),
                       'eligible_pool_images': sum(len(pools[condition, obj]) for obj in objects)}
                for i, m in enumerate(METRICS):
                    run[f'selected_{m}'] = statistics.mean(primary_object_means[seed, condition, obj][i] for obj in objects)
                    run[f'pool_{m}'] = statistics.mean(pool_means[condition, obj][i] for obj in objects)
                    run[f'selected_minus_pool_{m}'] = run[f'selected_{m}'] - run[f'pool_{m}']
                per_run.append(run)
                observed_count = sum(sum(f.values()) for f in frequencies.values())
                unique_count = sum(len(f) for f in frequencies.values())
                audit['episodes'][f'{seed}:{condition}'].update({
                    'common_contexts': len(common), 'excluded_noncommon_contexts': len(episodes[condition]) - len(common),
                    'selected_observations': observed_count, 'unique_object_image_pairs': unique_count,
                    'repeated_image_occurrences_retained': observed_count - unique_count,
                    'within_context_repeated_occurrences': repeated_within,
                    'selected_normalized_label_counts': dict(selected_label_counts),
                    'missing_selected_joins': 0, 'selected_initial_occurrences': 0,
                    'selected_outside_eligible_pool': 0,
                })
                check(f'selected_observations:{seed}:{condition}', observed_count == 73390, actual=observed_count, expected=73390)
        check('common_contexts_identical_across_seeds', common_by_seed[0] == common_by_seed[1] == common_by_seed[2])

        # Independent path: raw CSV dictionaries, independently sorted filenames,
        # six-camera records rather than selected_cameras, and direct scalar sums.
        independent_images = defaultdict(list)
        for row in parse_csv(raw['paper_crossover_inputs/test_images.csv.gz']):
            independent_images[(int(row['class_idx']), row['object_id'])].append(row)
        independent_bank = {}
        for row in parse_csv(bank_bytes):
            independent_bank[(int(row['class_idx']), row['instance_id'], row['filename'])] = row
        sort_mismatches = 0
        for obj, rows in independent_images.items():
            rows.sort(key=lambda r: Path(r['relative_path']).name)
            sort_mismatches += sum(int(row['camera_index']) != index for index, row in enumerate(rows))
        check('independent_sorted_filename_camera_map', sort_mismatches == 0, mismatches=sort_mismatches)
        independent_sums = defaultdict(lambda: [0.0, 0.0, 0.0])
        independent_counts, independent_contexts = Counter(), set()
        camera_mismatches, family_count_mismatches = 0, 0
        validation_rows = parse_csv(raw['common_input_sets.csv.gz'])
        check('independent_seed0_only', {int(r['seed']) for r in validation_rows} == {0})
        check('independent_conditions', {r['selection_source'] for r in validation_rows} == set(CONDITIONS))
        for row in validation_rows:
            condition = row['selection_source']
            obj = (int(row['class_idx']), row['object_id'])
            initial = int(row['initial_camera'])
            six = [int(v) for v in row['six_cameras'].split(';')]
            if len(six) != 6 or six[0] != initial or initial in six[1:]:
                raise ValueError(f'Invalid independent six-camera row: {row}')
            ctx = (condition, (*obj, initial))
            if ctx in independent_contexts:
                raise ValueError(f'Duplicate independent context: {ctx}')
            independent_contexts.add(ctx)
            camera_mismatches += tuple(six[1:]) != episode_selections[0, condition, (*obj, initial)]
            family_count = 0
            for cam in six:
                image = independent_images[obj][cam]
                family_count += image['view_type'].replace('_', '-') in {'expanded', 'expanded-like'}
            family_count_mismatches += family_count != int(row['expanded_family_images'])
            for cam in six[1:]:
                image = independent_images[obj][cam]
                desc = independent_bank[(*obj, image['relative_path'].split('/')[-1])]
                for i, m in enumerate(METRICS):
                    independent_sums[condition, obj][i] += float(desc[m])
                independent_counts[condition, obj] += 1
        check('independent_ordered_camera_lists_identical', camera_mismatches == 0, mismatches=camera_mismatches)
        check('independent_logged_family_counts', family_count_mismatches == 0, mismatches=family_count_mismatches)
        verification = []
        for condition in CONDITIONS:
            contexts = {key for c, key in independent_contexts if c == condition}
            check(f'independent_contexts:{condition}', contexts == common_by_seed[0], actual=len(contexts))
            check(f'independent_observations:{condition}', sum(n for (c, _), n in independent_counts.items() if c == condition) == 73390)
            for obj in objects:
                count = independent_counts[condition, obj]
                r = {'seed': 0, 'condition': condition, 'class_idx': obj[0], 'object_id': obj[1], 'selected_observations': count}
                for i, m in enumerate(METRICS):
                    value = independent_sums[condition, obj][i] / count
                    r[f'independent_{m}'] = value
                    r[f'primary_{m}'] = primary_object_means[0, condition, obj][i]
                    r[f'independent_minus_primary_{m}'] = value - r[f'primary_{m}']
                verification.append(r)
        maximum_error = max(abs(r[f'independent_minus_primary_{m}']) for r in verification for m in METRICS)
        check('independent_per_object_numerical_agreement', maximum_error < 1e-12, max_absolute_error=maximum_error, absolute_tolerance=1e-12)
        audit['independent_seed0'] = {'rows': len(validation_rows), 'objects_per_condition': 160,
            'common_contexts_per_condition': 14678, 'observations_per_condition': 73390,
            'max_absolute_per_object_error': maximum_error, 'run_means': {}}
        for condition in CONDITIONS:
            run = next(r for r in per_run if r['seed'] == 0 and r['condition'] == condition)
            values = {m: sum(r[f'independent_{m}'] for r in verification if r['condition'] == condition) / 160 for m in METRICS}
            audit['independent_seed0']['run_means'][condition] = values
            check(f'independent_run_agreement:{condition}', all(abs(values[m] - run[f'selected_{m}']) < 1e-12 for m in METRICS))

        summary = {}
        for condition in CONDITIONS:
            runs = [r for r in per_run if r['condition'] == condition]
            summary[condition] = {}
            for i, m in enumerate(METRICS):
                values = [r[f'selected_{m}'] for r in runs]
                result = {'mean': statistics.mean(values), 'sd': statistics.stdev(values),
                          'pool': runs[0][f'pool_{m}'],
                          'selected_minus_pool_by_seed': [r[f'selected_minus_pool_{m}'] for r in runs]}
                summary[condition][m] = result
                for stat in ('mean', 'sd', 'pool'):
                    tolerance = (5e-7 if stat == 'pool' or m == 'ellipse_aspect_ratio' else 5e-8) + 1e-12
                    expected = EXPECTED[condition][stat][i]
                    check(f'expected:{condition}:{m}:{stat}', abs(result[stat] - expected) <= tolerance,
                          observed=result[stat], expected=expected,
                          difference=result[stat] - expected, tolerance=tolerance)
        audit['summary'] = summary
        audit['paired_free_minus_no_expanded'] = {}
        for m in METRICS:
            differences = [next(r[f'selected_{m}'] for r in per_run if r['seed'] == s and r['condition'] == 'free') -
                           next(r[f'selected_{m}'] for r in per_run if r['seed'] == s and r['condition'] == 'no_expanded') for s in range(3)]
            audit['paired_free_minus_no_expanded'][m] = {
                'seeds': [0, 1, 2], 'values': differences,
                'mean': statistics.mean(differences), 'sd': statistics.stdev(differences)}
        check('no_expanded_symmetry_above_pool_all_three_seeds', all(v > 0 for v in summary['no_expanded']['bilateral_symmetry']['selected_minus_pool_by_seed']))
        check('no_expanded_entropy_below_pool_all_three_seeds', all(v < 0 for v in summary['no_expanded']['edge_entropy']['selected_minus_pool_by_seed']))
        check('per_object_rows', len(per_object) == 960, actual=len(per_object))
        check('per_run_rows', len(per_run) == 6, actual=len(per_run))
        write_csv(out / 'per_object.csv', per_object)
        write_csv(out / 'per_run.csv', per_run)
        write_csv(out / 'seed0_independent_validation.csv', verification)

        lines = [
            '# Final selected-image descriptors: E27 versus E29', '',
            'Existing-data reproduction and independent seed-0 validation passed. All requested expected values match within their reported rounding. No new experiment, training, GPU evaluation, manuscript edit or checklist edit was performed.', '',
            '## Results', '',
            'Selected values are mean ± sample SD across three runs (seeds 0, 1, 2). Pool means weight objects equally and are identical across seeds.', '',
            '| Condition | Ellipse aspect ratio | Bilateral symmetry | Edge entropy |',
            '|---|---:|---:|---:|',
        ]
        for condition, label in [('free', 'E27 unrestricted: selected'), ('no_expanded', 'E29 no-expanded-family: selected')]:
            cells = [f"{summary[condition][m]['mean']:.7f} ± {summary[condition][m]['sd']:.7f}" for m in METRICS]
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        for condition, label in [('free', 'E27 eligible pool'), ('no_expanded', 'E29 eligible pool')]:
            lines.append('| ' + label + ' | ' + ' | '.join(f"{summary[condition][m]['pool']:.7f}" for m in METRICS) + ' |')
        lines += ['', 'For E29, selected symmetry is above its eligible-pool mean and selected entropy is below its eligible-pool mean in all three seeds:', '',
                  '| Seed | Selected − pool symmetry | Selected − pool entropy |', '|---|---:|---:|']
        for run in per_run:
            if run['condition'] == 'no_expanded':
                lines.append(f"| {run['seed']} | {run['selected_minus_pool_bilateral_symmetry']:+.7f} | {run['selected_minus_pool_edge_entropy']:+.7f} |")
        lines += ['', 'The unrestricted condition has higher mean selected ellipse aspect ratio and symmetry, and lower mean selected entropy, than the no-expanded-family condition. The signed paired differences are saved in `audit.json`. These are descriptive comparisons; no significance tests or equivalence claims are made.', '',
            '## Protocol and audit', '',
            '- Join camera positions through `test_images.csv.gz`, then match exact filename, class and object to the descriptor bank. Numeric filename view indices are never used as camera positions. Normalize underscores to hyphens in view-type labels.',
            '- Use only epoch-100 test episodes and the intersection of initial-camera contexts within each class/object and seed. Average the five selected images excluding the initial image, then contexts within object, then 160 objects within run, then three runs. Preserve repeated image occurrences and their frequencies.',
            '- Pool baselines uniformly average all eligible candidate images within each object, then average objects. Free includes every candidate; E29 excludes both expanded and expanded-like images. The baseline is the static eligible pool, including eligible initial images.',
            '- Each seed has 14,678 common contexts, 73,390 selected observations per condition, and 160 objects. Free contributes 18,240 source contexts before matching; 3,562 noncommon contexts are excluded. E29 contributes 14,678 source contexts. Eligible pool totals are 18,240 and 14,678 images, respectively.',
            f'- All {len(images):,} image-to-descriptor joins succeed; normalized labels and planar flags agree. {position_not_view_index:,} camera indices differ from numeric filename view indices.',
            '- Independent seed 0: read E30 `common_input_sets.csv.gz`, remove the initial entry from each six-camera list, independently reconstruct the sorted-filename camera map, and accumulate all five occurrences per context. Both conditions match every ordered episode camera list and common context.',
            f'- The independent computation matches all 320 condition/object means (maximum absolute difference {maximum_error:.3g}) and both run means within 1e-12. This is independent recomputation from a second representation of the same archived selections, not an independent experimental dataset.',
            '- `audit.json` records source/member/output SHA-256 hashes, protocol, missing joins, repeated-occurrence counts, all count checks, expected-value checks and seed-0 agreement.', '',
            '## Reading order and files', '',
            '1. `SUMMARY.md` — findings and receipt audit.',
            '2. `per_run.csv` — six condition/run means, pool baselines and selected-minus-pool differences.',
            '3. `per_object.csv` — 960 condition/seed/object rows, counts and means.',
            '4. `seed0_independent_validation.csv` — 320 independently computed condition/object comparisons.',
            '5. `audit.json` — detailed provenance and validation.',
            '6. `analyze_selected_descriptors.py` — reusable standard-library analysis.', '',
            'Main/SI Word and PDF files, EndNote master, project checklists and `AUTHOR_ACTIONS_NOW.md` are unchanged and can be skipped for this data-only review.', '',
            '## Status', '',
            '- [x] Assistant: requested existing-data reproduction and independent seed-0 validation complete.',
            '- [x] Author: no additional information or files needed for this analysis.',
            '- [ ] Existing project actions remain unchanged: A11 declarations/release details before submission; E21 intact existing initialization checkpoint before reuse/release.',
            '- Experiments to run: none. Historical unresolved questions and deferred proposals retain their existing status.', '',
            '## Reproduce', '',
            'Run the script with Python 3.8 or newer; no third-party dependencies are needed. Defaults point to the supplied archive and descriptor bank and write beside the script. Explicit alternative paths are supported:', '',
            '```sh',
            'python3 analyze_selected_descriptors.py --archive /path/to/results_to_return.tar.gz --descriptor-bank /path/to/paper_selection_descriptor_bank.csv.gz --output-dir /path/to/analysis_shape',
            '```', '',
        ]
        (out / 'SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')
        audit['status'] = 'passed'
        audit['checks_passed'] = len(audit['checks'])
        audit['outputs'] = {name: file_record(out / name) for name in
                            ['per_object.csv', 'per_run.csv', 'seed0_independent_validation.csv', 'SUMMARY.md']}
        audit['analysis_script'] = file_record(Path(__file__))
        (out / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        print(json.dumps({'status': audit['status'], 'checks_passed': audit['checks_passed'],
                          'summary': summary, 'seed0_max_absolute_error': maximum_error}, indent=2))
    except Exception as exc:
        audit['status'] = 'failed'
        audit['error'] = f'{type(exc).__name__}: {exc}'
        (out / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
