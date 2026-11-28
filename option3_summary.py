"""Audit matched 120-second comparisons and score a prespecified selector by held-out input.

Use --allow-partial for an explicitly incomplete pilot summary. Completed study outputs
require five matched, validated independent sources per cell.
"""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

SIZES = (40, 80)
EPOCHS = ('first', 'middle')
SHORTAGES = ('zero', 'positive')
CELLS = tuple(product(SIZES, EPOCHS, SHORTAGES))
METHODS = ('full', 'lns')
TOL = 0.00001


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def winner(f1, z1, f2, z2):
    """+1 when the first schedule wins, -1 when the second wins, zero on a tie."""
    for a, b in ((f1, f2), (z1, z2)):
        if abs(a - b) > TOL:
            return 1 if a < b else -1
    return 0


def write_table(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_records(folder):
    records = defaultdict(dict)
    for file in sorted(folder.rglob('*.json')):
        data = json.loads(file.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict) or data.get('method') not in METHODS:
            continue
        meta = data.get('meta') or {}
        if meta.get('size') not in SIZES:
            continue
        state = data['state_id']
        if (state != meta['state_id'] or meta['epoch'] not in EPOCHS or meta['shortage'] not in SHORTAGES
                or meta['rep'] not in range(1, 6) or meta.get('source_seed') is None):
            raise ValueError(f'Invalid state identity or design label: {file}')
        method = data['method']
        if method in records[state]:
            raise ValueError(f'Duplicate result for {state}/{method}: {file}')
        records[state][method] = data
    return records


def verify_pair(key, data, initial):
    for field in ('state_sha256', 'raw_file_sha256', 'model_sha256', 'initial_plan_sha256', 'solver_version'):
        values = [data[m].get(field) for m in METHODS]
        if not values[0] or values[0] != values[1]:
            raise ValueError(f'{key}: unmatched {field}')
    if data['full']['meta'].get('state_sha256') != data['full']['state_sha256']:
        raise ValueError(f'{key}: canonical state digest and metadata disagree')
    if data['full']['meta'] != data['lns']['meta']:
        raise ValueError(f'{key}: different state metadata')
    for field in ('initial_F', 'initial_Z'):
        vals = [data[m].get(field) for m in METHODS]
        if not all(finite(x) for x in vals) or abs(vals[0] - vals[1]) > TOL:
            raise ValueError(f'{key}: unmatched {field}')
    if any(k in data['full']['meta'] and
           abs(data['full'][k] - data['full']['meta'][k]) > TOL for k in ('initial_F','initial_Z')):
        raise ValueError(f'{key}: initial objectives differ from the frozen-state manifest')
    if (data['full']['initial_F'] > TOL) != (initial == 'positive'):
        raise ValueError(f'{key}: initial shortage disagrees with label')
    if any(not finite(data[m].get('budget_s')) or abs(data[m]['budget_s'] - 120) > TOL for m in METHODS):
        raise ValueError(f'{key}: unexpected time budget')


def result_rows(records):
    out = []
    for state, data in sorted(records.items()):
        first = next(iter(data.values()))
        meta = first['meta']
        row = dict(state_id=state, size=meta['size'], epoch=meta['epoch'],
                   shortage=meta['shortage'], rep=meta['rep'], source_seed=meta['source_seed'],
                   profile=meta.get('profile'), candidate_index=meta.get('candidate_index'),
                   t0=meta.get('t0'), t1=meta.get('t1'), initial_F=first.get('initial_F'),
                   initial_Z=first.get('initial_Z'))
        if len(data) == 2:
            verify_pair(state, data, row['shortage'])
        errors = []
        for m in METHODS:
            arm = data.get(m, {})
            for col in ('F', 'Z', 'valid', 'budget_s', 'elapsed_s', 'incumbent_s', 'cutoff',
                        'F_lower_bound', 'Z_lower_bound', 'Z_bound_F_cap', 'F_proven',
                        'Z_proven', 'state_sha256', 'raw_file_sha256', 'model_sha256', 'initial_plan_sha256',
                        'solver_version'):
                row[f'{m}_{col}'] = arm.get(col)
            row[f'{m}_stages'] = json.dumps(arm.get('stages'), ensure_ascii=False, sort_keys=True)
            if not arm:
                errors.append(f'{m}:missing')
                continue
            if arm.get('valid') is not True:
                errors.append(f'{m}:invalid_schedule')
            if not all(finite(arm.get(k)) for k in ('F', 'Z', 'elapsed_s')) or arm.get('F', 0) < -TOL:
                errors.append(f'{m}:invalid_measurement')
            elif arm['elapsed_s'] < 0 or arm['elapsed_s'] > 120.001:
                errors.append(f'{m}:over_budget')
        row['error'] = ','.join(errors)
        row['winner'] = ''
        if not errors:
            order = winner(row['full_F'], row['full_Z'], row['lns_F'], row['lns_Z'])
            row['winner'] = {1: 'full', 0: 'tie', -1: 'lns'}[order]
        out.append(row)
    return out


def cell(row):
    return (row['size'], row['epoch'], row['shortage'])


def select(training):
    counts = Counter(r['winner'] for r in training)
    return 'lns' if counts['lns'] > counts['full'] else 'full'


def build_summaries(rows):
    summaries = []
    decisions = []
    for classifier_cell in CELLS:
        group = [r for r in rows if cell(r) == classifier_cell]
        valid = [r for r in group if not r['error']]
        if len({r['rep'] for r in group}) != len(group) or len({r['source_seed'] for r in group}) != len(group):
            raise ValueError(f'Duplicate replicate or dependent inputs in cell {classifier_cell}')
        counts = Counter(r['winner'] for r in valid)
        s = dict(zip(('size', 'epoch', 'shortage'), classifier_cell))
        s.update(expected=5, found=len(group), compared=len(valid), full_wins=counts['full'],
                 lns_wins=counts['lns'], ties=counts['tie'], excluded=len(group)-len(valid),
                 full_cutoffs=sum(r['full_cutoff'] is True for r in group),
                 lns_cutoffs=sum(r['lns_cutoff'] is True for r in group))
        s['F_full_minus_lns_mean'] = mean([r['full_F'] - r['lns_F'] for r in valid]) if valid else None
        equal_F = [r for r in valid if abs(r['full_F']-r['lns_F']) <= TOL]
        s['same_F_n'] = len(equal_F)
        s['Z_full_minus_lns_mean_same_F'] = mean([r['full_Z'] - r['lns_Z'] for r in equal_F]) if equal_F else None
        s['fitted_choice'] = select(valid) if valid else None
        s['fitted_choice_tiebreak'] = counts['lns'] == counts['full'] if valid else None
        summaries.append(s)
        for r in valid:
            # Other cells are irrelevant to this table rule. The same input seed is
            # always withheld, including when it appears at another point in an episode.
            train = [x for x in valid if x['source_seed'] != r['source_seed']]
            decision = select(train)
            observed = {k:r[k] for k in ('state_id','source_seed','size','epoch','shortage')}
            observed.update(train_n=len(train), train_full=sum(x['winner']=='full' for x in train),
                            train_lns=sum(x['winner']=='lns' for x in train),
                            train_ties=sum(x['winner']=='tie' for x in train), choice=decision,
                            winner=r['winner'])
            for comparator in METHODS:
                observed[f'vs_{comparator}'] = winner(r[f'{decision}_F'], r[f'{decision}_Z'],
                                                       r[f'{comparator}_F'], r[f'{comparator}_Z'])
            decisions.append(observed)
    return summaries, decisions


def scores(rows):
    result = {'states':len(rows), 'source_seeds':len({r['source_seed'] for r in rows})}
    for arm in METHODS:
        signs = Counter(r[f'vs_{arm}'] for r in rows)
        for sign, key in ((1,'wins'),(0,'ties'),(-1,'losses')):
            result[f'vs_{arm}_{key}'] = signs[sign]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    if not args.input.is_dir():
        p.error(f'missing result directory {args.input}')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = result_rows(read_records(args.input))
    groups, choices = build_summaries(rows)
    by_slot = {(cell(row),row['rep']):row for row in rows}
    coverage = []
    for key, rep in product(CELLS, range(1,6)):
        row = by_slot.get((key,rep))
        identifier = f'{key[0]}_{key[1]}_{key[2]}_{rep}'
        coverage.append(dict(size=key[0], epoch=key[1], shortage=key[2], rep=rep,
                             expected_id=identifier, state_id=row['state_id'] if row else None,
                             status=(row['error'] or 'paired_valid') if row else 'no_pair_records'))
    by_seed = defaultdict(list)
    for choice in choices:
        by_seed[choice['source_seed']].append(choice)
    status = dict(complete=all(r['found']==r['compared']==5 for r in groups),
                  expected_states=40, found_states=len(rows), selector=scores(choices))
    # Write a header-only or blank file on incomplete reruns, never leave stale tables.
    for name, contents in [('state_pairs', rows), ('state_cells', groups), ('state_coverage',coverage),
                           ('heldout_choices', choices),
                           ('heldout_by_source_seed', [dict(source_seed=seed, **scores(items))
                                                       for seed,items in sorted(by_seed.items())])]:
        path = args.output / f'{name}.csv'
        if contents:
            write_table(path, contents)
        else:
            path.write_text('', encoding='utf-8')
    (args.output/'comparison_audit.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status))
    if not status['complete'] and not args.allow_partial:
        raise SystemExit('Incomplete or invalid state comparison; inspect state_cells.csv and state_pairs.csv.')


if __name__ == '__main__':
    main()
