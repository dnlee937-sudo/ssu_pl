"""Preregistered small-state proof benchmark, 15 first and 15 operational states.

Selection only inspects the initial EDD solution and independently checked
history before either comparison is run. Every intended index is accounted
for, including empty strata and validation failures.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from experiment_abc import setup
from option3_states import Unfilled, fixed_next, load_state, save_state
from simulate import Rolling
from instance import SLOTS_PER_DAY

ROOT = Path(__file__).resolve().parent
EXACT_LIMIT = 1800
LNS_BUDGET = 120
SIZE_LOW = 4
SIZE_HIGH = 12
SEED_ATTEMPTS = 12
F_TOL = 1e-5
Z_TOL = 1e-5


def config(index):
    if not 0 <= index < 30:
        raise ValueError('index must be 0..29')
    if index < 15:
        daily, rep = divmod(index, 3)
        return daily + 2, ('base', 'park', 'staff')[rep], 'first', None, rep + 1
    daily, rep = divmod(index - 15, 5)
    cond = ('base', 'staff', 'park', 'pk30', 'pk30')[rep]
    return daily + 2, cond, 'middle', ('zero' if rep < 3 else 'positive'), rep + 1


def state_id(index):
    return f'small-{index:02d}'


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def select(index, directory):
    daily, condition, epoch, shortage, rep = config(index)
    sid = state_id(index)
    target = directory / f'{sid}.state.json'
    missing = directory / f'{sid}.unfilled.json'
    manifest = dict(index=index, state_id=sid, daily=daily, condition=condition,
                    epoch=epoch, shortage_target=shortage, rep=rep, history_policy='EDD/q1',
                    common_transport_limit=1)
    attempts = []
    for attempt in range(SEED_ATTEMPTS):
        # Disjoint deterministic candidate banks for all cells, independent
        # of the earlier dissertation runs (seeds 1 and 2).
        seed = 31001 + 100 * index + attempt
        inst = setup(daily, condition, seed, 'A')
        sim = Rolling(inst, policy='init', m=1, seed=11, budget=120, carry=False,
                      t_obs=14*SLOTS_PER_DAY)
        times = sim.replan_times()
        seen = []
        for j, start in enumerate(times):
            end = times[j + 1] if j + 1 < len(times) else sim.t_obs
            is_eligible = (j == 0) if epoch == 'first' else (j > 0)
            if is_eligible:
                n = len(sim.window_state(start, sim.window_end(start)).vehs)
                if SIZE_LOW <= n <= SIZE_HIGH:
                    meta = dict(manifest, size=n, shortage=shortage, source_seed=seed,
                                candidate_attempt=attempt, replan_index=j, prior_candidates=attempts,
                                rejected_at_this_seed=seen)
                    try:
                        save_state(target, sim, start, fixed_next(sim, start), meta)
                    except Unfilled as err:
                        seen.append(dict(t0=start, n=n, reason=str(err)))
                    else:
                        if missing.exists():
                            missing.unlink()
                        return target
                else:
                    seen.append(dict(t0=start, n=n, reason='outside size range'))
            if epoch == 'first':
                break
            # Generate the true operating history, including any event replans.
            # Verification errors are fatal; a faulty prefix must not silently
            # advance us to a different, more convenient state.
            rec = sim.replan(start, end)
            if not rec['valid'] or not rec['prefix_check']:
                raise ValueError(f'Invalid EDD prefix at seed {seed}, slot {start}')
        attempts.append(dict(seed=seed, rejected=seen))
    if target.exists():
        target.unlink()
    write_json(missing, dict(manifest, status='unfilled', seeds_examined=attempts))
    return None


def run_worker(index, directory, lns_budget, exact_limit):
    path = select(index, directory)
    if path is None:
        print(f'{state_id(index)}: unfilled according to preregistered criteria')
        return
    for method in ('lns', 'exact'):
        output = directory / f'{state_id(index)}_{method}.json'
        command = [sys.executable, str(ROOT / 'option3_compare.py'), '--method', method,
                   '--state', str(path), '--output', str(output), '--budget', str(lns_budget),
                   '--exact-stage-limit', str(exact_limit)]
        subprocess.run(command, check=True)


def only(directory, filename):
    files = list(directory.rglob(filename))
    if len(files) > 1:
        raise ValueError(f'Duplicate files for {filename}: {files}')
    return files[0] if files else None


def read(path):
    return json.loads(path.read_text())


def audit_trial(index, source, lns_budget=LNS_BUDGET, exact_limit=EXACT_LIMIT):
    sid = state_id(index)
    no_state = only(source, f'{sid}.unfilled.json')
    state = only(source, f'{sid}.state.json')
    methods = {m: only(source, f'{sid}_{m}.json') for m in ('lns', 'exact')}
    daily, condition, epoch, shortage, rep = config(index)
    row = dict(index=index, state_id=sid, daily=daily, condition=condition,
               epoch=epoch, shortage_target=shortage, rep=rep)
    if no_state:
        if state or any(methods.values()) or read(no_state).get('state_id') != sid:
            raise ValueError(f'Contradictory state records for {sid}')
        return dict(row, status='unfilled')
    if not state or not all(methods.values()):
        return dict(row, status='missing')
    _, _, _, meta = load_state(state)
    lns, exact = (read(methods[m]) for m in ('lns', 'exact'))
    if meta['state_id'] != sid or any(meta[k] != v for k, v in row.items()):
        raise ValueError(f'{sid}: file metadata does not match the design')
    if not SIZE_LOW <= meta['size'] <= SIZE_HIGH:
        raise ValueError(f'{sid}: state size outside accepted window')
    raw_sha256 = hashlib.sha256(state.read_bytes()).hexdigest()
    for arm, result in [('lns', lns), ('exact', exact)]:
        if (result['method'] != arm or result['state_id'] != sid
                or result['raw_file_sha256'] != raw_sha256
                or result['state_sha256'] != meta['state_sha256']
                or result['meta']['state_sha256'] != meta['state_sha256']):
            raise ValueError(f'{sid}: mislabeled {arm} or mismatched state')
        if abs(result['initial_F']-meta['initial_F']) > F_TOL or abs(result['initial_Z']-meta['initial_Z']) > Z_TOL:
            raise ValueError(f'{sid}: {arm} started from a different objective')
    if lns['budget_s'] != lns_budget or exact['exact_stage_limit_s'] != exact_limit:
        raise ValueError(f'{sid}: computational budget differs from the registered design')
    for key in ('model_sha256', 'initial_plan_sha256', 'solver_version'):
        if not exact.get(key) or exact[key] != lns.get(key):
            raise ValueError(f'{sid}: {key} mismatch')
    row.update(seed=meta['source_seed'], active=meta['size'], initial_F=meta['initial_F'],
               initial_Z=meta['initial_Z'], exact_F=exact['F'], exact_Z=exact['Z'],
               lns_F=lns['F'], lns_Z=lns['Z'], F_lower_bound=exact.get('F_lower_bound'),
               Z_lower_bound=exact.get('Z_lower_bound'), Z_bound_F_cap=exact.get('Z_bound_F_cap'),
               F_proven=bool(exact['F_proven']), Z_proven=bool(exact['Z_proven']),
               lns_valid=lns['valid'], exact_valid=exact['valid'],
               lns_elapsed_s=lns['elapsed_s'], exact_elapsed_s=exact['elapsed_s'],
               lns_cutoff=lns['cutoff'], exact_cutoff=exact['cutoff'])
    if not lns['valid'] or not exact['valid']:
        return dict(row, status='validation_failure')
    if row['Z_proven'] and not row['F_proven']:
        raise ValueError(f'{sid}: uncertified lexicographic optimum')
    if not row['F_proven']:
        return dict(row, status='F_unproven')
    dF = lns['F'] - exact['F']
    if dF < -F_TOL:
        raise ValueError(f'{sid}: claimed minimum F exceeded by LNS')
    row['F_attained'] = abs(dF) <= F_TOL
    row['Z_attained'] = None
    if row['F_attained'] and row['Z_proven']:
        dZ = lns['Z'] - exact['Z']
        if dZ < -Z_TOL:
            raise ValueError(f'{sid}: claimed minimum Z exceeded by LNS')
        row['Z_attained'] = abs(dZ) <= Z_TOL
        row['Z_gap_won'] = dZ
        row['Z_gap_pct'] = 100 * dZ / exact['Z'] if exact['Z'] else None
    return dict(row, status='both_proven' if row['Z_proven'] else 'only_F_proven')


def audit(source, output):
    rows = [audit_trial(i, source) for i in range(30)]
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'small_comparison.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    statuses = Counter(r['status'] for r in rows)
    report = dict(expected_states=30, statuses=dict(statuses),
                  proven_both=statuses['both_proven'],
                  F_attained=sum(r.get('F_attained') is True for r in rows),
                  both_attained=sum(r.get('Z_attained') is True for r in rows))
    write_json(output / 'small_summary.json', report)
    if statuses['missing'] or statuses['validation_failure']:
        raise SystemExit(f'Incomplete or invalid records: {report}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('worker', 'select'):
        q = subs.add_parser(name)
        q.add_argument('--index', required=True, type=int, choices=range(30))
        q.add_argument('--out', required=True, type=Path)
        if name == 'worker':
            q.add_argument('--budget', type=float, default=LNS_BUDGET)
            q.add_argument('--exact-stage-limit', type=float, default=EXACT_LIMIT)
    q = subs.add_parser('audit')
    q.add_argument('--input', required=True, type=Path)
    q.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'worker':
        run_worker(args.index, args.out, args.budget, args.exact_stage_limit)
    elif args.command == 'select':
        select(args.index, args.out)
    else:
        audit(args.input, args.out)


if __name__ == '__main__':
    main()
