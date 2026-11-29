"""Prespecified 14-day full-MILP, LNS and state-selected rolling experiment."""
import argparse
import fcntl
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import aggregate_abc as audit
from experiment_abc import common_input_digest, setup
from option3_rolling import daily_history, output_record
from run_main import HOLD_COST_DAY
from simulate import Rolling


DAILY = (20, 30)
CONDITIONS = ('base', 'park', 'staff', 'pk30')
SEEDS = tuple(range(101, 111))
PHASE_SEEDS = {'pilot': SEEDS[:3], 'main': SEEDS[3:]}
ARMS = {'FULL': 'full', 'LNS': 'lns', 'SELECT': 'switch'}
SHARDS = 40
BUDGET = 120
DAYS = 14


def phase_tasks(phase):
    return [((daily, condition, seed), arm)
            for seed, daily, condition, arm in
            product(PHASE_SEEDS[phase], DAILY, CONDITIONS, ARMS)]


def run_name(case, arm):
    return 'd{}_{}_s{}_{}'.format(*case, arm)


def write_manifest(path):
    rows = []
    for seed, daily, condition in product(SEEDS, DAILY, CONDITIONS):
        inst = setup(daily, condition, seed, 'C')
        vehicle_hash = audit.vehicle_sha(inst)
        rows.append(dict(daily=daily, condition=condition, input_seed=seed,
                         phase='pilot' if seed in PHASE_SEEDS['pilot'] else 'main',
                         n_vehicles=len(inst.vehicles), park_in=inst.park_cap['IN'],
                         park_out=inst.park_cap['OUT'], rent_max=inst.rent_max,
                         q_max=max(t.q for t in inst.trip_types),
                         scheduled_replans=len(Rolling(inst).replan_times()),
                         vehicle_input_sha256=vehicle_hash,
                         input_sha256=common_input_digest(inst, vehicle_hash)))
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.write_csv(path, rows)


def selection_sources():
    root = Path(__file__).resolve().parent
    names = ('rolling_selection_study.py', 'sw_engine.py', 'option3_compare.py',
             'option3_rolling.py', 'aggregate_abc.py', 'option3_states.py')
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def check_identity(case, arm, data, inst):
    audit.require((data['daily'], data['cond'], data['seed']) == case, 'different source case')
    audit.require(data['arm'] == arm, 'different arm')
    audit.require(data['status'] == 'complete' and data['checker_ok'] and data['n_viol'] == 0,
                  'unfinished or infeasible schedule')
    audit.require((data['obs_days'], data['budget'], data['q_max'], data['solver_threads'],
                   data['m'], data['search_seed'], data['hold_cost_day'])
                  == (DAYS, BUDGET, 3, 1, 1, 11, HOLD_COST_DAY), 'different study protocol')
    fingerprint = audit.vehicle_sha(inst)
    audit.require(data['vehicle_input_sha256'] == fingerprint, 'vehicle fingerprint mismatch')
    audit.require(data['input_sha256'] == common_input_digest(inst, fingerprint),
                  'exogenous input fingerprint mismatch')
    audit.require(data['selection_source_sha256'] == selection_sources(), 'changed selection code')
    if os.environ.get('GITHUB_ACTIONS') == 'true':
        audit.require(data['git_commit'] == os.environ['GITHUB_SHA'] and
                      str(data['github_run_id']) == os.environ['GITHUB_RUN_ID'],
                      'result belongs to a different execution')


def check_choices(arm, data, inst):
    expected_times = list(Rolling(inst, carry=False).replan_times())
    choices = data['selection_log']
    audit.require([r['t0'] for r in choices] == expected_times, 'incomplete selection history')
    audit.require([r['t0'] for r in data['log']] == expected_times, 'incomplete execution history')
    for index, (r, step) in enumerate(zip(choices, data['log'])):
        audit.require(r['first'] == (index == 0), 'wrong decision epoch')
        active = r['active_n']
        initial = r['initial_F']
        audit.require(isinstance(active, int) and active >= 0 and
                      math.isfinite(initial) and initial >= 0, 'invalid current state')
        choice = arm
        if arm == 'SELECT':
            choice = 'LNS' if initial > 1e-5 and (index == 0 or active >= 60) else 'FULL'
        audit.require(r['selected_solver'] == choice, 'unregistered solver choice')
        audit.require(math.isfinite(r['elapsed_s']) and 0 <= r['elapsed_s'] <= BUDGET + 1e-6,
                      'end-to-end decision time exceeded')
        audit.require(r['independently_feasible'] and step['valid'] and step['prefix_check'],
                      'failed plan or committed prefix check')
        audit.require(r['outside_training_size'] == (active < 40 or active > 80),
                      'incorrect size extrapolation flag')


def replay(case, arm, data):
    inst = setup(*case, 'C')
    check_identity(case, arm, data, inst)
    check_choices(arm, data, inst)
    # The independent ABC replayer uses its arm code only to derive the transport menu.
    f_value, total, check, trajectory = audit.replay(inst, dict(data, arm='C'), with_trajectory=True)
    history = daily_history(inst, data, check, trajectory)
    weekend = sum(day['F'] for day in history if day['weekend'])
    return dict(F=f_value, Z=total, weekend_F=weekend, day_history=history,
                independently_feasible=True)


def calculate(case, arm, folder):
    from sw_engine import run

    folder.mkdir(parents=True, exist_ok=True)
    name = run_name(case, arm)
    path = folder / (name + '.selection.json')
    with (folder / (name + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            previous = json.loads(path.read_bytes())
            for key, value in replay(case, arm, previous).items():
                audit.require(previous[key] == value, f'cached replay mismatch: {key}')
            print('Retaining verified', name, flush=True)
            return
        print('Computing', name, flush=True)
        data = run(case, ARMS[arm], obs_days=DAYS, budget=BUDGET)
        data.update(arm=arm, condition=case[1], input_seed=case[2], name=name,
                    selection_schema_version=1, selection_source_sha256=selection_sources())
        try:
            if data.get('status') != 'complete':
                raise RuntimeError(data.get('error', 'incomplete experiment'))
            data.update(replay(case, arm, data))
        except Exception as exc:
            data['worker_error'] = str(exc)
            attempt = os.environ.get('GITHUB_RUN_ATTEMPT', '1')
            output_record(data, folder / (name + '.attempt' + attempt + '.failed'))
            raise
        output_record(data, path)
        print(f'Verified {name}: F={data["F"]}, Z={data["Z"]:.2f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    worker = commands.add_parser('worker')
    worker.add_argument('--phase', choices=PHASE_SEEDS, required=True)
    worker.add_argument('--shard', type=int, choices=range(1, SHARDS + 1), required=True)
    worker.add_argument('--out', type=Path, required=True)
    one = commands.add_parser('one')
    one.add_argument('--daily', type=int, choices=DAILY, required=True)
    one.add_argument('--condition', choices=CONDITIONS, required=True)
    one.add_argument('--seed', type=int, choices=SEEDS, required=True)
    one.add_argument('--arm', choices=ARMS, required=True)
    one.add_argument('--out', type=Path, required=True)
    matrix = commands.add_parser('matrix')
    matrix.add_argument('--phase', choices=PHASE_SEEDS, required=True)
    manifest = commands.add_parser('manifest')
    manifest.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'one':
        calculate((args.daily, args.condition, args.seed), args.arm, args.out)
    elif args.action == 'manifest':
        write_manifest(args.out)
    elif args.action == 'matrix':
        print(json.dumps(list(range(1, SHARDS + 1))))
    else:
        tasks = phase_tasks(args.phase)[args.shard - 1::SHARDS]
        for (daily, condition, seed), arm in tasks:
            subprocess.run([sys.executable, __file__, 'one', '--daily', str(daily),
                            '--condition', condition, '--seed', str(seed), '--arm', arm,
                            '--out', str(args.out)], check=True)


if __name__ == '__main__':
    main()
