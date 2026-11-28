"""Validate the frozen 180-run manifest, then execute the assigned case triads in order."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SHARDS = 40
CASES = set(product(('10', '20', '30', '40'), ('base', 'park', 'staff'), ('1', '2', '3', '4', '5')))
ARM_FIELDS = {
    'A': ('init', '1', '', ''),
    'B': ('lns', '1', '11', '4'),
    'C': ('lns', '3', '11', '4'),
}


def index_manifest(manifest, baseline):
    with baseline.open(newline='', encoding='utf-8-sig') as fp:
        baseline_rows = list(csv.DictReader(fp))
    def case_key(row):
        return row['daily'], row['condition'], row['input_seed']
    hashes = {case_key(r): r['vehicle_input_sha256'] for r in baseline_rows}
    if len(baseline_rows) != len(CASES) or set(hashes) != CASES:
        raise ValueError('Archive does not contain exactly the 60 expected inputs')
    with manifest.open(newline='', encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    shards = defaultdict(list)
    seen = set()
    case_shard = {}
    for r in rows:
        case = case_key(r)
        arm = r['policy']
        if case not in CASES or arm not in ARM_FIELDS or (case, arm) in seen:
            raise ValueError(f'Unexpected or duplicate run: {case}, {arm}')
        seen.add((case, arm))
        expected_id = 'd{}_{}_s{}'.format(*case)
        if r['case_id'] != expected_id or r['run_id'] != f'{expected_id}_{arm}':
            raise ValueError(f'Wrong labels in {r}')
        sha = r['vehicle_input_sha256']
        if not re.fullmatch('[a-f0-9]{64}', sha) or sha != hashes[case]:
            raise ValueError(f'Archived input mismatch for {expected_id}')
        if tuple(r[k] for k in ('solver_mode', 'max_convoy', 'lns_seed', 'partial_milp_limit_sec')) != ARM_FIELDS[arm]:
            raise ValueError(f'Policy settings differ from plan: {r["run_id"]}')
        if tuple(r[k] for k in ('obs_days', 'horizon_business_days', 'slot_min', 'block_min', 'replan_budget_sec')) != ('14', '4', '5', '5', '120'):
            raise ValueError(f'Planning settings differ from plan: {r["run_id"]}')
        shard = int(r['shard_id'])
        if case_shard.setdefault(case, shard) != shard:
            raise ValueError(f'Case split across workers: {expected_id}')
        shards[shard].append(r)
    if len(seen) != len(CASES)*len(ARM_FIELDS) or set(shards) != set(range(1, SHARDS+1)):
        raise ValueError('Manifest does not cover all 180 runs and all 40 shards')
    if Counter(len(items) for items in shards.values()) != {3: 20, 6: 20}:
        raise ValueError('Unexpected number of runs per shard')
    for shard, items in shards.items():
        items.sort(key=lambda r: int(r['shard_run_order']))
        if [int(r['shard_run_order']) for r in items] != list(range(1, len(items)+1)):
            raise ValueError(f'Missing or duplicate run order in shard {shard}')
    return shards


def verify_inputs(shards):
    from experiment_abc import common_input_digest, setup, vehicle_fingerprint

    digests = {}
    for items in shards.values():
        for r in items:
            inst = setup(int(r['daily']), r['condition'], int(r['input_seed']), r['policy'])
            sha = vehicle_fingerprint(inst)
            if sha != r['vehicle_input_sha256']:
                raise ValueError(f'Generated vehicles disagree with archive for {r["run_id"]}')
            digest = common_input_digest(inst, sha)
            if digests.setdefault(r['case_id'], digest) != digest:
                raise ValueError(f'Policy-dependent exogenous input for {r["case_id"]}')
            sizes = {trip.q for trip in inst.trip_types}
            expected = set(range(1, int(r['max_convoy'])+1))
            if sizes != expected or any(t.kid != n for n, t in enumerate(inst.trip_types)):
                raise ValueError(f'Unexpected trip menu for {r["run_id"]}')


def run_shard(items, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    failed = []
    for r in items:
        run_id = r['run_id']
        path = outdir / f'{run_id}.json'
        try:
            attempt = int(os.environ.get('GITHUB_RUN_ATTEMPT', '1'))
            if attempt > 1 and path.exists() and json.loads(path.read_text())['status'] == 'failed':
                # Retain the failed attempt before a retry. Completed arms are immutable.
                old = outdir / f'{run_id}.before-attempt-{attempt}.failed'
                if old.exists():
                    raise FileExistsError(old)
                path.rename(old)
            print(f'Running {run_id}', flush=True)
            subprocess.run([sys.executable, str(ROOT / 'experiment_abc.py'), '--daily', r['daily'],
                            '--condition', r['condition'], '--seed', r['input_seed'],
                            '--policy', r['policy'], '--outdir', str(outdir)], check=True)
            result = json.loads(path.read_text())
            if (result['name'] != run_id or result['status'] != 'complete'
                    or result['vehicle_input_sha256'] != r['vehicle_input_sha256']
                    or result['q_max'] != int(r['max_convoy'])):
                raise ValueError(f'Output failed manifest check: {run_id}')
        except (subprocess.CalledProcessError, KeyError, OSError, ValueError) as exc:
            print(f'FAILED {run_id}: {exc}', file=sys.stderr, flush=True)
            failed.append(run_id)
    if failed:
        raise SystemExit('Incomplete runs: ' + ', '.join(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT / 'planned_runs.csv')
    p.add_argument('--baseline', type=Path, default=ROOT / 'baseline_abc.csv')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--matrix', action='store_true')
    mode.add_argument('--shard', type=int, choices=range(1, SHARDS+1))
    p.add_argument('--verify-inputs', action='store_true')
    p.add_argument('--outdir', type=Path, default=Path('results/abc'))
    args = p.parse_args()
    shards = index_manifest(args.manifest, args.baseline)
    if args.verify_inputs:
        verify_inputs(shards)
    if args.matrix:
        print(json.dumps({'shard': sorted(shards)}))
    else:
        run_shard(shards[args.shard], args.outdir)


if __name__ == '__main__':
    main()
