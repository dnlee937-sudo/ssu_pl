"""Plan 3: (S) same-state comparison of a direct MILP solve and LNS, (O) 14-day operation of A/B/C.

S  A fixed state is reached by executing the deterministic due-date rule (policy A) up to a
   preregistered replanning point. From that identical state, the whole-window MILP ('milp') and
   the LNS ('lns') get the same model, candidates, trip menu (1..3 cars), validated start and
   120 s budget. The initial excess waiting of a state is observed, not selected.
O  The 180-run protocol of experiment_abc on a new grid: daily 20/30 x four resource conditions
   (base, park 50 %, staff 50 %, park 30 %) x 10 independent inputs x policies A/B/C.

python experiment_p3.py state --daily 40 --condition pk30 --seed 3 --point mid --method lns --outdir results/p3
python experiment_p3.py ops   --daily 20 --condition pk30 --seed 7 --policy B --outdir results/p3
"""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np

import experiment_abc as abc
from instance import SLOTS_PER_DAY
from run_main import BUDGET, HOLD_COST_DAY, LNS_SEED, conv
from simulate import Rolling

# ------------------------------------------------------------------ preregistered grids
OPS_DAILY = (20, 30)
OPS_CONDS = ('base', 'park', 'staff', 'pk30')
OPS_SEEDS = tuple(range(1, 11))
ARMS = ('A', 'B', 'C')

STATE_DAILY = (20, 40)              # about 40 and 80 vehicles in the first planning window
STATE_CONDS = ('base', 'pk30')
STATE_SEEDS = tuple(range(1, 6))
STATE_POINTS = ('first', 'mid')     # first replan; first replan on or after day 7 (second Monday)
METHODS = ('milp', 'lns')
MID_DAY = 7


def ops_cases():
    return [(d, c, s) for d in OPS_DAILY for c in OPS_CONDS for s in OPS_SEEDS]


def state_cases():
    return [(d, c, s, p) for d in STATE_DAILY for c in STATE_CONDS for s in STATE_SEEDS for p in STATE_POINTS]


def source_digests():
    out = abc.source_digests()
    root = Path(__file__).resolve().parent
    out['experiment_p3.py'] = hashlib.sha256((root / 'experiment_p3.py').read_bytes()).hexdigest()
    return out


def state_index(times, point):
    if point == 'first':
        return 0
    return next(i for i, t in enumerate(times) if t >= MID_DAY * SLOTS_PER_DAY)


def run_state(daily, cond, seed, point, method, budget=BUDGET):
    inst = abc.setup(daily, cond, seed, 'C')
    R = Rolling(inst, policy='init', m=1, budget=budget, seed=LNS_SEED, repair_limit=abc.REPAIR_SECONDS,
                verbose=False, record_repairs=True)
    times = R.replan_times()
    k = state_index(times, point)
    started = time.monotonic()
    for q in range(k):                                  # deterministic prefix under the due-date rule
        R.replan(times[q], times[q + 1])
    prefix = abc.serialize_trajectory(R.traj)
    digest = hashlib.sha256(json.dumps([times[k], prefix], sort_keys=True, default=conv).encode()).hexdigest()
    prefix_s = time.monotonic() - started
    R.policy = method
    R.rng = np.random.default_rng(LNS_SEED)
    t_next = times[k + 1] if k + 1 < len(times) else R.t_obs
    rec = R.replan(times[k], t_next)
    fp = abc.vehicle_fingerprint(inst)
    calls = rec.get('repair_calls', [])
    out = dict(schema_version=1, kind='state', name=f'S_d{daily}_{cond}_s{seed}_{point}_{method}',
               daily=daily, cond=cond, seed=seed, point=point, method=method, budget=budget,
               replan_index=k, t0=times[k], t1=rec['t1'], state_sha256=digest,
               vehicle_input_sha256=fp, input_sha256=abc.common_input_digest(inst, fp),
               n_veh=rec['n_veh'], ncol=rec['stats']['ncol'], init_source=rec['init_source'],
               init_F=rec['init_F'], init_Z=rec['init_obj'], final_F=rec['final_F'], final_Z=rec['final_obj'],
               stage1_F=rec.get('stage1_F'), valid=bool(rec['valid']), prefix_check=bool(rec['prefix_check']),
               rejected_by_check=rec.get('rejected_by_check', 0),
               milp_stage1=rec.get('milp_stage1'), milp_stage2=rec.get('milp_stage2'),
               lns_iter=rec['lns_iter'], lns_acc=rec['lns_acc'],
               repair_calls=len(calls), repair_time_limit=sum(c['time_limit'] for c in calls),
               replan_s=rec['total_s'], prefix_s=prefix_s, history=rec.get('history'),
               status='complete')
    return out


def run_ops(daily, cond, seed, arm, obs_days=abc.OBS_DAYS, budget=BUDGET):
    res = abc.run(daily, cond, seed, arm, obs_days=obs_days, budget=budget)
    res['kind'] = 'ops'
    return res


def stamp(result):
    result.update(source_sha256=source_digests(), hold_cost_day=HOLD_COST_DAY, search_seed=LNS_SEED,
                  solver_threads=1,
                  versions=dict(python=platform.python_version(),
                                **{m: metadata.version(m) for m in ('numpy', 'scipy', 'highspy')}),
                  **abc.execution_context())
    return result


def save(result, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / (result['name'] + '.json')
    with tempfile.NamedTemporaryFile('w', dir=outdir, prefix=result['name'], suffix='.tmp',
                                     delete=False, encoding='utf-8') as tmp:
        json.dump(result, tmp, default=conv, allow_nan=False, separators=(',', ':'))
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, target)
    print('Recorded', result['name'], result['status'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='kind', required=True)
    s = sub.add_parser('state')
    s.add_argument('--daily', type=int, choices=STATE_DAILY, required=True)
    s.add_argument('--condition', choices=STATE_CONDS, required=True)
    s.add_argument('--seed', type=int, choices=STATE_SEEDS, required=True)
    s.add_argument('--point', choices=STATE_POINTS, required=True)
    s.add_argument('--method', choices=METHODS, required=True)
    o = sub.add_parser('ops')
    o.add_argument('--daily', type=int, choices=OPS_DAILY, required=True)
    o.add_argument('--condition', choices=OPS_CONDS, required=True)
    o.add_argument('--seed', type=int, choices=OPS_SEEDS, required=True)
    o.add_argument('--policy', choices=ARMS, required=True)
    o.add_argument('--obs-days', type=int, default=abc.OBS_DAYS, help='smoke tests only')
    for q in (s, o):
        q.add_argument('--budget', type=float, default=BUDGET, help='smoke tests only')
        q.add_argument('--outdir', type=Path, required=True)
    a = p.parse_args()
    if a.kind == 'state':
        name = f'S_d{a.daily}_{a.condition}_s{a.seed}_{a.point}_{a.method}'
    else:
        name = f'd{a.daily}_{a.condition}_s{a.seed}_{a.policy}'
    target = a.outdir / (name + '.json')
    if target.exists() and json.loads(target.read_text()).get('status') == 'complete':
        print('Retained first recorded result', name)      # a completed arm is never recomputed
        return 0
    try:
        if a.kind == 'state':
            res = run_state(a.daily, a.condition, a.seed, a.point, a.method, budget=a.budget)
        else:
            res = run_ops(a.daily, a.condition, a.seed, a.policy, obs_days=a.obs_days, budget=a.budget)
    except Exception as exc:                                # keep a record of the failure for the audit
        res = dict(schema_version=1, kind=a.kind, name=name, status='failed',
                   error_type=type(exc).__name__, error=str(exc))
        print(f'FAILED {name}: {exc}', file=sys.stderr, flush=True)
    save(stamp(res), a.outdir)
    return 0 if res['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
