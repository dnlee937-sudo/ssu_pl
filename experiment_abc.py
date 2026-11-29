"""Run a single preregistered 14-day comparison. Each case/arm has one immutable result."""
import argparse
from dataclasses import asdict, fields, replace
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from instance import generate, SLOTS_PER_DAY
from run_main import BUDGET, CONDS, DAILY, HOLD_COST_DAY, LNS_SEED, SEEDS, conv, resources
from simulate import Rolling

OBS_DAYS = 14
REPAIR_SECONDS = 4.0


def vehicle_fingerprint(inst):
    # Same fields/encoding as the corrected archived comparisons (audit_costs.py).
    records = [dict(vid=v.vid, arrival=v.arrival, init_loc=v.init_loc, tasks=v.tasks,
                    deadline=v.deadline, approval_at=v.approval_at, response_delay=v.response_delay,
                    fault=v.fault, done=v.done) for v in inst.vehicles]
    return hashlib.sha256(json.dumps(records, sort_keys=True, default=lambda v: v.item()).encode()).hexdigest()


def common_input_digest(inst, vehicle_digest):
    data = {f.name: getattr(inst, f.name) for f in fields(inst)
            if f.name not in ('vehicles', 'trip_types', 'staff_resources')}
    data.update(vehicles=vehicle_digest, staff_resources=sorted(inst.staff_resources))
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=conv).encode()).hexdigest()


def setup(daily, cond, seed, arm):
    caps, inner, outer, rent_max = resources(daily, cond)
    inst = generate(daily, seed, park_in=inner, park_out=outer, rent_max=rent_max, caps=caps)
    inst.hold_cost_day = HOLD_COST_DAY
    if arm in ('A', 'B'):
        singles = (trip for trip in inst.trip_types if trip.q == 1)
        inst.trip_types = [replace(trip, kid=k) for k, trip in enumerate(singles)]
    return inst


def solver_counts(log):
    calls = [call for replan in log for call in replan['repair_calls']]
    return dict(calls=len(calls), time_limit=sum(c['time_limit'] for c in calls),
                incumbent=sum(c['has_incumbent'] for c in calls),
                time_limit_with_incumbent=sum(c['time_limit'] and c['has_incumbent'] for c in calls),
                time_limit_without_incumbent=sum(c['time_limit'] and not c['has_incumbent'] for c in calls),
                accepted=sum(c['accepted'] for c in calls))


def serialize_trajectory(traj):
    return dict(modes=[(vid, off, md.label, md.f, md.g, s) for vid, off, md, s in traj['modes']],
                trips=traj['trips'], exits=traj['exits'], rent=traj['rent'],
                crew={f'{kid}@{s}': counts for (kid, s), counts in traj['crew'].items()})


def source_digests():
    root = Path(__file__).resolve().parent
    return {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in
            ['instance.py', 'construct.py', 'model.py', 'simulate.py', 'checker.py',
             'run_main.py', 'experiment_abc.py']}


def execution_context():
    commit = os.environ.get('GITHUB_SHA')
    if not commit:
        try:
            commit = subprocess.check_output(
                ['git', 'rev-parse', '--verify', 'HEAD'], cwd=Path(__file__).resolve().parent,
                text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return dict(git_commit=commit, github_run_id=os.environ.get('GITHUB_RUN_ID'),
                github_run_attempt=os.environ.get('GITHUB_RUN_ATTEMPT'))


def run(daily, cond, seed, arm, *, obs_days=OBS_DAYS, budget=BUDGET):
    inst = setup(daily, cond, seed, arm)
    policy = 'init' if arm == 'A' else 'lns'
    model = Rolling(inst, policy=policy, m=1, budget=budget, seed=LNS_SEED, t_obs=obs_days*SLOTS_PER_DAY,
                    repair_limit=REPAIR_SECONDS, verbose=True, record_repairs=True)
    return run_model(model, daily, cond, seed, arm, obs_days, budget)


def run_model(model, daily, cond, seed, arm, obs_days, budget):
    """Execute this rolling policy and serialize its checked history and common inputs."""
    inst, policy = model.inst, model.policy
    fingerprint = vehicle_fingerprint(inst)
    started = time.monotonic()
    result = dict(schema_version=1, name=f'd{daily}_{cond}_s{seed}_{arm}', daily=daily, cond=cond,
                  seed=seed, arm=arm, policy=policy, m=1, budget=budget, obs_days=obs_days,
                  search_seed=LNS_SEED, repair_limit=REPAIR_SECONDS, source_sha256=source_digests(),
                  solver_threads=1, stage1_limit=model.stage1_limit,
                  versions=dict(python=platform.python_version(),
                                **{m: metadata.version(m) for m in ('numpy','scipy','highspy')}),
                  vehicle_input_sha256=fingerprint, input_sha256=common_input_digest(inst,fingerprint),
                  caps=inst.caps, park_in=inst.park_cap['IN'], park_out=inst.park_cap['OUT'],
                  rent_max=inst.rent_max, hold_cost_day=inst.hold_cost_day, meta=inst.meta,
                  n_vehicles=len(inst.vehicles), n_new=sum(v.cohort=='new' for v in inst.vehicles),
                  n_init=sum(v.cohort=='init' for v in inst.vehicles),
                  trip_types=[asdict(t) for t in inst.trip_types], q_max=max(t.q for t in inst.trip_types),
                  **execution_context())
    try:
        chk, ev = model.run()
        result.update(checker_ok=bool(chk['ok']), n_viol=int(chk['n_viol']), violations=chk['violations'][:10])
        expected = model.replan_times()
        if [r['t0'] for r in model.log] != list(expected):
            raise RuntimeError('Incomplete replan sequence')
        if not (chk['ok'] and not chk['n_viol'] and all(r['valid'] and r['prefix_check'] for r in model.log)):
            raise RuntimeError('The trajectory or a committed prefix failed the independent checker')
        if sum(r['lns_acc'] for r in model.log) != solver_counts(model.log)['accepted']:
            raise RuntimeError('Repair acceptance telemetry disagrees with the search log')
        result.update(status='complete', eval=ev, excess_in_space_min=chk['excess_in_space_min'],
                      total_cost=sum(ev[k] for k in ('econ','hold_cost','residual_work_lb','residual_late_lb')),
                      transport_cost=ev['trips'], normal_deliveries=ev['status'].get('released',0))
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        print(f"FAILED {result['name']}: {exc}", file=sys.stderr, flush=True)
    result.update(log=[{k:v for k,v in r.items() if k != 'history'} for r in model.log],
                  trajectory=serialize_trajectory(model.traj), replans=len(model.log),
                  replans_valid=sum(bool(r.get('valid') and r.get('prefix_check')) for r in model.log),
                  wall_s=time.monotonic()-started, solver_counts=solver_counts(model.log))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--daily', choices=DAILY, type=int, required=True)
    p.add_argument('--condition', choices=CONDS, required=True)
    p.add_argument('--seed', choices=SEEDS, type=int, required=True)
    p.add_argument('--policy', choices=('A','B','C'), required=True)
    p.add_argument('--outdir', type=Path, required=True)
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    name = f'd{args.daily}_{args.condition}_s{args.seed}_{args.policy}'
    target = args.outdir / (name + '.json')
    # Prevent two workers from calculating and selecting among different time-limited schedules.
    with (args.outdir / (name + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if target.exists():
            saved = json.loads(target.read_text())
            if saved['source_sha256'] != source_digests():
                raise RuntimeError('Existing output came from a different source version')
            print('Retained first recorded result', name, saved['status'])
            return 0 if saved['status'] == 'complete' else 1
        result = run(args.daily, args.condition, args.seed, args.policy)
        with tempfile.NamedTemporaryFile('w', dir=args.outdir, prefix=name, suffix='.tmp',
                                         delete=False, encoding='utf-8') as tmp:
            try:
                json.dump(result, tmp, default=conv, allow_nan=False, separators=(',',':'))
                tmp.flush()
                os.fsync(tmp.fileno())
            except BaseException:
                os.unlink(tmp.name)
                raise
        os.replace(tmp.name, target)
        print('Recorded', name, result['status'], flush=True)
        return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
