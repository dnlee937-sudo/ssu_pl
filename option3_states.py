"""Create/check frozen synthetic planning inputs before either solver is timed.

Availability, completed commitments, and the transport menu are common to both
methods. The two designed input profiles generate baseline/parking-pressure
states, not a causal contrast for the effect of initial excess alone.
"""
import argparse
import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path
import tempfile

import numpy as np

import checker
from experiment_abc import serialize_trajectory
from instance import (Instance, Vehicle, TripType, SLOTS_PER_DAY, REPLAN_SLOT,
                      build_modes, generate, is_business_day, INF)
from run_main import resources, HOLD_COST_DAY
from simulate import Rolling, ExecutionGateError, replay

FORMAT = 1
ATTEMPTS = 12


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def digest(obj):
    # JSON turns integer day keys into strings. Canonicalize before sorting so
    # days 2 and 10 give the same digest in memory and after a disk round-trip.
    json_value = json.loads(json.dumps(obj, default=scalar, allow_nan=False))
    data = json.dumps(json_value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def instance_record(rolling, t0):
    inst = rolling.inst
    result = {f.name: getattr(inst, f.name) for f in fields(inst)
              if f.name not in ('vehicles', 'trip_types', 'staff_resources')}
    result['vehicles'] = []
    for v in inst.vehicles:
        if v.arrival is not None and v.arrival // SLOTS_PER_DAY > t0 // SLOTS_PER_DAY:
            continue
        item = {f.name: getattr(v, f.name) for f in fields(v) if f.name != 'modes'}
        if v.approval_at is not None and v.approval_at > t0:
            item['approval_at'] = INF
        if v.fault and v.fault['notice'] > t0:
            item['fault'] = None
        elif v.fault and v.fault['decision'] > t0:
            item['fault'] = dict(notice=v.fault['notice'], decision=INF, outcome='pending',
                                 collect_delay=0, extend_slots=0)
        completion = replay(v, rolling.by_v, t0)['completion']
        if completion is None or (v.response_delay is not None and completion+v.response_delay > t0):
            item['response_delay'] = None
        result['vehicles'].append(item)
    result['staff_resources'] = sorted(inst.staff_resources)
    result['trip_types'] = [asdict(t) for t in inst.trip_types]
    return result


def restore(record):
    data = record['instance'].copy()
    data['vehicles'] = [Vehicle(**v, modes=build_modes(v['tasks']) if v['tasks'] else [])
                        for v in data['vehicles']]
    data['trip_types'] = [TripType(**item) for item in data['trip_types']]
    data['staff_resources'] = set(data['staff_resources'])
    inst = Instance(**data)
    sim = Rolling(inst, policy='lns', budget=120, m=1, seed=11, repair_limit=4,
                  carry=False, record_repairs=True)
    past = record['trajectory']
    for vid, off, label, f, g, start in past['modes']:
        catalog = build_modes(sim.V[vid].tasks[off:])
        mode, = [m for m in catalog if (m.label, m.f, m.g) == (label, f, g)]
        sim.traj['modes'].append((vid, off, mode, start))
        sim.by_v[vid].append(('mode', start, off, mode))
    for vid, key, start in past['trips']:
        sim.traj['trips'].append((vid, key, start))
        sim.by_v[vid].append(('trip', start, sim.trip_by_id[key]))
    for vid, start in past['exits']:
        sim.traj['exits'].append((vid, start))
        sim.by_v[vid].append(('exit', start))
    sim.traj['rent'] = {int(k): v for k, v in past['rent'].items()}
    sim.traj['crew'] = {tuple(map(int,k.split('@'))): v for k,v in past['crew'].items()}
    return sim


def load_state(path):
    doc = json.loads(Path(path).read_text())
    actual = doc.pop('sha256')
    if doc['format'] != FORMAT or digest(doc) != actual:
        raise ValueError(f'State integrity failure: {path}')
    meta = doc['meta'].copy()
    meta['state_sha256'] = actual
    return restore(doc), meta['t0'], meta['t_next'], meta


class Unfilled(ValueError):
    """Candidate misses its predeclared cell; no comparison outcome was evaluated."""


def save_state(path, rolling, t0, t_next, meta):
    path = Path(path)
    record = dict(format=FORMAT, instance=instance_record(rolling, t0),
                  trajectory=serialize_trajectory(rolling.traj), meta=dict(meta, t0=t0, t_next=t_next))
    # A new instance reconstructed solely from the document must return the common,
    # independently validated initial schedule. This invocation never runs LNS.
    sim = restore(record)
    sim.policy = 'init'
    # Occupancy after current-slot arrivals but before taking any new decision.
    # Count handovers and previously committed operations via the same independent
    # physical replay that audits the submitted plans.
    initial_occupancy = int(checker.check(sim.inst, sim.traj, t_end=t0 + 1,
                                         info_time=t0)['occ_in'][t0])
    rec = sim.replan(t0, t_next)
    expected_size = meta['size']
    observed = 'positive' if rec['init_F'] > 1e-6 else 'zero'
    if rec['n_veh'] != expected_size or meta.get('shortage') not in (None, observed):
        raise Unfilled(f'n={rec["n_veh"]}, initial_F={rec["init_F"]}')
    if not rec['valid'] or not rec['prefix_check']:
        raise ValueError('Initial schedule failed independent validation')
    record['meta'].update(shortage=observed, initial_F=rec['init_F'],
                          initial_Z=rec['init_obj'], initial_source=rec['init_source'],
                          actual_size=rec['n_veh'], t1=rec['t1'],
                          current_internal_occupancy=initial_occupancy,
                          current_internal_capacity=sim.inst.park_cap['IN'],
                          current_internal_shortfall=max(0,initial_occupancy-sim.inst.park_cap['IN']))
    # restore()/solver will independently recreate this same initial solution.
    record['sha256'] = digest(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(record, f, sort_keys=True, default=scalar, allow_nan=False)
        tmp = Path(f.name)
    tmp.replace(path)
    path.with_suffix('.unfilled.json').unlink(missing_ok=True)
    return dict(record['meta'], state_sha256=record['sha256'])


def fixed_next(sim, t0):
    # A timed one-epoch comparison must not see the instant of the next surprise
    # notice. For its prefix check, use the next regularly scheduled business 09:00.
    day = t0 // SLOTS_PER_DAY + 1
    while not is_business_day(day):
        day += 1
    return min(sim.t_obs, day * SLOTS_PER_DAY + REPLAN_SLOT)


def candidate(size, epoch, shortage, seed):
    daily = size // 2
    stressed = shortage == 'positive'
    cond = 'pk30' if stressed else 'base'
    caps, pin, pout, rent = resources(daily, cond)
    # The middle state follows real EDD commitments over a preceding business day.
    # Delay generating the Tuesday order book until the Monday commitments are fixed.
    warmup_daily = daily if epoch == 'first' else max(1, daily // 2)
    inst = generate(warmup_daily, seed, park_in=pin, park_out=pout, rent_max=rent, caps=caps,
                    init_factor=1 if epoch == 'first' else 0.5)
    inst.hold_cost_day = HOLD_COST_DAY
    inst.meta.update(nominal_daily=daily, warmup_daily=warmup_daily, synthetic_state=True)
    inst.vehicles = [v for v in inst.vehicles if v.arrival is None or v.arrival < SLOTS_PER_DAY]
    sim = Rolling(inst, policy='init', m=1, carry=False, seed=11)
    if epoch == 'first':
        t0 = REPLAN_SLOT
        if stressed:
            for v in inst.vehicles:
                if v.arrival is not None:
                    v.arrival = REPLAN_SLOT
    else:
        t0 = SLOTS_PER_DAY + REPLAN_SLOT
        events = [t for t in sim.replan_times() if t < t0] + [t0]
        for a, b in zip(events, events[1:]):
            sim.replan(a,b)
        prior = len(sim.window_state(t0, sim.window_end(t0)).vehs)
        need = size - prior
        if not 0 < need <= size:
            raise Unfilled(f'prior active count {prior} incompatible with target {size}')
        pool = generate(size, seed + 1_000_000, init_factor=0, days=2)
        possible = [v for v in pool.vehicles if v.arrival // SLOTS_PER_DAY == 1]
        # Sampling by a common predeclared RNG avoids choosing the earliest K
        # arrivals from the sorted order book in the ordinary (non-burst) profile.
        indices = sorted(np.random.default_rng(seed + 2_000_000).choice(size, size=need, replace=False))
        next_id = max(sim.V) + 1
        for j, index in enumerate(indices):
            v = possible[index]
            v.vid = next_id + j
            if stressed:
                v.arrival = t0
            sim.V[v.vid] = v
            inst.vehicles.append(v)
    return sim, t0, fixed_next(sim, t0)


def make(size, epoch, shortage, rep, outdir):
    ident = f'{size}_{epoch}_{shortage}_{rep}'
    path = Path(outdir)/(ident + '.json')
    misses = []
    slot = ((size // 40 * 2 + int(epoch == 'middle')) * 2 + int(shortage == 'positive')) * 5 + rep
    for attempt in range(ATTEMPTS):
        seed = 310000 + slot * ATTEMPTS + attempt
        try:
            sim, t0, t_next = candidate(size, epoch, shortage, seed)
            meta = dict(state_id=ident, size=size, epoch=epoch, shortage=shortage, rep=rep,
                        source_seed=seed, candidate_index=attempt+1, rejected_candidates=misses,
                        profile=('internal_parking_30pct_bunched_0900_arrivals' if shortage=='positive'
                                 else 'base_parking_distributed_arrivals'),
                        history_policy='EDD', duration_business_days=4,
                        known_today=sum(v.arrival is not None and v.arrival//SLOTS_PER_DAY==t0//SLOTS_PER_DAY
                                        for v in sim.inst.vehicles),
                        prior_mode_count=len(sim.traj['modes']), prior_trip_count=len(sim.traj['trips']),
                        prior_exit_count=len(sim.traj['exits']))
            return save_state(path,sim,t0,t_next,meta)
        except (Unfilled, ExecutionGateError) as exc:
            misses.append(dict(source_seed=seed,reason=str(exc)))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.unfilled.json').write_text(json.dumps(dict(state_id=ident,attempts=misses),indent=2))
    raise RuntimeError(f'Cell unfilled after {ATTEMPTS} candidates: {ident}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',type=int,choices=(40,80),required=True)
    parser.add_argument('--epoch',choices=('first','middle'),required=True)
    parser.add_argument('--shortage',choices=('zero','positive'),required=True)
    parser.add_argument('--rep',type=int,choices=range(1,6),required=True)
    parser.add_argument('--outdir',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(make(args.size,args.epoch,args.shortage,args.rep,args.outdir),default=scalar))
