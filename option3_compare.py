"""Compare two solvers on one frozen planning epoch, including model construction in the clock.

A parent watchdog keeps the last independently checked on-time plan. No partial
neighbourhood bound is used as a bound on the full problem. Small exact runs
have separate proof-oriented stage limits and are not time-matched comparisons.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from time import monotonic
import traceback

import highspy
import numpy as np

import checker
from instance import SLOT_MIN
from model import WindowModel
from option3_states import load_state


def plan_record(plan):
    return {
        'modes': sorted(plan['modes']), 'trips': sorted(plan['trips']),
        'exits': sorted(plan['exits']), 'rent': sorted(plan['rent'].items()),
        'crew': [[int(k), int(s), dict(sorted(crew.items()))]
                 for (k, s), crew in sorted(plan['crew'].items())],
    }


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def model_digest(model, rolling):
    """Include sparse coordinates, candidate identities, committed rentals and objective."""
    h = hashlib.sha256()
    lo = rental_bounds(model, rolling)
    for a in (model.A.shape, model.A.indptr, model.A.indices, model.A.data, lo,
              model.hi, model.rlo, model.rhi, model.cost, model.integ, model.Fw,
              model.xv, model.xb, model.xs, model.zv, model.zk, model.zs,
              model.ev, model.es, [v['vid'] for v in model.W.vehs]):
        v = np.ascontiguousarray(a)
        h.update(str((v.shape, v.dtype.str)).encode())
        h.update(memoryview(v).cast('B'))
    return h.hexdigest()


def rental_bounds(model, rolling):
    lo = model.lo.copy()
    for i, day in enumerate(model.days):
        lo[model.u0 + i] = rolling.traj['rent'].get(int(day), 0)
    return lo


def better(f, z, old_f, old_z):
    return f < old_f - 1e-6 or (abs(f - old_f) <= 1e-6 and z < old_z - 1e-6)


class Checkpoints:
    def __init__(self, rolling, start, budget, send):
        self.rolling = rolling
        self.start = start
        self.deadline = start + budget
        self.send = send
        self.record = dict(valid=False, F_lower_bound=0.0, Z_lower_bound=None,
                           Z_bound_F_cap=None, stages=[], F_proven=False, Z_proven=False)
        self.best = None

    def publish(self):
        elapsed = monotonic() - self.start
        if self.start + elapsed <= self.deadline:
            self.send(('progress', elapsed, self.record))

    def accept(self, model, sol, checked, plan):
        if not checked['ok']:
            return False
        f = model.F(sol)
        z = model.Z(sol)
        independent_f = float(SLOT_MIN * np.maximum(
            checked['occ_in'][model.t0:model.t1] - model.W.inst.park_cap['IN'], 0).sum())
        if abs(f - independent_f) > .05:
            raise ValueError(f'Five-minute parking replay disagrees: model={f}, replay={independent_f}')
        r = self.record
        if r['valid'] and not better(f, z, r['F'], r['Z']):
            return False
        encoded = plan_record(plan)
        if not r['valid']:
            r.update(initial_F=f, initial_Z=z,
                     initial_plan_sha256=hashlib.sha256(packed(encoded)).hexdigest(),
                     model_sha256=model_digest(model, self.rolling),
                     n_veh=len(model.W.vehs), ncol=model.ncol, nrow=model.nrow)
        if monotonic() >= self.deadline:
            return False
        self.best = sol.copy()
        r.update(valid=True, F=f, Z=z, F_proven=(f < 1e-6),
                 final_plan=encoded, independently_replayed_F=independent_f,
                 incumbent_s=monotonic() - self.start)
        self.publish()
        return True


def full_solution(rolling, t0, cp, exact_limit):
    """Use exactly the construct/defer seed menu used in Rolling.replan (without carry)."""
    t1 = rolling.window_end(t0)
    window = rolling.window_state(t0, t1)
    model = WindowModel(window, m=rolling.m, elastic=True)
    model.to_highs(threads=1)
    lo = rental_bounds(model, rolling)
    plans = [rolling.construct(window, model), dict(modes=[], trips=[], exits=[], crew={},
             rent={int(d): rolling.traj['rent'].get(int(d), 0) for d in model.days})]
    candidates = [rolling.feasible_vector(model, plan, lo) for plan in plans]
    candidates = [x for x in candidates if x is not None]
    candidates.sort(key=lambda x: (round(model.F(x), 6), model.Z(x)))
    for seed in candidates:
        check, plan = rolling.plan_check(model, seed, t0, t1)
        if cp.accept(model, seed, check, plan):
            break
    if cp.best is None:
        raise ValueError('No independently checked common initial plan')
    full_stages(rolling, t0, t1, model, lo, cp, exact_limit)


def full_stages(rolling, t0, t1, model, lo, cp, exact_limit=None):
    """Optimize both objectives from an already checked seed in the same timed window."""
    for stage in (1, 2):
        fcap = cp.record['F'] if stage == 2 else None
        if stage == 1 and cp.record['F'] <= 1e-6:
            cp.record['stages'].append(dict(stage=1, status='F=0 attains nonnegative lower bound'))
            cp.publish()
            continue
        # Like the LNS, the time-matched direct solve reserves time to decode
        # and validate, and gives its first objective up to 40s from the clock start.
        if exact_limit is None:
            stop = min(cp.start + rolling.stage1_limit, cp.deadline - 6) if stage == 1 else cp.deadline - 6
        else:
            stop = min(cp.deadline - 6, monotonic() + exact_limit)
        model.set_stage(stage, fcap)
        left = stop - monotonic()
        if left <= .05:
            continue
        result = model.solve(time_limit=left, start=cp.best, lo=lo, hi=model.hi)
        bound = result['bound']
        bound = float(bound) if math.isfinite(bound) and abs(bound) < 1e25 else None
        cp.record['stages'].append(dict(stage=stage, status=result['status'],
                                     solve_s=result['time'], objective=result['obj'],
                                     bound=bound, F_cap=fcap))
        if result['x'] is not None:
            sol = model.normalize(result['x'])
            iv = sol[np.asarray(model.integ, dtype=bool)]
            if (model.max_violation(sol) > 1e-5 or np.any(sol < lo - 1e-5)
                    or np.max(abs(iv - np.rint(iv)), initial=0) > 1e-5
                    or (fcap is not None and model.F(sol) > fcap + .05)):
                raise ValueError('Full MILP candidate fails matrix or lexicographic cap')
            check, plan = rolling.plan_check(model, sol, t0, t1)
            if not check['ok']:
                raise ValueError(f'Full MILP candidate fails replay: {check["violations"][:2]}')
            cp.accept(model, sol, check, plan)
        if stage == 1 and bound is not None:
            cp.record['F_lower_bound'] = max(bound, 0.)
        if stage == 2:
            cp.record.update(Z_bound_F_cap=fcap, Z_lower_bound=bound)
        r = cp.record
        if r['F_lower_bound'] > r['F'] + .05:
            raise ValueError('Reported full-model bound exceeds feasible F')
        r['F_proven'] = abs(r['F_lower_bound'] - r['F']) < .05
        if stage == 2 and bound is not None and r['F'] <= fcap + .05:
            if bound > r['Z'] + .01:
                raise ValueError('Reported conditional bound exceeds feasible Z at same cap')
            r['Z_proven'] = (result['status'] == 'Optimal' and r['F_proven'] and abs(fcap - r['F']) < .05
                             and abs(bound - r['Z']) <= .01)
        cp.publish()


def worker(pipe, state, method, budget, exact_limit):
    try:
        rolling, t0, tn, meta = load_state(state)
        if rolling.carry or rolling.m != 1 or rolling.rule != 'edd':
            raise ValueError('Unexpected common seed, parking block or carry policy')
        rolling.policy = 'lns'
        rolling.budget = budget
        start = monotonic()
        pipe.send(('start', start, meta))
        cp = Checkpoints(rolling, start, budget, pipe.send)
        if method in ('full', 'exact'):
            full_solution(rolling, t0, cp, exact_limit if method == 'exact' else None)
        else:
            # Native LNS validates the seed and each prospective improvement here.
            original_check = rolling.plan_check
            def observed_check(model, sol, t, end):
                checked, plan = original_check(model, sol, t, end)
                cp.accept(model, sol, checked, plan)
                return checked, plan
            rolling.plan_check = observed_check
            rec = rolling.replan(t0, tn)
            if not rec['valid'] or not rec['prefix_check']:
                raise ValueError('LNS returned an invalid plan')
            cp.record.update(stages=[dict(stage=1, F=rec.get('stage1_F')),
                 dict(stage=2, accepted=rec['lns_acc'], iterations=rec['lns_iter'])])
        pipe.send(('done', monotonic() - start, cp.record))
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


def audit_returned_plan(state, result):
    """Reconstruct the captured decision schedule after timing, without any new search."""
    rolling, t0, t_next, meta = load_state(state)
    if meta['state_sha256'] != result['state_sha256']:
        raise ValueError('Audit input does not match the recorded state')
    t1 = rolling.window_end(t0)
    model = WindowModel(rolling.window_state(t0, t1), m=rolling.m, elastic=True)
    plan = dict(result['final_plan'])
    plan['rent'] = dict(plan['rent'])
    plan['crew'] = {(k, s): crew for k, s, crew in plan['crew']}
    sol = rolling.feasible_vector(model, plan, rental_bounds(model, rolling))
    if sol is None:
        raise ValueError('Saved schedule cannot be reconstructed as a feasible vector')
    full, decoded = rolling.plan_check(model, sol, t0, t1)
    prefix = checker.check(rolling.inst, rolling.compose(model, decoded, upto=t_next),
                           t_end=t_next, include=rolling.known_ids(t0), info_time=t0)
    f = float(SLOT_MIN * np.maximum(full['occ_in'][t0:t1] - rolling.inst.park_cap['IN'], 0).sum())
    z = model.Z(sol)
    return dict(window_valid=bool(full['ok']), prefix_valid=bool(prefix['ok']),
                violations=(full['violations'] + prefix['violations'])[:8],
                reconstructed_F=f, reconstructed_Z=z, F_matches=abs(result['F']-f) <= .05,
                Z_matches=abs(result['Z']-z) <= .01)


def compare(state, method, budget, exact_limit):
    # The state is restored before timing; window/model assembly, presolve, search,
    # validation and incumbent capture are timed for both methods.
    if method == 'exact':
        budget = 2 * exact_limit + 60
    context = mp.get_context('fork')
    recv, send = context.Pipe(duplex=False)
    process = context.Process(target=worker, args=(send, state, method, budget, exact_limit))
    process.start()
    send.close()
    best = None
    try:
        if not recv.poll(300):
            raise RuntimeError('Could not restore frozen state within five minutes')
        event = recv.recv()
        if event[0] == 'error':
            raise RuntimeError(event[1])
        _, start, meta = event
        elapsed = budget
        cutoff = True
        while True:
            left = start + budget - monotonic()
            if not recv.poll(max(0., left)):
                break
            ev = recv.recv()
            if ev[0] == 'error':
                raise RuntimeError(ev[1])
            kind, stamp, rec = ev
            if stamp > budget:
                break
            if rec['valid']:
                best = rec
            if kind == 'done':
                elapsed, cutoff = stamp, False
                break
        if best is None:
            raise RuntimeError('No independently checked plan was available by deadline')
    finally:
        if process.is_alive():
            process.terminate()
        process.join()
        recv.close()
    if abs(best['initial_F'] - meta['initial_F']) > .05 or abs(best['initial_Z'] - meta['initial_Z']) > .01:
        raise ValueError('Restored initial objectives disagree with the frozen state')
    result = dict(**best, method=method, meta=meta, state_id=meta['state_id'],
                  state_sha256=meta['state_sha256'],
                  raw_file_sha256=hashlib.sha256(Path(state).read_bytes()).hexdigest(),
                  solver_version=highspy.Highs().version(), budget_s=budget, elapsed_s=elapsed,
                  cutoff=cutoff, exact_stage_limit_s=exact_limit if method == 'exact' else None)
    audit = audit_returned_plan(state, result)
    result['postrun_audit'] = audit
    result['valid'] = all(audit[k] for k in ('window_valid', 'prefix_valid', 'F_matches', 'Z_matches'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=('lns', 'full', 'exact'), required=True)
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--budget', type=float, default=120.)
    p.add_argument('--exact-stage-limit', type=float, default=1800.)
    args = p.parse_args()
    if args.budget <= 0 or args.exact_stage_limit <= 0:
        p.error('Budgets must be positive')
    result = compare(args.state, args.method, args.budget, args.exact_stage_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_bytes(packed(result))
    tmp.replace(args.output)
    print(f"{result['state_id']} {args.method} F={result['F']:.3f} Z={result['Z']:.2f} "
          f"in {result['elapsed_s']:.2f}s (cutoff={result['cutoff']})", flush=True)


if __name__ == '__main__':
    main()
