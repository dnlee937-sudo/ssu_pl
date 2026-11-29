"""A full MILP, LNS and pre-specified selector on each policy's own 14-day trajectory."""
import hashlib
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import checker
from experiment_abc import OBS_DAYS, REPAIR_SECONDS, run_model, setup
from instance import SLOTS_PER_DAY
from option3_compare import Checkpoints, full_stages
from run_main import BUDGET, LNS_SEED
from simulate import ExecutionGateError, Rolling

ARMS = ('full', 'lns', 'switch')


def select(arm, active_n, initial_f, first):
    if arm not in ARMS:
        raise ValueError(f'Unknown solver arm: {arm}')
    if arm != 'switch':
        return arm
    if initial_f > 1e-5 and (first or active_n >= 60):
        return 'lns'
    return 'full'


class SwitchingRolling(Rolling):
    """Send only checked commitments to the persistent parent, even if a solver overruns."""

    def _send_checkpoint(self, record, trajectory, kind):
        # The payload is the delta relative to the start of this (forked) epoch.
        delta = {k: trajectory[k][n:] for k, n in self._initial_lengths.items()}
        delta['crew'] = {(k, s): trajectory['crew'][(k, s)] for _, k, s in delta['trips']
                         if (k, s) in trajectory['crew']}
        delta['rent'] = {d: n for d, n in trajectory['rent'].items()
                         if n != self._previous_rent.get(d, 0)}
        elapsed = time.monotonic() - self._epoch_start
        if elapsed <= self._epoch_budget:
            record = dict(record, total_s=elapsed)
            self._pipe.send((kind, record, delta, self.rng.bit_generator.state))

    def choose_epoch_solver(self, model, seed, lower, rec, t_next):
        first = not self.log
        method = select(self.policy, rec['n_veh'], rec['init_F'], first)
        rec.update(selected_solver=method.upper(), first=first,
                   outside_training_size=not 40 <= rec['n_veh'] <= 80)
        self.publish_search_checkpoint(model, seed, rec, t_next, {}, initial=True)
        if method == 'lns':
            return method, seed

        # Both arms already used the same common seed, model and elapsed clock above.
        def publish_full(message):
            # full_stages reports both newly accepted plans and bound-only progress.
            if (cp.record['F'], cp.record['Z']) != self._last_checkpoint_values:
                extra = dict(full_stages=list(cp.record['stages']),
                             full_F_proven=cp.record['F_proven'], full_Z_proven=cp.record['Z_proven'])
                self.publish_search_checkpoint(model, cp.best, rec, t_next, extra)

        cp = Checkpoints(self, self._epoch_start, self._epoch_budget, publish_full)
        cp.best = seed
        cp.record.update(valid=True, F=rec['init_F'], Z=rec['init_obj'],
                         F_proven=rec['init_F'] < 1e-6)
        full_stages(self, rec['t0'], rec['t1'], model, lower, cp)
        rec['full_stages'] = cp.record['stages']
        rec['full_F_proven'] = cp.record['F_proven']
        rec['full_Z_proven'] = cp.record['Z_proven']
        return method, cp.best

    def publish_search_checkpoint(self, model, solution, rec, t_next, details, initial=False):
        # Only the initial seed or a strict, window-checked improvement reaches this hook.
        # A prefix is checked separately because further decisions after t_next are dropped.
        plan = model.decode(solution)
        prefix = self.compose(model, plan, upto=t_next)
        checked = checker.check(self.inst, prefix, t_end=t_next, include=self.known_ids(rec['t0']),
                                info_time=rec['t0'])
        if not checked['ok']:
            if initial:
                raise ExecutionGateError(f'Initial prefix invalid at {rec["t0"]}: {checked["violations"][:3]}')
            return
        f, z = model.F(solution), model.Z(solution)
        candidate = dict(rec, final_F=f, final_obj=z, final_parts=model.cost_parts(solution),
                         lns_iter=0, lns_acc=0, op_use={}, op_acc={}, history=[],
                         valid=True, prefix_check=True)
        candidate.update(details)
        self._last_checkpoint_values = (f, z)
        self._send_checkpoint(candidate, prefix, 'seed' if initial else 'improved')

    def _child(self, pipe, start, t0, t_next):
        self._pipe, self._epoch_start, self._epoch_budget = pipe, start, self.budget
        self._initial_lengths = {k: len(self.traj[k]) for k in ('modes', 'trips', 'exits')}
        self._previous_rent = dict(self.traj['rent'])
        try:
            # Native LNS uses its normal internal clock; subtract process startup here.
            self.budget = max(0., self._epoch_budget - (time.monotonic() - start))
            rec = super().replan(t0, t_next)
            self._send_checkpoint(rec, self.traj, 'final')
        except BaseException:
            pipe.send(('error', traceback.format_exc()))
        finally:
            pipe.close()

    def replan(self, t0, t_next):
        # A hard parent cutoff also covers non-interruptible solver presolve/cleanup.
        # The solver only sees the current window; t_next truncates irrevocable actions.
        ctx = mp.get_context('fork')
        recv, send = ctx.Pipe(duplex=False)
        start = time.monotonic()
        proc = ctx.Process(target=self._child, args=(send, start, t0, t_next))
        proc.start()
        send.close()
        checkpoint = None
        try:
            while True:
                left = start + self.budget - time.monotonic()
                if left <= 0 or not recv.poll(left):
                    break
                try:
                    msg = recv.recv()
                except EOFError:
                    break
                if msg[0] == 'error':
                    raise RuntimeError(msg[1])
                # A solution and its independently checked commitments must reach the
                # parent before the deadline. Transfer overhead is included in the clock.
                elapsed = time.monotonic() - start
                if elapsed > self.budget:
                    break
                checkpoint = (msg[0], dict(msg[1], total_s=elapsed), msg[2], msg[3])
                if msg[0] == 'final':
                    break
            if checkpoint is None:
                raise ExecutionGateError(f'No independently checked prefix by the {self.budget}s deadline at {t0}')
        finally:
            if proc.is_alive():
                proc.terminate()
            proc.join()
            recv.close()
        kind, rec, delta, rng_state = checkpoint
        rec['deadline_fallback'] = kind != 'final'
        rec['checkpoint_kind'] = kind
        rec['incumbent_ready_s'] = rec['total_s']
        # A fallback is returned by the watchdog at the budget, not when first found.
        if rec['deadline_fallback']:
            rec['total_s'] = self.budget
        for item in delta['modes']:
            vid, off, mode, at = item
            self.by_v[vid].append(('mode', at, off, mode))
        for vid, trip_id, at in delta['trips']:
            self.by_v[vid].append(('trip', at, self.trip_by_id[trip_id]))
        for vid, at in delta['exits']:
            self.by_v[vid].append(('exit', at))
        for key in ('modes', 'trips', 'exits'):
            self.traj[key].extend(delta[key])
        self.traj['rent'].update(delta['rent'])
        self.traj['crew'].update(delta['crew'])
        self.rng.bit_generator.state = rng_state
        self.log.append(rec)
        return rec


def run(case, arm, *, obs_days=OBS_DAYS, budget=BUDGET):
    if arm not in ARMS or not (0 < budget <= 120) or not 0 < obs_days <= OBS_DAYS:
        raise ValueError('Invalid experiment policy, budget or observation length')
    daily, condition, seed = case
    inst = setup(daily, condition, seed, 'C')  # identical trip menu for all arms
    model = SwitchingRolling(inst, policy=arm, budget=budget, carry=False,
                            seed=LNS_SEED, m=1, t_obs=obs_days*SLOTS_PER_DAY,
                            repair_limit=REPAIR_SECONDS, record_repairs=True)
    record = run_model(model, daily, condition, seed, arm, obs_days, budget)
    for filename in ('option3_compare.py', 'sw_engine.py'):
        src = Path(__file__).with_name(filename)
        record['source_sha256'][filename] = hashlib.sha256(src.read_bytes()).hexdigest()
    record['selection_log'] = [
        dict(t0=r['t0'], selected_solver=r['selected_solver'], elapsed_s=r['total_s'],
             initial_F=r['init_F'], active_n=r['n_veh'], first=r['first'],
             outside_training_size=r['outside_training_size'], deadline_fallback=r['deadline_fallback'],
             independently_feasible=bool(r['valid'] and r['prefix_check'])) for r in model.log
    ]
    return record
