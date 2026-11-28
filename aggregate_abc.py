"""Audit 180 completed 14-day runs, then compare A/B/C on their 60 matched inputs.

python aggregate_abc.py --input downloaded_artifacts --output summary
A positive reduction percentage means a lower cost for the second arm in the pair.
"""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import statistics
import sys
from collections import Counter
from itertools import product

from checker import check, evaluate
from experiment_abc import common_input_digest, source_digests
from instance import SLOT_MIN, SLOTS_PER_DAY, build_modes, generate, is_business_day
from simulate import REPLAN_SLOT
from run_main import HOLD_COST_DAY, resources

BASE = Path(__file__).resolve().parent
DAYS = (10, 20, 30, 40)
CONDITIONS = ('base', 'park', 'staff')
CASES = tuple(product(DAYS, CONDITIONS, range(1, 6)))
ARMS = ('A', 'B', 'C')
PAIRS = ('AB', 'BC', 'AC')
POLICIES = {'A': ('init', 1), 'B': ('lns', 1), 'C': ('lns', 3)}
NAME = re.compile(r'd(\d+)_([a-z]+)_s(\d+)_([A-Z])')
COST_COMPONENTS = ('work_internal','work_outsourced','trips','rent','late_cost','pickup_wait_cost',
                   'hold_cost','residual_work_lb','residual_late_lb')
COUNT_FIELDS = ('calls', 'time_limit', 'incumbent', 'time_limit_with_incumbent',
                'time_limit_without_incumbent', 'accepted')
PUBLISHED = ('runs.csv', 'pairs.csv', 'groups.csv', 'historical_AC.csv',
             'solver_by_arm.csv', 'solver_status.csv', 'replans.csv')


def require(test, message):
    if not test:
        raise ValueError(message)


def finite(value, label):
    require(isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value), f'invalid {label}: {value!r}')
    return value


def near(a, b, label):
    finite(a, label)
    finite(b, label)
    require(math.isclose(a, b, abs_tol=0.00001, rel_tol=1e-12), f'{label}: {a} versus {b}')


def write_csv(dest, rows):
    rows = list(rows)
    with dest.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_baseline(path):
    historical = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            k = int(row['daily']), row['condition'], int(row['input_seed'])
            require(k not in historical, f'duplicate baseline {k}')
            historical[k] = row
    require(set(historical) == set(CASES), 'baseline must contain the 60 prescribed matched inputs')
    return historical


def inventory(folder):
    expected = set(product(CASES, ARMS))
    files = {}
    for path in sorted(folder.rglob('*.json')):
        match = NAME.fullmatch(path.stem)
        if not match:
            continue
        daily, cond, seed, arm = match.groups()
        key = ((int(daily), cond, int(seed)), arm)
        require(key in expected, f'unexpected result {path}')
        require(key not in files, f'duplicate run {key} at {path}, first at {files.get(key)}')
        files[key] = path
    missing = sorted(expected - files.keys())
    require(not missing, f'{len(missing)} missing runs: {missing[:15]}')
    return files


def get_instance(case):
    daily, cond, seed = case
    caps, pin, pout, rent = resources(daily, cond)
    inst = generate(daily, seed, park_in=pin, park_out=pout, rent_max=rent, caps=caps)
    inst.hold_cost_day = HOLD_COST_DAY
    return inst


def vehicle_sha(inst):
    keys = ('vid', 'arrival', 'init_loc', 'tasks', 'deadline', 'approval_at',
            'response_delay', 'fault', 'done')
    rows = [{k: getattr(v, k) for k in keys} for v in inst.vehicles]
    data = json.dumps(rows, sort_keys=True, default=lambda x: x.item()).encode()
    return hashlib.sha256(data).hexdigest()


def replay(inst, record, *, with_trajectory=False):
    cap = POLICIES[record['arm']][1]
    menu = [replace(t, kid=i) for i, t in enumerate(t for t in inst.trip_types if t.q <= cap)]
    require(record['trip_types'] == [asdict(t) for t in menu], 'transport menu differs')
    inst = replace(inst, trip_types=menu)
    raw = record['trajectory']
    vehicles = {v.vid: v for v in inst.vehicles}
    cache = {}
    modes = []
    for vid, offset, label, f, g, start in raw['modes']:
        require(vid in vehicles and 0 <= offset < len(vehicles[vid].tasks), 'invalid vehicle/task offset')
        tasks = tuple(vehicles[vid].tasks[offset:])
        if tasks not in cache:
            catalog = build_modes(list(tasks))
            by_key = {(m.label, m.f, m.g): m for m in catalog}
            require(len(by_key) == len(catalog), f'ambiguous mode catalog for {tasks}')
            cache[tasks] = by_key
        modes.append((vid, offset, cache[tasks][label, f, g], start))
    for vid, kid, start in raw['trips']:
        require(vid in vehicles and 0 <= kid < len(menu), 'invalid trip participant/type')
    require(all(vid in vehicles for vid, _ in raw['exits']), 'unknown vehicle exit')
    traj = dict(modes=modes, trips=raw['trips'], exits=raw['exits'],
                rent={int(k): v for k, v in raw['rent'].items()},
                crew={tuple(map(int, k.split('@'))): v for k, v in raw['crew'].items()})
    ck = check(inst, traj)
    require(ck['ok'] and ck['n_viol'] == 0, f"independent violations: {ck['violations'][:4]}")
    ev = evaluate(inst, traj, ck, inst.horizon)
    total = sum(ev[k] for k in ('econ', 'hold_cost', 'residual_work_lb', 'residual_late_lb'))
    for k in ('econ', 'work', *COST_COMPONENTS):
        near(ev[k], record['eval'][k], f'eval.{k}')
    f_value = int(ck['excess_in_space_min'])
    near(sum(ev[c] for c in COST_COMPONENTS), total, 'cost component balance')
    require(f_value == record['excess_in_space_min'] and f_value % SLOT_MIN == 0, 'F mismatch')
    near(total, record['total_cost'], 'total cost')
    near(ev['trips'], record['transport_cost'], 'transport cost')
    require(ev['status'].get('released', 0) == record['normal_deliveries'], 'normal deliveries mismatch')
    if with_trajectory:
        return f_value, total, ck, traj
    return f_value, total


def run_counts(record):
    by_status = Counter()
    totals = Counter()
    rows = []
    for idx, log in enumerate(record['log'], 1):
        require(log['valid'] is True and log['prefix_check'] is True, 'invalid replan or prefix')
        calls = log['repair_calls']
        counts = Counter()
        for a in calls:
            limited, incumbent, accepted = (a[k] for k in ('time_limit', 'has_incumbent', 'accepted'))
            require(all(type(v) is bool for v in (limited, incumbent, accepted)), 'invalid repair flags')
            require(not accepted or incumbent, 'accepted candidate without an incumbent')
            require(0 < finite(a['limit_s'], 'repair time budget') <= 4.0, 'invalid repair time budget')
            require(finite(a['elapsed_s'], 'repair elapsed') >= 0, 'negative runtime')
            st = str(a['status'])
            require(bool(st), 'empty repair status')
            require(limited == ('time limit' in st.lower()), 'HiGHS status disagrees with time limit flag')
            require(a['stage'] in (1, 2), 'invalid repair stage')
            by_status[st] += 1
            counts.update(calls=1, time_limit=int(limited), incumbent=int(incumbent),
                          time_limit_with_incumbent=int(limited and incumbent),
                          time_limit_without_incumbent=int(limited and not incumbent),
                          accepted=int(accepted))
        # An attempted iteration can stop before HiGHS if less than 0.5s remains, once per stage.
        require(len(calls) <= log.get('lns_iter', 0) <= len(calls)+2, 'invalid attempted LNS count')
        require(counts['accepted'] == log.get('lns_acc', 0), 'repair acceptance count mismatch')
        require(record['arm'] != 'A' or not calls, 'A used LNS repairs')
        elapsed = finite(log['total_s'], 'replanning time')
        require(elapsed >= 0, 'negative replanning time')
        rows.append(dict(replan=idx, t0=log['t0'], time_s=elapsed, prefix_ok=True,
                         **{k: counts[k] for k in COUNT_FIELDS}))
        totals.update(counts)
    require(rows and len(rows) == record['replans'] == record['replans_valid'], 'replan count mismatch')
    require(all(totals[k] == record['solver_counts'][k] for k in COUNT_FIELDS), 'solver count mismatch')
    return totals, rows, by_status


def money_order(a, b):
    # Identical schedules may differ only by floating summation far below one won.
    if math.isclose(a, b, abs_tol=0.00001, rel_tol=0):
        return 0
    return 1 if b < a else -1


def compare(f1, z1, f2, z2):
    require(z1 > 0, 'percentage requires a positive first-arm baseline cost')
    f_score = (f1 > f2) - (f1 < f2)
    z_score = money_order(z1, z2)
    return dict(F_first=f1, F_second=f2, Z_first=z1, Z_second=z2,
                F_reduction=f1-f2, Z_reduction=z1-z2, F_order=f_score, Z_order=z_score,
                lex_order=f_score or z_score, cost_reduction_pct=100*(z1-z2)/z1)


def summarize(rows):
    n = len(rows)
    sumf = sum(r['F_first'] for r in rows)
    sumz = sum(r['Z_first'] for r in rows)
    rates = [r['cost_reduction_pct'] for r in rows]
    return dict(n=n,
        F_improved=sum(r['F_order']==1 for r in rows), F_tied=sum(r['F_order']==0 for r in rows),
        F_worse=sum(r['F_order']==-1 for r in rows),
        first_positive_F=sum(r['F_first']>0 for r in rows), second_positive_F=sum(r['F_second']>0 for r in rows),
        F_tied_Z_improved=sum(r['F_order']==0 and r['Z_order']==1 for r in rows),
        both_improved=sum(r['F_order']==1 and r['Z_order']==1 for r in rows),
        F_improved_Z_worse=sum(r['F_order']==1 and r['Z_order']==-1 for r in rows),
        lex_improved=sum(r['lex_order']==1 for r in rows), lex_tied=sum(r['lex_order']==0 for r in rows),
        cost_improved=sum(r['Z_order']==1 for r in rows), cost_tied=sum(r['Z_order']==0 for r in rows),
        mean_F_first=sumf/n, mean_F_second=statistics.mean(r['F_second'] for r in rows),
        mean_F_reduction_pct=(100*sum(r['F_reduction'] for r in rows)/sumf if sumf else None),
        mean_Z_first=sumz/n, mean_Z_second=statistics.mean(r['Z_second'] for r in rows),
        mean_Z_reduction_pct=100*sum(r['Z_reduction'] for r in rows)/sumz,
        median_cost_reduction_pct=statistics.median(rates),
        min_cost_reduction_pct=min(rates), max_cost_reduction_pct=max(rates))


def audit(folder, output, baseline):
    historical = load_baseline(baseline)
    files = inventory(folder)
    result_rows, pairs, history, replan_rows = [], [], [], []
    statuses = Counter()
    version_set = set()
    git_refs = set()
    expected_sources = source_digests()
    for key in CASES:
        meta = dict(zip(('daily','condition','input_seed'),key))
        reference = historical[key]
        instance = get_instance(key)
        archive_sha = vehicle_sha(instance)
        require(archive_sha == reference['vehicle_input_sha256'], f'archived input differs: {key}')
        exogenous_sha = common_input_digest(instance, archive_sha)
        scheduled = {d*SLOTS_PER_DAY+REPLAN_SLOT for d in range(14) if is_business_day(d)}
        scheduled.update(v.fault[k] for v in instance.vehicles if v.fault
                         for k in ('notice','decision') if v.fault[k]<instance.horizon)
        measures = {}
        input_hashes = set()
        for arm in ARMS:
            path = files[key,arm]
            try:
                raw = path.read_bytes()
                d = json.loads(raw)
                require(d['name']==path.stem and d['schema_version']==1, 'record name or schema differs')
                require(d['source_sha256']==expected_sources, 'source content hashes differ from audit checkout')
                git_refs.add(d.get('git_commit') or d.get('git_sha'))
                require(d['solver_threads']==1 and d['stage1_limit']==40, 'solver configuration differs')
                require(d['hold_cost_day']==HOLD_COST_DAY, 'holding cost differs')
                require([item['t0'] for item in d['log']]==sorted(scheduled), 'incomplete or reordered replan sequence')
                require((d['daily'],d['cond'],d['seed']) == key and d['arm']==arm, 'case/arm mismatch')
                require(d['status']=='complete' and d['checker_ok'] is True and d['n_viol']==0,
                        f"unsuccessful run; status={d['status']}")
                require((d['policy'],d['q_max']) == POLICIES[arm], 'policy mismatch')
                require((d['obs_days'],d['m'],d['budget'],d['repair_limit'],d['search_seed'])==(14,1,120,4,11),
                        'protocol mismatch')
                require((d['caps'],d['park_in'],d['park_out'],d['rent_max']) ==
                        (instance.caps, instance.park_cap['IN'], instance.park_cap['OUT'], instance.rent_max),
                        'resources mismatch')
                require(d['vehicle_input_sha256']==archive_sha, 'vehicle hash mismatch')
                require(d['input_sha256']==exogenous_sha, 'full exogenous input digest mismatch')
                input_hashes.add(d['input_sha256'])
                versions = tuple(d['versions'][k] for k in ('python','numpy','scipy','highspy'))
                require(all(versions), 'missing runtime version')
                version_set.add(versions)
                f_value, total = replay(instance, d)
                counts, logs, counts_by_status = run_counts(d)
                for status, count in counts_by_status.items():
                    statuses[arm,status] += count
                replan_rows.extend(dict(**meta, arm=arm, **r) for r in logs)
                wall = finite(d['wall_s'], 'wall time')
                require(wall > 0, 'nonpositive wall time')
                row = dict(**meta, arm=arm, F=f_value, Z=total, transport=d['transport_cost'],
                           normal_deliveries=d['normal_deliveries'], independently_feasible=True,
                           replans=len(logs), wall_s=wall,
                           max_replan_s=max(r['time_s'] for r in logs),
                           input_sha256=d['input_sha256'], vehicle_input_sha256=archive_sha,
                           result_sha256=hashlib.sha256(raw).hexdigest(),
                           **{k:d['eval'][k] for k in COST_COMPONENTS},
                           **{k:counts[k] for k in COUNT_FIELDS})
                result_rows.append(row)
                measures[arm] = row
            except (ValueError, KeyError, IndexError, TypeError) as ex:
                raise ValueError(f'{path}: {ex}') from ex
        require(len(input_hashes)==1, f'exogenous inputs differ across policies: {key}')
        for ab in PAIRS:
            a,b = (measures[arm] for arm in ab)
            comp = compare(a['F'], a['Z'], b['F'], b['Z'])
            pairs.append(dict(**meta, pair=ab, **comp, transport_first=a['transport'],
                       transport_second=b['transport'], transport_reduction=a['transport']-b['transport'],
                       normal_deliveries_first=a['normal_deliveries'], normal_deliveries_second=b['normal_deliveries'],
                       **{f'{k}_reduction':a[k]-b[k] for k in COST_COMPONENTS if k!='trips'}))
            if ab=='AC':
                old=compare(int(reference['base_F']),float(reference['base_corrected']),
                            int(reference['lns_F']),float(reference['lns_corrected']))
                h = dict(meta)
                for label,values in [('archived',old),('rerun',comp)]:
                    for k in ('F_first','F_second','Z_first','Z_second','F_order','Z_order','lex_order','cost_reduction_pct'):
                        h[f'{label}_{k}']=values[k]
                history.append(dict(**h, cost_order_changed=old['Z_order']!=comp['Z_order'],
                                    lex_order_changed=old['lex_order']!=comp['lex_order'],
                                    F_order_changed=old['F_order']!=comp['F_order']))
    require(len(version_set)==1, 'runtime dependency versions differ across study')
    require(len(git_refs)==1, 'worker git commit differs across runs')
    commit=next(iter(git_refs))
    if os.environ.get('GITHUB_SHA'):
        require(commit==os.environ['GITHUB_SHA'], 'worker git commit differs from checked-out workflow SHA')
    group_rows = []
    for ab in PAIRS:
        for cond in ('all',*CONDITIONS):
            for daily in ('all',*DAYS):
                part=[r for r in pairs if r['pair']==ab and (cond=='all' or r['condition']==cond)
                      and (daily=='all' or r['daily']==daily)]
                group_rows.append(dict(pair=ab,condition=cond,daily=daily,**summarize(part)))
    diag=[]
    for arm in ARMS:
        rows=[r for r in result_rows if r['arm']==arm]
        times=[r['wall_s'] for r in rows]
        diag.append(dict(arm=arm,runs=len(rows),wall_min_s=min(times),wall_median_s=statistics.median(times),
                         wall_mean_s=statistics.mean(times),wall_max_s=max(times),wall_sum_s=sum(times),
                         replans=sum(r['replans'] for r in rows),**{k:sum(r[k] for r in rows) for k in COUNT_FIELDS}))
    write_csv(output/'runs.csv', result_rows)
    write_csv(output/'pairs.csv', pairs)
    write_csv(output/'groups.csv', group_rows)
    write_csv(output/'historical_AC.csv', history)
    write_csv(output/'solver_by_arm.csv', diag)
    if not statuses:
        statuses['all','no_calls'] = 0
    write_csv(output/'solver_status.csv', (dict(arm=k[0],status=k[1],calls=v) for k,v in sorted(statuses.items())))
    write_csv(output/'replans.csv', replan_rows)
    return dict(ok=True,runs=len(result_rows),inputs=len(CASES),matched_comparisons=len(pairs),
                independently_replayed=len(result_rows),versions=dict(zip(('python','numpy','scipy','highspy'),next(iter(version_set)))),
                source_sha256=expected_sources, worker_git_commit=commit,
                baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
                F_order_positive='second arm has smaller excess; exact integer comparison',
                Z_order_positive='second arm has lower cost; numerical equality tolerance 0.00001 won',
                files={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in PUBLISHED})


def main():
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=BASE/'baseline_abc.csv')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.output) as stage:
            stage=Path(stage)
            report = audit(args.input, stage, args.baseline)
            for name in PUBLISHED:
                (stage/name).replace(args.output/name)
    except (ValueError, KeyError, IndexError, TypeError, OSError) as ex:
        # Never leave earlier publication tables in a directory whose latest audit failed.
        for name in PUBLISHED:
            (args.output/name).unlink(missing_ok=True)
        report = dict(ok=False,error=str(ex))
    audit_file=args.output/'audit.json'
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=args.output,delete=False) as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
        f.write('\n')
    Path(f.name).replace(audit_file)
    if not report['ok']:
        print(report['error'],file=sys.stderr)
        return 1
    print(f"Verified {report['runs']} runs on {report['inputs']} inputs. {args.output}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
