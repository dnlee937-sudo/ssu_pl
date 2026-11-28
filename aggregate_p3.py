"""Audit and summarise Plan 3: python aggregate_p3.py --input downloaded --output tables [--smoke]

ops_*    every 14-day schedule is replayed by the independent checker before A/B/C are paired.
state_*  both methods must have started from the same state digest and the same validated start.
A positive order / reduction means the second arm (or LNS in the state comparison) is better.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
from collections import Counter

import aggregate_abc as agg
from aggregate_abc import COST_COMPONENTS, COUNT_FIELDS, compare, require, summarize, write_csv
from experiment_p3 import (ARMS, METHODS, OPS_CONDS, OPS_DAILY, ops_cases, source_digests, state_cases)
from run_main import BUDGET

PAIRS = ('AB', 'BC', 'AC')


def load(folder):
    recs = {}
    for path in sorted(folder.rglob('*.json')):
        if path.name == 'audit.json':
            continue
        d = json.loads(path.read_text())
        require(d['name'] == path.stem and d['name'] not in recs, f'duplicate or misnamed record {path}')
        recs[d['name']] = (d, hashlib.sha256(path.read_bytes()).hexdigest())
    return recs


def common_checks(d, sources, smoke):
    require(d['status'] == 'complete', f"{d['name']}: status {d['status']} {d.get('error', '')}")
    require(d['source_sha256'] == sources, f"{d['name']}: source differs from audit checkout")
    require(d['solver_threads'] == 1 and d['search_seed'] == 11, f"{d['name']}: solver protocol differs")
    require(smoke or d['budget'] == BUDGET, f"{d['name']}: replanning budget differs")


def audit_ops(recs, sources, smoke):
    runs, pairs, replans, statuses = [], [], [], Counter()
    for key in ops_cases():
        meta = dict(zip(('daily', 'condition', 'input_seed'), key))
        inst = agg.get_instance(key)
        row = {}
        digests = set()
        for arm in ARMS:
            d, sha = recs['d{}_{}_s{}_{}'.format(*key, arm)]
            common_checks(d, sources, smoke)
            require(d['kind'] == 'ops' and (d['policy'], d['q_max']) == agg.POLICIES[arm], f"{d['name']}: policy")
            require(smoke or d['obs_days'] == 14, f"{d['name']}: observation window")
            require(d['checker_ok'] is True and d['n_viol'] == 0, f"{d['name']}: checker")
            require(d['vehicle_input_sha256'] == agg.vehicle_sha(inst), f"{d['name']}: vehicle input")
            digests.add(d['input_sha256'])
            if smoke:                       # a shortened window cannot be replayed against the full horizon
                f_value, total = int(d['excess_in_space_min']), d['total_cost']
            else:
                f_value, total = agg.replay(inst, d)
            counts, logs, by_status = agg.run_counts(d)
            for st, n in by_status.items():
                statuses[arm, st] += n
            replans.extend(dict(**meta, arm=arm, **r) for r in logs)
            row[arm] = dict(**meta, arm=arm, F=f_value, Z=total, transport=d['transport_cost'],
                            normal_deliveries=d['normal_deliveries'], replans=len(logs), wall_s=d['wall_s'],
                            max_replan_s=max(r['time_s'] for r in logs), result_sha256=sha,
                            **{k: d['eval'][k] for k in COST_COMPONENTS}, **{k: counts[k] for k in COUNT_FIELDS})
            runs.append(row[arm])
        require(len(digests) == 1, f'exogenous inputs differ across policies: {key}')
        for ab in PAIRS:
            a, b = row[ab[0]], row[ab[1]]
            pairs.append(dict(**meta, pair=ab, **compare(a['F'], a['Z'], b['F'], b['Z']),
                              transport_reduction=a['transport'] - b['transport'],
                              deliveries_first=a['normal_deliveries'], deliveries_second=b['normal_deliveries']))
    groups = []
    for ab in PAIRS:
        for cond in ('all', *OPS_CONDS):
            for daily in ('all', *OPS_DAILY):
                part = [r for r in pairs if r['pair'] == ab and cond in ('all', r['condition'])
                        and daily in ('all', r['daily'])]
                groups.append(dict(pair=ab, condition=cond, daily=daily, **summarize(part)))
    # policy ranking per parking/staff level: how often each arm is lexicographically best
    rank = []
    for cond in OPS_CONDS:
        best = Counter()
        cases = [k for k in ops_cases() if k[1] == cond]
        for key in cases:
            vals = {r['arm']: (r['F'], r['Z']) for r in runs
                    if (r['daily'], r['condition'], r['input_seed']) == key}
            best[min(vals, key=vals.get)] += 1
        part = [r for r in runs if r['condition'] == cond]
        rank.append(dict(condition=cond, n=len(cases), **{f'best_{a}': best[a] for a in ARMS},
                         **{f'mean_F_{a}': statistics.mean(r['F'] for r in part if r['arm'] == a) for a in ARMS},
                         **{f'mean_Z_{a}': statistics.mean(r['Z'] for r in part if r['arm'] == a) for a in ARMS},
                         **{f'positive_F_{a}': sum(r['F'] > 0 for r in part if r['arm'] == a) for a in ARMS}))
    return runs, pairs, groups, rank, replans, statuses


def audit_states(recs, sources, smoke):
    rows = []
    for d_, c, s, pt in state_cases():
        pair = {}
        for m in METHODS:
            d, _ = recs[f'S_d{d_}_{c}_s{s}_{pt}_{m}']
            common_checks(d, sources, smoke)
            require(d['kind'] == 'state' and d['valid'] and d['prefix_check'], f"{d['name']}: invalid plan")
            pair[m] = d
        a, b = pair['milp'], pair['lns']
        for k in ('state_sha256', 'input_sha256', 't0', 't1', 'n_veh', 'ncol', 'init_source'):
            require(a[k] == b[k], f'state mismatch in {k}: {a["name"]}')
        require(a['init_F'] == b['init_F'] and abs(a['init_Z'] - b['init_Z']) < 1e-4, f'start differs: {a["name"]}')
        s1, s2 = a.get('milp_stage1') or {}, a.get('milp_stage2') or {}
        # stage-2 bound is valid for min Z s.t. F <= F reached by the direct solve; shift objective to Z
        bound = None
        if s2.get('bound') is not None and s2.get('obj') is not None and s2.get('Z') is not None:
            bound = s2['bound'] + (s2['Z'] - s2['obj'])
        cmp_ = compare(a['final_F'], a['final_Z'], b['final_F'], b['final_Z'])
        rows.append(dict(daily=d_, condition=c, input_seed=s, point=pt, n_veh=a['n_veh'], ncol=a['ncol'],
                         init_F=a['init_F'], init_Z=a['init_Z'], init_positive=a['init_F'] > 0,
                         milp_F=a['final_F'], milp_Z=a['final_Z'], lns_F=b['final_F'], lns_Z=b['final_Z'],
                         F_order=cmp_['F_order'], Z_order=cmp_['Z_order'], lex_order=cmp_['lex_order'],
                         lns_vs_milp_cost_pct=cmp_['cost_reduction_pct'],
                         milp_s1_status=s1.get('status'), milp_s1_F_bound=s1.get('bound'),
                         milp_F_optimal=(a['final_F'] == 0 or s1.get('status') == 'Optimal'),
                         milp_s2_status=s2.get('status'), milp_Z_bound=bound,
                         milp_gap_pct=(100 * (a['final_Z'] - bound) / bound if bound and a['final_F'] == b['final_F'] else None),
                         lns_gap_pct=(100 * (b['final_Z'] - bound) / bound if bound and a['final_F'] == b['final_F'] else None),
                         lns_iter=b['lns_iter'], lns_acc=b['lns_acc'], lns_time_limit=b['repair_time_limit'],
                         milp_replan_s=a['replan_s'], lns_replan_s=b['replan_s'], state_sha256=a['state_sha256']))
    groups = []
    keysets = [('all', lambda r: True)] + [(f'd{d}', lambda r, d=d: r['daily'] == d) for d in (20, 40)] + \
              [(p, lambda r, p=p: r['point'] == p) for p in ('first', 'mid')] + \
              [('init_F=0', lambda r: not r['init_positive']), ('init_F>0', lambda r: r['init_positive'])]
    for name, f in keysets:
        part = [r for r in rows if f(r)]
        if not part:
            groups.append(dict(group=name, n=0))
            continue
        same = [r for r in part if r['F_order'] == 0]
        groups.append(dict(group=name, n=len(part),
                           lns_F_better=sum(r['F_order'] == 1 for r in part), F_tied=len(same),
                           milp_F_better=sum(r['F_order'] == -1 for r in part),
                           tied_lns_cost_better=sum(r['Z_order'] == 1 for r in same),
                           tied_milp_cost_better=sum(r['Z_order'] == -1 for r in same),
                           lns_lex_better=sum(r['lex_order'] == 1 for r in part),
                           milp_lex_better=sum(r['lex_order'] == -1 for r in part),
                           median_tied_cost_pct=(statistics.median(r['lns_vs_milp_cost_pct'] for r in same) if same else None),
                           milp_improved_start=sum((r['milp_F'], r['milp_Z']) < (r['init_F'], r['init_Z'] - 1e-6) for r in part),
                           lns_improved_start=sum((r['lns_F'], r['lns_Z']) < (r['init_F'], r['init_Z'] - 1e-6) for r in part)))
    return rows, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true', help='accept shortened budgets/windows (never for the thesis)')
    p.add_argument('--only', choices=('ops', 'state'), help='partial audit while developing')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    report = dict(ok=False, smoke=a.smoke)
    try:
        recs = load(a.input)
        sources = source_digests()
        if a.only != 'state':
            runs, pairs, groups, rank, replans, statuses = audit_ops(recs, sources, a.smoke)
            write_csv(a.output / 'ops_runs.csv', runs)
            write_csv(a.output / 'ops_pairs.csv', pairs)
            write_csv(a.output / 'ops_groups.csv', groups)
            write_csv(a.output / 'ops_rank_by_condition.csv', rank)
            write_csv(a.output / 'ops_replans.csv', replans)
            write_csv(a.output / 'ops_solver_status.csv',
                      [dict(arm=k[0], status=k[1], calls=v) for k, v in sorted(statuses.items())]
                      or [dict(arm='all', status='no_calls', calls=0)])
            report.update(ops_runs=len(runs), ops_inputs=len(runs) // 3)
        if a.only != 'ops':
            rows, sgroups = audit_states(recs, sources, a.smoke)
            write_csv(a.output / 'state_pairs.csv', rows)
            write_csv(a.output / 'state_groups.csv', sgroups)
            report.update(states=len(rows), states_init_positive=sum(r['init_positive'] for r in rows))
        report.update(ok=True, source_sha256=sources,
                      files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.output.glob('*.csv'))})
    except (ValueError, KeyError) as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    (a.output / 'audit.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('files', 'source_sha256')}, default=str))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
