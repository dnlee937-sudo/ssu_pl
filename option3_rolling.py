"""Confirmatory 14-day operation comparison. Inputs and reuse are fixed before optimization."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

import aggregate_abc as audit
from experiment_abc import common_input_digest, run, source_digests
from instance import CLOSE_SLOT, SLOT_MIN, SLOTS_PER_DAY, mode_span
from run_main import HOLD_COST_DAY, conv
from simulate import Rolling

DAILY = (20, 30)
CONDITIONS = ('base', 'park', 'staff', 'pk30')
SEEDS = tuple(range(1, 11))
CASES = tuple(product(DAILY, CONDITIONS, SEEDS))
ARMS = audit.ARMS
PREVIOUS_RUN = '46118031719'
PREVIOUS_COMMIT = 'dfd2d4a5bfac37b946db3d2ff8d66aa8382c752e'
# Calculated from the published 2안 audit runs.csv for the 90 overlapping entries.
PREVIOUS_HASH = '5dd229501c2609557209209ee4c7022c8ed52665f8c2846a5d8b3d652e8c4d40'
VERSIONS = {'python':'3.12.14', 'numpy':'2.3.5', 'scipy':'1.17.0', 'highspy':'1.15.1'}
PREVIOUS_CASES = tuple(c for c in CASES if c[1]!='pk30' and c[2]<=5)
NEW_CASES = tuple(c for c in CASES if c not in PREVIOUS_CASES)
SHARDS = 40
NAME = re.compile(r'd(\d+)_(base|park|staff|pk30)_s(\d+)_([ABC])')


def case_name(case, arm):
    return 'd{}_{}_s{}_{}'.format(*case, arm)


def from_name(name):
    m = NAME.fullmatch(name)
    if m is None:
        raise ValueError(f'Unknown run name: {name}')
    d, condition, seed, arm = m.groups()
    return (int(d), condition, int(seed)), arm


def verify(case, arm, record, inst):
    key = case_name(case, arm)
    audit.require(record['name']==key and record['schema_version']==1, f'wrong record: {key}')
    audit.require((record['daily'],record['cond'],record['seed'],record['arm'])==(*case,arm), 'case or policy mismatch')
    audit.require(record['status']=='complete' and record['checker_ok'] and record['n_viol']==0, 'unsuccessful schedule')
    fingerprint = audit.vehicle_sha(inst)
    audit.require(record['vehicle_input_sha256']==fingerprint, 'vehicle mismatch')
    audit.require(record['input_sha256']==common_input_digest(inst,fingerprint), 'exogenous inputs changed')
    audit.require(record['source_sha256']==source_digests(), 'engine version mismatch')
    audit.require(record['versions']==VERSIONS, 'runtime versions differ')
    audit.require((record['policy'],record['q_max'])==audit.POLICIES[arm], 'wrong policy')
    audit.require((record['obs_days'],record['m'],record['budget'],record['repair_limit'],
                   record['search_seed'],record['solver_threads'],record['stage1_limit'],record['hold_cost_day'])
                  ==(14,1,120,4,11,1,40,HOLD_COST_DAY), 'protocol differs')
    audit.require((record['caps'],record['park_in'],record['park_out'],record['rent_max'])==
                  (inst.caps,inst.park_cap['IN'],inst.park_cap['OUT'],inst.rent_max),'capacity mismatch')
    expected_times = Rolling(inst).replan_times()
    audit.require([r['t0'] for r in record['log']]==expected_times, 'incomplete replanning times')
    if case in PREVIOUS_CASES:
        audit.require(str(record['github_run_id'])==PREVIOUS_RUN and record['git_commit']==PREVIOUS_COMMIT,
                      'archived result has wrong origin')
    elif os.environ.get('GITHUB_SHA'):
        audit.require(record['git_commit']==os.environ['GITHUB_SHA'] and
                      str(record['github_run_id'])==os.environ['GITHUB_RUN_ID'],'current result origin differs')


def output_record(data, target):
    with tempfile.NamedTemporaryFile('w',dir=target.parent,encoding='utf-8',delete=False) as f:
        try:
            json.dump(data,f,default=conv,allow_nan=False,separators=(',',':'))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(f.name)
            raise
    os.replace(f.name,target)


def calculate(name, folder):
    case, arm = from_name(name)
    audit.require(case in NEW_CASES, 'fresh runs may not replace pre-existing controls')
    folder.mkdir(parents=True,exist_ok=True)
    target = folder / (name+'.json')
    with (folder/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if target.exists():
            verify(case,arm,json.loads(target.read_bytes()),audit.get_instance(case))
            return
        record = run(*case,arm)
        if record['status']!='complete':
            failure = folder/(name+f'.attempt{os.environ.get("GITHUB_RUN_ATTEMPT","1")}.failed')
            output_record(record,failure)
            raise RuntimeError(f'{name}: {record.get("error")}')
        verify(case,arm,record,audit.get_instance(case))
        output_record(record,target)


def worker(shard,folder):
    for case in NEW_CASES[shard-1::SHARDS]:
        for arm in ARMS:
            name=case_name(case,arm)
            print('Running',name,flush=True)
            # Fresh process prevents cache, memory and solver state carryover between runs.
            subprocess.run([sys.executable,__file__,'one','--name',name,'--out',str(folder)],check=True)


def inventory(folder,cases,ignore_other=False):
    expected = {case_name(c,a) for c in cases for a in ARMS}
    files = {}
    for p in sorted(folder.rglob('*.json')):
        if not NAME.fullmatch(p.stem):
            continue
        if p.stem not in expected:
            audit.require(ignore_other,f'unexpected run: {p.name}')
            continue
        audit.require(p.stem not in files,f'duplicate: {p.name}')
        files[p.stem]=p
    audit.require(expected==set(files),f'missing {len(expected-files.keys())} runs: {sorted(expected-files.keys())[:8]}')
    return files


def archive_files(folder):
    files = inventory(folder,PREVIOUS_CASES,ignore_other=True)
    signature = ''.join(f'{k} {sha256(v.read_bytes()).hexdigest()}\n' for k,v in sorted(files.items()))
    audit.require(sha256(signature.encode()).hexdigest()==PREVIOUS_HASH,'archived result-byte hashes changed')
    return files


def daily_history(inst, data, checked, traj):
    """One row per calendar day, using actual vehicle locations and committed movements."""
    pin=inst.park_cap['IN']
    dispatch=Counter()
    returning=Counter()
    exits=Counter(s//SLOTS_PER_DAY for _,s in traj['exits'])
    for vid, offset, mode, start in traj['modes']:
        if mode.kind=='O':
            dispatch[start//SLOTS_PER_DAY]+=1
            returning[(start+mode_span(mode,start))//SLOTS_PER_DAY]+=1
    rows=[]
    for day in range(14):
        start=day*SLOTS_PER_DAY
        occ=checked['occ_in'][start:start+SLOTS_PER_DAY]
        rows.append(dict(day=day+1,weekend=day%7 in (5,6),
                         F=int(np.maximum(0,occ-pin).sum())*SLOT_MIN,
                         occupied_at_18h=int(occ[CLOSE_SLOT]),occupied_last_slot=int(occ[-1]),
                         outsourced_started=dispatch[day],outsourced_completed=returning[day],
                         exits_including_returns=exits[day]))
    audit.require(sum(r['F'] for r in rows)==data['excess_in_space_min'],'daily occupancy does not balance')
    return rows


def aggregate(new_folder,previous_folder,output):
    files=archive_files(previous_folder)
    files.update(inventory(new_folder,NEW_CASES))
    rows=[]
    pairs=[]
    daily_rows=[]
    time_rows=[]
    for case in CASES:
        instance=audit.get_instance(case)
        group=dict(zip(('daily','condition','input_seed'),case))
        results={}
        for arm in ARMS:
            name=case_name(case,arm)
            raw=files[name].read_bytes()
            d=json.loads(raw)
            verify(case,arm,d,instance)
            f,z,checked,traj=audit.replay(instance,d,with_trajectory=True)
            counts,logs,_=audit.run_counts(d)
            day_rows=daily_history(instance,d,checked,traj)
            for row in day_rows:
                daily_rows.append(dict(**group,arm=arm,**row))
            for row in logs:
                time_rows.append(dict(**group,arm=arm,**row))
            weekend=sum(row['F'] for row in day_rows if row['weekend'])
            row=dict(**group,arm=arm,F=f,Z=z,weekend_F=weekend,normal_deliveries=d['normal_deliveries'],
                     transport=d['transport_cost'],**{k:d['eval'][k] for k in audit.COST_COMPONENTS},
                     replans=len(logs),wall_s=d['wall_s'],max_replan_s=max(l['time_s'] for l in logs),
                     **{k:counts[k] for k in audit.COUNT_FIELDS},
                     provenance='reused' if case in PREVIOUS_CASES else 'new',
                     github_run_id=d['github_run_id'],git_commit=d['git_commit'],
                     vehicle_input_sha256=d['vehicle_input_sha256'],input_sha256=d['input_sha256'],
                     result_sha256=sha256(raw).hexdigest(),independently_feasible=True)
            rows.append(row)
            results[arm]=row
        audit.require(len({r['input_sha256'] for r in results.values()})==1,'inputs differ by policy')
        for ab in audit.PAIRS:
            a,b=(results[arm] for arm in ab)
            pairs.append(dict(**group,pair=ab,**audit.compare(a['F'],a['Z'],b['F'],b['Z']),
                              normal_deliveries_first=a['normal_deliveries'],normal_deliveries_second=b['normal_deliveries'],
                              transport_first=a['transport'],transport_second=b['transport'],
                              weekend_F_first=a['weekend_F'],weekend_F_second=b['weekend_F']))
    groups=[]
    for ab,condition,daily in product(audit.PAIRS,('all',*CONDITIONS),('all',*DAILY)):
        subset=[p for p in pairs if p['pair']==ab and (condition=='all' or p['condition']==condition)
                and (daily=='all' or p['daily']==daily)]
        groups.append(dict(pair=ab,condition=condition,daily=daily,**audit.summarize(subset)))
    base_orders={(p['daily'],p['input_seed'],p['pair']): p['lex_order']
                 for p in pairs if p['condition']=='base'}
    reversals=[]
    for p in pairs:
        ref=base_orders[p['daily'],p['input_seed'],p['pair']]
        if p['condition']!='base' and ref*p['lex_order']==-1:
            reversals.append(dict(**p,reference_condition='base',reference_lex_order=ref))
    output.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage=Path(tmp)
        tables=dict(runs=rows,pairs=pairs,groups=groups,daily=daily_rows,replans=time_rows)
        for key,table in tables.items():
            audit.write_csv(stage/(key+'.csv'),table)
        # An empty reversal table still has the same schema as a non-empty result.
        import csv
        with (stage/'reversals.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=[*pairs[0], 'reference_condition','reference_lex_order'])
            writer.writeheader()
            writer.writerows(reversals)
        tables['reversals']=reversals
        report=dict(ok=True,cases=80,replayed=len(rows),reused=90,new=150,paired_comparisons=len(pairs),
                    observed_days=14,matched_policies=list(ARMS),reused_archive_run=PREVIOUS_RUN,
                    engine_hashes=source_digests(),versions=VERSIONS,
                    hashes={k:sha256((stage/(k+'.csv')).read_bytes()).hexdigest() for k in tables})
        output_record(report,stage/'audit.json')
        for k in tables:
            (stage/(k+'.csv')).replace(output/(k+'.csv'))
        (stage/'audit.json').replace(output/'audit.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    worker_args=sub.add_parser('worker')
    worker_args.add_argument('--shard',type=int,choices=range(1,SHARDS+1),required=True)
    worker_args.add_argument('--out',type=Path,required=True)
    one=sub.add_parser('one')
    one.add_argument('--name',required=True)
    one.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('audit')
    a.add_argument('--new',type=Path,required=True)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='worker':
        worker(args.shard,args.out)
    elif args.cmd=='one':
        calculate(args.name,args.out)
    else:
        aggregate(args.new,args.archive,args.out)


if __name__=='__main__':
    main()
