"""Plan 3 worker: run this shard's same-state comparisons, then its 14-day case triads.

python run_p3_shard.py --matrix                 # JSON matrix of the 40 shards
python run_p3_shard.py --list                   # the full frozen plan
python run_p3_shard.py --shard 7 --outdir results/p3
A state is solved by both methods on the same worker; a 14-day case runs A, B, C on the same worker.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from experiment_p3 import ARMS, METHODS, ops_cases, state_cases

ROOT = Path(__file__).resolve().parent
SHARDS = 40


def plan():
    """shard -> ordered list of commands. Heavy cases are dealt out first so that load is even."""
    shards = {i: [] for i in range(1, SHARDS + 1)}
    states = sorted(state_cases(), key=lambda c: (-c[0], c[1], c[3], c[2]))
    for n, (d, c, s, pt) in enumerate(states):
        for m in METHODS:
            shards[n % SHARDS + 1].append(['state', '--daily', str(d), '--condition', c, '--seed', str(s),
                                           '--point', pt, '--method', m])
    cases = sorted(ops_cases(), key=lambda c: (-c[0], c[1], c[2]))
    for n, (d, c, s) in enumerate(cases):
        for arm in ARMS:
            shards[n % SHARDS + 1].append(['ops', '--daily', str(d), '--condition', c, '--seed', str(s),
                                           '--policy', arm])
    return shards


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--matrix', action='store_true')
    g.add_argument('--list', action='store_true')
    g.add_argument('--shard', type=int, choices=range(1, SHARDS + 1))
    p.add_argument('--outdir', type=Path, default=Path('results/p3'))
    p.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='smoke only, e.g. --extra --budget 15')
    a = p.parse_args()
    shards = plan()
    if a.matrix:
        print(json.dumps({'shard': sorted(shards)}))
        return 0
    if a.list:
        for k in sorted(shards):
            for cmd in shards[k]:
                print(k, ' '.join(cmd))
        print('total', sum(map(len, shards.values())), file=sys.stderr)
        return 0
    failed = []
    for cmd in shards[a.shard]:
        print('Running', ' '.join(cmd), flush=True)
        extra = [x for x in a.extra if not (cmd[0] == 'state' and x.startswith('--obs'))]
        rc = subprocess.run([sys.executable, str(ROOT / 'experiment_p3.py'), *cmd, '--outdir', str(a.outdir), *extra]).returncode
        if rc:
            failed.append(' '.join(cmd))
    if failed:
        raise SystemExit('Incomplete runs:\n' + '\n'.join(failed))
    return 0


if __name__ == '__main__':
    sys.exit(main())
