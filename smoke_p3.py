"""Fast end-to-end check of the Plan 3 pipeline on a cut-down grid (not thesis data).
python smoke_p3.py  ->  runs 1 state pair and 1 A/B/C triad with short budgets, then the auditor."""
import subprocess, sys, tempfile
from pathlib import Path
import aggregate_p3, experiment_p3

def main():
    out = Path(tempfile.mkdtemp(prefix='p3smoke'))
    py = [sys.executable, 'experiment_p3.py']
    for m in experiment_p3.METHODS:
        subprocess.run(py + ['state', '--daily', '20', '--condition', 'pk30', '--seed', '1', '--point', 'mid',
                             '--method', m, '--budget', '15', '--outdir', str(out)], check=True)
    for arm in experiment_p3.ARMS:
        subprocess.run(py + ['ops', '--daily', '20', '--condition', 'pk30', '--seed', '1', '--policy', arm,
                             '--budget', '12', '--obs-days', '2', '--outdir', str(out)], check=True)
    experiment_p3.ops_cases = aggregate_p3.ops_cases = lambda: [(20, 'pk30', 1)]
    experiment_p3.state_cases = aggregate_p3.state_cases = lambda: [(20, 'pk30', 1, 'mid')]
    aggregate_p3.OPS_CONDS, aggregate_p3.OPS_DAILY = ('pk30',), (20,)
    sys.argv = ['aggregate_p3.py', '--input', str(out), '--output', str(out / 'tables'), '--smoke']
    rc = aggregate_p3.main()
    for f in sorted((out / 'tables').glob('*.csv')):
        print('==', f.name); print(f.read_text()[:600])
    return rc

if __name__ == '__main__':
    sys.exit(main())
