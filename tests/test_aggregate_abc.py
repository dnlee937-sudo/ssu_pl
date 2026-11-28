import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate_abc as agg


class OutcomeAuditTests(unittest.TestCase):
    def test_archived_outcomes(self):
        rows = agg.load_baseline(agg.BASE / 'baseline_abc.csv')
        comparisons = [agg.compare(int(r['base_F']), float(r['base_corrected']),
                                   int(r['lns_F']), float(r['lns_corrected']))
                       for r in rows.values()]
        result = agg.summarize(comparisons)
        self.assertEqual([result[k] for k in ('F_improved', 'F_tied', 'both_improved', 'lex_improved',
                                              'cost_improved')], [22,35,9,56,44])
        self.assertAlmostEqual(result['median_cost_reduction_pct'], 1.121560503, places=7)
        self.assertAlmostEqual(result['mean_F_reduction_pct'], 62.0756053295, places=7)

    def test_rejected_improved_cost_on_worse_primary(self):
        result = agg.compare(15, 200, 20, 100)
        self.assertEqual(result['lex_order'], -1)
        self.assertEqual(result['Z_order'], 1)
        self.assertEqual(result['cost_reduction_pct'], 50)

    def test_calls_separate_from_acceptance(self):
        log = dict(t0=108, total_s=119.7, valid=True, prefix_check=True, lns_iter=3, lns_acc=0,
                   repair_calls=[dict(stage=2, operator='random', status='Time limit reached', limit_s=4,
                                      elapsed_s=4.1, has_incumbent=True, time_limit=True, accepted=False),
                                 dict(stage=2, operator='trip', status='Time limit reached', limit_s=3.8,
                                      elapsed_s=4.1, has_incumbent=False, time_limit=True, accepted=False)])
        totals = dict(calls=2,time_limit=2,incumbent=1,time_limit_with_incumbent=1,
                      time_limit_without_incumbent=1,accepted=0)
        d = dict(arm='B', log=[log], solver_counts=totals, replans=1,replans_valid=1)
        self.assertEqual(dict(agg.run_counts(d)[0]), totals)
        inconsistent = copy.deepcopy(d)
        inconsistent['log'][0]['repair_calls'][1]['accepted']=True
        with self.assertRaisesRegex(ValueError,'without an incumbent'):
            agg.run_counts(inconsistent)

    def test_inventory_requires_all_180_distinct_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for case in agg.CASES:
                for arm in agg.ARMS:
                    (folder / ('d%s_%s_s%s_%s.json' % (*case,arm))).touch()
            self.assertEqual(len(agg.inventory(folder)),180)
            duplicate = folder/'retry'
            duplicate.mkdir()
            one = next(folder.glob('*.json'))
            (duplicate/one.name).touch()
            with self.assertRaisesRegex(ValueError,'duplicate'):
                agg.inventory(folder)
            (duplicate/one.name).unlink()
            one.unlink()
            with self.assertRaisesRegex(ValueError,'missing runs'):
                agg.inventory(folder)


if __name__ == '__main__':
    unittest.main()
