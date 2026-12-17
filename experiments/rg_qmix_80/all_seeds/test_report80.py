"""Synthetic checks only. No training or evaluation data required."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from report80 import audit, charge_metrics, organize, run, summarize, trace_table


def example():
    return dict(
        method='RG-QMIX', case='U01', success=True, safe=True, reason='complete',
        n_charge=4, decision_ms=[10., 20., 30., 40.],
        soc=[[.72, .74, .78], [.75, .76, .78], [.75, .77, .81], [.79, .79, .81]]
            + [[.80, .80, .81]] * 4,
        currents=[[2., 2., 0.], [0., 1., 2.], [3., 2., 0.], [1., 1., 0.]]
                 + [[0., 0., 0.]]*3)


class Evaluation(unittest.TestCase):
    def test_dense_samples_and_switches(self):
        r = example()
        r['dense_t'] = list(range(631))
        r['dense_soc'] = [r['soc'][t//90] for t in r['dense_t']]
        r['dense_soc'][3] = [.73,.74,.74]
        r['dense_soc'][350] = [.8,.8,.81]
        first = audit(r)
        self.assertEqual(first['balance_s'],3)
        self.assertEqual(first['t80_s'],350)
        self.assertEqual(first['first_joint_s'],350)
        self.assertEqual(first['joint_s'],360)
        self.assertEqual(first['stable_balance_s'],270)
        self.assertNotEqual(first['imbalance_soc_s'],audit(example())['imbalance_soc_s'])
        for key in ('dense_soc','dense_t'):
            r[key].insert(90,r[key][90])
        self.assertEqual(first,audit(r))
        r['dense_soc'][365] = [.79,.81,.81]
        with self.assertRaises(ValueError):
            audit(r)
        r['dense_soc'].pop()
        with self.assertRaises(ValueError):
            audit(r)

    def test_pair_requires_same_sampling(self):
        a = example()
        b = dict(a,method='MBA-RL',dense_soc=a['soc'])
        with self.assertRaises(ValueError):
            organize([a,b])

    def test_transient_balance_and_hold(self):
        r = example()
        m = audit(r)
        self.assertEqual(m['balance_s'], 90)
        self.assertEqual(m['stable_balance_s'], 270)
        self.assertEqual(m['time_score_s'], 360)
        self.assertEqual(m['joint_s'], 360)
        self.assertEqual(m['t80_s'], 360)
        self.assertEqual(m['mean_decision_ms'], 25)
        self.assertEqual(m['hold_s'], 270)
        self.assertEqual([t['phase'] for t in trace_table([r])],
                         ['init'] + ['charge']*4 + ['hold']*3)
        self.assertAlmostEqual(m['imbalance_soc_s'],
                               charge_metrics(r['soc'][:5], True)['imbalance_soc_s'])

    def test_population_sigma_and_area(self):
        m = charge_metrics([[.70, .70, .79], [.8]*3], True)
        self.assertAlmostEqual(m['imbalance_soc_s'], 45*.03*math.sqrt(2))
        self.assertEqual(m['balance_s'], 90)
        self.assertEqual(m['time_score_s'], 90)

    def test_failed_hold(self):
        r = example()
        r['soc'][-1] = [.80, .80, .85]
        with self.assertRaises(ValueError):
            audit(r)
        r['success'] = False
        m = audit(r)
        self.assertEqual(m['first_joint_s'], 360)
        self.assertEqual(m['time_score_s'], 5400)
        self.assertIsNone(m['joint_s'])
        self.assertIsNone(m['stable_balance_s'])
        self.assertEqual(m['safety_pct'], 100)
        r['safe'] = False
        self.assertEqual(audit(r)['safety_pct'], 0)

    def test_bad_hold(self):
        r = example()
        r['currents'][-1] = [0., .5, 0.]
        with self.assertRaises(ValueError):
            audit(r)
        r['currents'].pop()
        r['soc'].pop()
        with self.assertRaises(ValueError):
            audit(r)

    def test_early_stop_no_comparison(self):
        r = dict(example(), soc=[[.3,.3,.3]], currents=[], n_charge=0,
                 decision_ms=[], success=False, reason='no_feasible')
        m = audit(r)
        self.assertEqual(m['time_score_s'], 5400)
        self.assertIsNone(m['first_joint_s'])
        self.assertEqual(m['balance_s'], 0)
        self.assertIsNone(m['mean_decision_ms'])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / 'evaluation.json').write_text(json.dumps([r]))
            text = run(p, plots=False)
            self.assertNotIn('MBA-RL', text)
            self.assertNotIn('Gain', text)
            self.assertIn('5400.00', text)
            self.assertIn('0/1', text)

    def test_mismatched_cases(self):
        for r in (dict(example(), method='MBA-RL', case='U02'), example()):
            with self.assertRaises(ValueError):
                organize([example(), r])
        r = dict(example(), method='MBA-RL')
        r['soc'][0][0] = .68
        with self.assertRaises(ValueError):
            organize([example(),r])

    def test_paired_reductions_failures_zero_baseline(self):
        a = dict(audit(example()), method='MBA-RL', balance_s=0)
        b = dict(a, method='RG-QMIX', time_score_s=180)
        c = dict(a, case='U02', success_pct=0, joint_s=None, time_score_s=5400)
        d = dict(b, case='U02')
        summaries = {r['metric']: r for r in summarize([a,b,c,d])}
        self.assertEqual(summaries['joint_s']['n'], 1)
        self.assertEqual(summaries['time_score_s']['n'], 2)
        self.assertAlmostEqual(summaries['time_score_s']['gain'], 93.75)
        self.assertEqual(summaries['success_pct']['gain'], 50)
        self.assertIsNone(summaries['balance_s']['gain'])


if __name__ == '__main__':
    unittest.main()
