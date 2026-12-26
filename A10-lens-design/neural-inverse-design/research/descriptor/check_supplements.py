"""Small analysis-only regression checks. Uses no optical evaluations."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from gpu_volume import DATA, geometry, read, test_cases as envelopes
from gpu_richness import expected_count, run


class TestSupplement(unittest.TestCase):
    def test_envelopes_from_development(self):
        p = read(DATA/'GX15/paired.json')
        s = read(DATA/'GARCH15/census.json')
        for side, label, diam in (('original','author',76.08593107365625),
                                  ('joint','branch',83.73784636513885)):
            folder = DATA/p['groups'][label]
            v = read(folder/'champion.json')[side]
            audit = read(folder/'gpu_audit'/side/'verification.json')
            audit['both_valid'] = s['records'][s['summary'][side]['winner']]['both_valid']
            result = geometry(v['q'], audit)
            self.assertAlmostEqual(result['diameter_mm'], diam, places=9)
            self.assertEqual(result['union_ok'], side == 'joint')
            if side == 'joint':
                self.assertAlmostEqual(result['union_min_gap_mm'], .7603398330288478, places=9)
                # A height at the stop is not itself a glass radius.
                audit['grid41']['h_max'][5] = 100.
                self.assertEqual(result, geometry(v['q'], audit))
                audit['real21']['common_gap'] += .3
                with self.assertRaises(ArithmeticError):
                    geometry(v['q'], audit)
            audit['grid41'] = dict(issue='untraceable')
            self.assertEqual(geometry(v['q'], audit)['reason'], 'missing_pupil')

    def test_limits_and_empty_sets(self):
        def row(name, t, d, ok=True):
            return dict(F=1., name=name, track_mm=t, diameter_mm=d,
                        nominal_um=1., physical_um=2., union_ok=ok)
        g = dict(original=[row('a', 149.25, 66.66)], joint=[row('b', 149.25001, 66.66)])
        r = envelopes(g)
        self.assertEqual(r['valid']['ratios']['F'], 1.)
        self.assertEqual(r['fixed']['original']['n'], 1)
        self.assertIsNone(r['fixed']['ratios'])
        self.assertIsNone(r['author_size']['ratios'])
        g['joint'] = [row('b', 149.25, 66.66001)]
        self.assertIsNone(envelopes(g)['fixed']['ratios'])
        g['original'][0]['union_ok'] = False
        self.assertIsNone(envelopes(g)['author_size'])

    def test_rarefaction(self):
        keys = ['x', 'x', 'y', 'y', 'y', None, None]
        for k in range(len(keys)+1):
            all_counts = [len(set(comb)-{None}) for comb in combinations(keys, k)]
            self.assertAlmostEqual(sum(all_counts)/len(all_counts), expected_count([2,3], 7, k))
            self.assertEqual(expected_count([], 7, k), 0.)

    def test_refuse_replicated_seeds_and_mixed_budgets(self):
        with TemporaryDirectory() as f:
            for other in ('GX15', 'GXM15', 'GXS15'):
                with self.assertRaises(ArithmeticError):
                    run(Path(f), [DATA/'GX15', DATA/other])

    def test_paired_ruler_and_linear_model(self):
        import numpy as np
        from gpu_stability import directions, model, vary, sources
        plan = list(directions())
        self.assertEqual(len(plan), 1101)
        trials = np.array([u for kind,s,u in plan if kind=='net' and s==1.])
        np.testing.assert_array_equal(trials[:256], -trials[256:])
        axes = [u for kind,s,u in plan if kind=='axis' and s==1.]
        q = np.asarray(sources(DATA/'GX15')[1]['joint'][0]['q'])
        np.testing.assert_array_equal(vary(q,trials[0],0.),q)
        for u in trials:
            t = vary(q,u,1.)
            self.assertAlmostEqual(sum(t[10:])-sum(q[10:]),.01*u[18],places=10)
            np.testing.assert_allclose(t[:10]/q[:10]-1.,1.e-4*u[:10],rtol=0.,atol=1.e-15)
        # A synthetic two-field affine map must reconstruct exactly.
        def vec(u):
            return dict(grid41=dict(poly_um=[10.+u[0]-u[12], 3.+2.*u[18]]))
        a = list(map(vec,axes))
        b = list(map(vec,trials))
        root = vec(np.zeros(19))
        y = model(root, a, b, trials, 'grid41')
        self.assertAlmostEqual(y['error_um'],0.,places=12)
        self.assertAlmostEqual(y['total_um2'],1.)
        self.assertAlmostEqual(y['sensor_um2'],2./3.)
        b[1] = dict(grid41=dict(issue='missing'))
        self.assertEqual(model(root,a,b,trials,'grid41')['n'],511)
        a[5] = b[1]
        self.assertFalse(model(root,a,b,trials,'grid41')['available'])


if __name__ == '__main__':
    unittest.main()
