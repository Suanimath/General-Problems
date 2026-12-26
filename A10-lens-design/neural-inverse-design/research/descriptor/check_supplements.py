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


if __name__ == '__main__':
    unittest.main()
