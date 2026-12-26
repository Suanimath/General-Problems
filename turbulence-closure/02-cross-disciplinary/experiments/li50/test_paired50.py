from dataclasses import replace
import unittest
import numpy as np

import paired50 as r


def placebo():
    m=r.options()
    selected={k:m[v["tag"]] for k,v in r.choose([]).items()}
    return r.collection(r.roster_tail.configure(selected))


class TestNewWindow(unittest.TestCase):
    def test_gates(self):
        for changes in (dict(count=30),dict(split="test"),dict(burn=98),dict(bits=64),
                        dict(horizon=498),dict(cells=1)):
            with self.assertRaises(ValueError):
                replace(r.C,**changes)
        with self.assertRaises(ValueError):
            r.checked(r.RUN)
        with self.assertRaises(ValueError):
            r.checked(r.rules.FULL)

    def test_clock(self):
        blocks=r.C.blocks()
        self.assertEqual(len(blocks),51)
        self.assertEqual([(i,j) for i,j in blocks if j!=10],[(0,6),(496,3)])
        self.assertTrue(all(i%2==0 for i,j in blocks))
        self.assertEqual([k for i,j in blocks for k in range(i,i+j)],list(range(499)))
        self.assertEqual(r.step_count(499),71108)

    def test_orders(self):
        jobs,meta=placebo()
        self.assertEqual(len(jobs),12)
        self.assertEqual(meta["primary"],"ladder")
        self.assertEqual(meta["group"]["count"],50)
        self.assertEqual(meta["mac_total"],50*71108*1042808832)
        with r.conditions():
            for b in range(51):
                seq=np.random.default_rng(2026126650+b).permutation(list(jobs)).tolist()
                self.assertEqual(r.rules.order(r.C,jobs,b),seq)
        self.assertEqual(len(r.rules.CONFIGS),4)

    def test_costs(self):
        from release import conservative
        j,_=placebo()
        for tag,v in j.items():
            s=sum(v.charge(64,t,k) for t,k in r.C.blocks())
            full=sum(conservative(v,64,t,k) for t,k in r.C.blocks())
            self.assertGreaterEqual(full,s)
            self.assertAlmostEqual(s,v.work(64,499),places=7)
            if tag=="li":
                self.assertAlmostEqual(s,(6*71108+1000)*(64/96)**2*
                                       np.log(64)/np.log(96),places=7)
        self.assertLess(j["ladder"].work(64,499),j["li"].work(64,499))

    def test_even_timestamps(self):
        x=np.tile(np.arange(500,dtype=float)[:,None,None],(1,50,3))
        ok=np.arange(50)!=3
        x[1::2]=np.nan
        y=r.grade.reduce_even(r.C,x,ok)
        np.testing.assert_allclose(y[ok],299.)
        self.assertTrue(np.isnan(y[~ok]).all())


if __name__=="__main__":
    unittest.main()
