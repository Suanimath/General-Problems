"""Synthetic inputs only. Check selection, budgets and immutable controls."""
from dataclasses import replace
import unittest
import numpy as np
from design import Design
from roster_color import C,options,settings,RULES,MAIN,CONTROLS,FALLBACK,JH
from screen import choose,build,panel,previous


class Selection(unittest.TestCase):
    def test_choices(self):
        rows=[]
        for label,loss,cost,valid in (("cheap",.051,.4,True),("close",.05,.6,True),
                ("ineligible",.04,.2,False),("other",.06,.38,True)):
            rows.append(dict(tag=label,family="line",rule="checker",loss=loss,fraction=cost,
                             eligible=valid))
        q=choose(rows)
        self.assertEqual(q["line"],"cheap")
        self.assertEqual(q["line_checker"],"cheap")
        self.assertIsNone(q["line_oct80"])
        self.assertIsNone(q["jh"])

    def test_synthetic(self):
        d=options()
        self.assertEqual(len(d),91)
        summary=[]; values=[]
        for k,j in d.items():
            n=1 if k=="vector" else 0
            summary.append(dict(tag=k,wall_s=1.,device_s=.99,failed=n,requests=int(k==FALLBACK),
                   units=j.work(64,panel.HORIZON)*len(panel.ORIGINS)))
            for t in panel.ORIGINS[n:]:
                values.append(dict(tag=k,origin=t,first_field=.36 if k==JH else .24,
                                   log_E=.04,drop_pool=.04,d_E=.03,d_Z=.02))
        r=build(d,summary,values)
        for k in (FALLBACK,JH,"line_oct80_second_160_145","vector","line_checker_wide_144_145"):
            self.assertFalse(next(i for i in r if i["tag"]==k)["eligible"])
        kept=choose(r)
        self.assertNotEqual(kept["line"],FALLBACK)
        self.assertEqual(len(settings(d,kept)),34)
        invalid=values[:-1]
        with self.assertRaises(ValueError):
            build(d,summary,invalid)

    def test_pins(self):
        data=options()
        old=previous.plan()[0]
        empty=dict.fromkeys(("line","jh",*("line_"+rule for rule in RULES)))
        for k in (None,"line_oct80_low_128_165","line_oct72_third_160_145"):
            picks={**empty,"line":k}
            jobs=settings(data,picks)
            self.assertEqual(jobs[MAIN].main,data[k or FALLBACK].main)
            self.assertEqual(jobs[MAIN].early.cap,.088)
            self.assertEqual(jobs[MAIN].early.k,2*jobs[MAIN].k)
            for tag in CONTROLS:
                self.assertEqual(jobs[tag],old[tag])
            for tag,j in jobs.items():
                actual=sum(j.charge(C.n,t,size) for t,size in C.blocks())
                self.assertTrue(np.isclose(actual,j.work(C.n,C.horizon),rtol=1.e-11))
                self.assertGreater(actual,0.)
                if isinstance(j.main,Design) and j.main.folded:
                    ref=replace(j,main=replace(j.main,folded=False),early=replace(j.early,folded=False))
                    self.assertGreater(ref.work(C.n,C.horizon),actual)


if __name__=="__main__":
    unittest.main()
