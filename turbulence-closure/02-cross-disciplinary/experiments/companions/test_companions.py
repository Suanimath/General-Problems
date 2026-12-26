"""Pure host tests of both network ledgers and of diagnostic censoring."""
from dataclasses import replace
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import field
import judge
from field import C,paired50,Network,plan,rules
from objects import PINS,LAYERS,conv_macs,layer,filters
from reporting import checked_canonical


class Fixtures(unittest.TestCase):
    def test_network(self):
        self.assertEqual(conv_macs("lc"),764411904)
        self.assertEqual(conv_macs("epd"),2240806912)
        for k,p in PINS.items():
            names=[layer(k,i) for i in range(LAYERS[k])]
            self.assertEqual(len(set(names)),len(p.pairs))
            for i in range(LAYERS[k]):
                self.assertEqual(filters(k,i)[-1],2 if i==len(names)-1 else 64)
            with self.assertRaises(ValueError):
                p.read(b"0"*p.length)
            with self.assertRaises(ValueError):
                replace(p,digest="0"*64).read(b"")
        with self.assertRaises(ValueError):
            Network("li")

    def test_accounting(self):
        m=paired50.options()
        f={k:m[v["tag"]] for k,v in paired50.choose([]).items()}
        jobs,cfg=plan(paired50.roster_tail.configure(f))
        self.assertEqual(list(jobs),["lc","epd","ladder","low_line","micro","flux",
                                      "band","low_jh","low_ngm6"])
        self.assertEqual(cfg["group"]["bits"],32)
        for b in range(len(C.blocks())):
            p=np.random.default_rng(2026122712+b).permutation(list(jobs))
            self.assertEqual(list(p),field.order(jobs,b))
        for tag,j in jobs.items():
            self.assertAlmostEqual(sum(j.charge(64,t,n) for t,n in C.blocks()),j.work(64,499),7)
        self.assertEqual(jobs["lc"].work(64,499),rules.Interpolation().work(64,499))
        self.assertAlmostEqual(jobs["epd"].work(64,499),1000*(64/96)**2*np.log(64)/np.log(96))
        self.assertLess(jobs["epd"].work(64,499),jobs["ladder"].work(64,499))
        self.assertAlmostEqual(field.actual(jobs["epd"],0,6,4),50*(12+2+8)*rules.PRICE)
        with self.assertRaises(ValueError):
            field.actual(jobs["band"],0,6,1)

    def test_projection(self):
        x=np.zeros((2,1,64,33),"<c8")
        x[...,2,0]=91.+1.j
        x[...,-2,0]=91.00002-1.j
        x[...,3,4]=55.
        untouched=x.copy()
        z,d=checked_canonical(x)
        self.assertLess(d,3.e-5)
        self.assertGreater(d,0.)
        np.testing.assert_array_equal(x,untouched)
        np.testing.assert_array_equal(z[...,2,0],z[...,-2,0].conj())
        np.testing.assert_array_equal(z[...,3,4],x[...,3,4])
        x[...,2,0]=80.
        with self.assertRaises(ArithmeticError):
            checked_canonical(x)

    def test_trace(self):
        case=SimpleNamespace(count=2,n=64,burn=1,ids=lambda:range(2),
                             blocks=lambda:[(0,3)])
        x=np.zeros((2,3,64,33),"<c8")
        x[...,4,3]=12.+3.j
        x[1,2]=0.
        alive=np.ones((3,2),bool)
        alive[2,1]=False
        trace=np.zeros((3,2,4),"<f4")
        trace[alive]=[.123,5.,1.,.2]
        over=np.zeros((3,2),bool)
        over[1,1]=True
        z,d=checked_canonical(x.swapaxes(0,1))
        start=z[0].copy()
        v=np.zeros((2,24))
        v[:,12]=d
        rows=[{k:str(w) for k,w in field.extra("epd",a).items()} for a in v]
        with TemporaryDirectory() as t,patch.object(judge,"C",case):
            p=Path(t)/"epd-000.npz"
            np.savez(p,trace=trace,monitor=v,raw=x,alive=alive,over=over)
            q=dict(first=field.array_id(start),last=field.array_id(z[-1]),reduced=field.digest(p),
                   forecast=field.array_id(np.concatenate([start[None],z])),exceedances=1,extra_batches=0)
            details=[]
            actual,_=judge.audit_blocks(case,Network("epd"),rows,[q],Path(t),start,details)
            np.testing.assert_array_equal(actual,over)
            self.assertEqual([r["count"] for r in details],[3,1])
            self.assertEqual([r["success"] for r in details],[True,False])
            q["forecast"]="0"*64
            with self.assertRaises(ValueError):
                judge.audit_blocks(case,Network("epd"),rows,[q],Path(t),start,[])


if __name__=="__main__":
    unittest.main()
