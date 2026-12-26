"""The extra modes are state, not extra observations. Exercise both interpretations."""
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
import numpy as np
from lattice import pack,mask,Memory,SUBSETS,SIZES,table,on_side,grid,DT
from identify import grouped,symbol,collect,oracle,save
from physical import rhs,physical,pack_reference
from direct import fixture,diagnostic
from transfer import resize,ft


def fft(n,key,seed):
    p=n+2
    w=ft(np.random.default_rng(seed).normal(size=(p,p)))
    return w*mask(n,key,p)


def metric(x,y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))


def fit_fixture(n):
    rng=np.random.default_rng(8)
    samples={s:[] for s in SUBSETS}
    for _ in range(4):
        for s,(_,v) in oracle(rng.normal(size=(4*n,4*n)),n).items():
            samples[s].append(v)
    return {s:np.mean(np.array(v).reshape(2,2,*v[0].shape),axis=1) for s,v in samples.items()}


class Halo(unittest.TestCase):
    def test_storage(self):
        for n in SIZES:
            for key in SUBSETS:
                z=pack(n,key)
                info,*_=table("kf",n,Memory("visible",144,subset=key))
                count=n*n if key!="bare" else n*n-2*n
                self.assertEqual(int(info[7].sum()),count)
                self.assertEqual(int(z.hidden.sum()),0 if key=="bare" else n)
                self.assertEqual(z.pull.shape,(n,n//2+1))
                if key!="bare":
                    self.assertTrue(z.hidden[:,-1].all())
                self.assertFalse(z.hidden[:,:-1].any())
                a=resize(fft(n,key,539),z.pad)
                self.assertTrue(np.array_equal(a,z.expand(z.gather(a))))
                w=z.gather(a)
                self.assertFalse(np.any((w*info[2])[:,-1]))
                self.assertFalse(np.any((w*info[2])[n//2]))
                raw=resize(a,n)*grid(n)[-1]
                np.testing.assert_allclose(raw,w*info[2],rtol=3.e-15,atol=1.e-17)

    def test_missing_triads(self):
        for n in SIZES:
            for key in ("odd","upper"):
                tangents=np.array(sorted(on_side(n,key)))
                t=np.r_[tangents,-tangents]
                self.assertFalse(np.isin(t[:,None]+t[None,:],t).any())
                p=Memory("visible",144,subset=key)
                v=mask(n,"bare",n+2)
                h=mask(n,key,n+2)&~v
                a,b=fft(n,key,43),fft(n,key,39)
                # Q B(z,z) vanishes identically, but it can transfer into P.
                z=(1-v)*a
                j=rhs(z,n,p)
                self.assertLess(np.linalg.norm(j[h]),1.e-13*np.linalg.norm(j))
                self.assertGreater(np.linalg.norm(j[v]),1.e-9)
                w=a*v
                f=lambda x:rhs(w+h*x,n,p)[h]
                self.assertLess(metric(f(a+b),f(a)+f(b)-f(0.)),1.e-13)
                self.assertGreater(np.linalg.norm(f(0.)),.001)

    def test_bracket(self):
        for n in SIZES:
            for key in SUBSETS:
                p=Memory("visible",144,subset=key)
                z=pack(n,key)
                for seed in (11,33):
                    w=fft(n,key,seed)
                    y=symbol(w,n,mask(n,key,n+2))
                    ref=rhs(w,n,p)
                    self.assertLess(metric(y,ref),1.e-13)
                    x=pack_reference(w,n,p);f=pack_reference(y,n,p)
                    info=table("kf",n,p)[0]
                    for inner in (1.,info[1]):
                        q=info[7]*inner*(x.conj()*f).real
                        self.assertLess(abs(q.sum()),2.e-13*np.sum(abs(q)))
                    if key!="bare":
                        self.assertGreater(abs(q[z.hidden].sum()),1.e-12*np.sum(abs(q)))

    def test_equivalence_without_latent(self):
        for model in (Memory("visible",128,.145,subset="bare"),
                      Memory("jh",128,.145,subset="bare",A=1.63)):
            self.compare_physical(model)

    def compare_physical(self,p):
        for n,src in ((64,"kf"),(128,"case1")):
            x=fixture(n,67)
            y,r=physical(src,x,p,17)
            ref,t=diagnostic(src,p,x,17)
            self.assertEqual(r,t)
            self.assertLess(metric(resize(y,n)*grid(n)[-1],ref),2.e-13)

    def test_calibrated_projection(self):
        n=64
        a=fit_fixture(n)
        rows,stats=collect("kf",n,a)
        self.assertEqual(len(stats),27)
        self.assertEqual(len(rows),6*(n//2+1))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            save(path/"layers.csv",rows)
            for key in SUBSETS:
                for angular in (False,True):
                    p=Memory("joint",144,.145,rate=1.5,subset=key,angular=angular)
                    x=fixture(n,25)
                    s,h=physical("kf",x,p,12,path)
                    info,co,fade,load=table("kf",n,p,path)
                    active=pack(n,key).valid
                    y=pack_reference(s,n,p)
                    np.testing.assert_allclose(y[0]*info[2],x,rtol=1e-13,atol=1e-15)
                    self.assertTrue(np.allclose((co[3]*co[6])[active],1.))
                    self.assertLess(float(co[0][active].max()),1.)
                    if key!="bare":
                        self.assertGreater(np.linalg.norm(y[-1,:,-1]),1e-5)
                    for i,F in ((1.,1.),(info[1],.25)):
                        w=np.sqrt((abs(y)**2*info[7]*co[6]*i).sum(axis=(-1,-2)))
                        self.assertLess(max(w[1:]-fade*w[:-1]-F*load),1e-12)

    def test_continuous_bound(self):
        for n in SIZES:
            p=Memory("visible",144,subset="odd")
            for src in ("case1","kf"):
                info,co,fade,load=table(src,n,p)
                z=pack(n,"odd")
                w=fft(n,"odd",49)
                y=pack_reference(w,n,p)
                f=pack_reference(rhs(w,n,p),n,p)
                h=DT[src]/p.k
                decay=-np.log(co[0])/h
                slow=-np.log(fade)/h
                force=co[2]*decay/(1.-co[0])
                u=f*co[3]-decay*y+force
                for scale,ratio in ((1.,1.),(info[1],.25)):
                    weight=info[7]*co[6]*scale
                    norm=np.sqrt((weight*abs(y)**2).sum())
                    rate=(weight*(y.conj()*u).real).sum()/norm
                    bound=-slow*norm+ratio*load*slow/(1.-fade)
                    self.assertLessEqual(rate,bound+1.e-12)
                    self.assertLess(abs((weight*(y.conj()*f*co[3]).real).sum()),2.e-14)

    def test_ledger(self):
        for n in SIZES:
            p=Memory("joint",144)
            self.assertEqual(p.fft_count(n,0),0.)
            self.assertEqual(p.fft_count(n,499),4*(144*499+9))
            for kw in (dict(scheme="if4"),dict(method="line"),dict(subset="all"),
                       dict(mapping="symmetric"),dict(every=2)):
                with self.assertRaises(ValueError):
                    replace(p,**kw)


if __name__=="__main__":
    unittest.main()
