"""Algebra and synthetic fields only. Use preexisting six-resolution calibration summaries."""
from contextlib import contextmanager
from dataclasses import replace
import unittest
import numpy as np
import storage as s
import config
from reference_flow import bracket,reference
from direct import fixture,diagnostic
from line_model import Shells


@contextmanager
def fixture_models():
    models={}
    with np.load(s.BASE/"development"/"visible.npz",allow_pickle=False) as z:
        for key,n in (("kf",64),("case1",128)):
            models[key,n]=s.estimate(*(z[f"{key}_{n}_{kind}"].mean(axis=0)
                 for kind in ("power","action")),s.NU[key])
    def samples(key,n):
        return models[key,n][:2]
    def closure(key,n,mode):
        return models[key,n][-1][mode]
    with s.bind(s,data=samples),s.bind(config,coefficients=closure),s.physical():
        yield models


def proposal(mode="radial",k=80):
    return s.Inertia("flux",k,.145,scheme="wide4",mode=mode)


class TestStorage(unittest.TestCase):
    def test_variational_projection(self):
        rng=np.random.default_rng(627)
        w=rng.normal(size=300)+1j*rng.normal(size=300)
        v=rng.normal(size=300)+1j*rng.normal(size=300)
        w[0]=0.
        eps=np.geomspace(1.e-5,1.e2,len(v))
        mu=rng.random(len(v))*10
        m=abs(w)**2
        y=s.correct(w,v,mu,eps)
        self.assertEqual(y[0],v[0])
        rate=(w.conj()*y)
        required=w.conj()*v
        np.testing.assert_allclose(rate.imag,required.imag,atol=3.e-15)
        dp=1.+mu*m*(m+2*eps)/(m+eps)**2
        np.testing.assert_allclose(dp*rate.real,required.real,atol=4.e-14)
        explicit=v-w*(mu*(m+2*eps)*required.real/((m+eps)**2+mu*m*(m+2*eps)))
        np.testing.assert_allclose(y,explicit,atol=2.e-15)
        self.assertTrue(np.all(abs(y)<=abs(v)+2.e-15))
        for r in [.0,.01,.6,.95,1.]:
            self.assertTrue(np.all(s.energy(r*m,mu,eps)<=r*s.energy(m,mu,eps)*(1.+5.e-15)))

    def test_derivative(self):
        for k in (8,32,64):
            chain=Shells(.19,1.2,.001,k)
            y,c,m=s.moments(chain)
            self.assertTrue(c>0 and c/(chain.g(k-1)-y)<m/c)
            h=1.e-4
            plus,minus=[replace(chain,drag=.1+a*h).exact()[0] for a in (1,-1)]
            self.assertAlmostEqual((plus-minus)/(4*h)/c,1.,6)
            self.assertAlmostEqual(-(plus+minus-2*y)/(8*h*h)/m,1.,4)

    def test_development_identity(self):
        with fixture_models() as dev:
            for key,target in [(("kf",64),54.87952149373974),
                               (("case1",128),408.2963387777194)]:
                speed,mu,props,vs=dev[key]
                self.assertAlmostEqual(props[1],target,9)
                self.assertEqual(np.count_nonzero(mu),key[1]//8)
                self.assertLess(float(vs["paired"][2]),0.)
                self.assertEqual(float(mu[2]),0.)
                for mode in (*s.MASS,*s.RADIAL):
                    p=proposal(mode,112)
                    op,table=s.table(*key,p)
                    self.assertGreater(op.fade,0.)
                    self.assertLess(op.fade,1.)
                    self.assertTrue(np.all(table[7][op.force!=0]==0))
                    if mode in s.MASS:
                        self.assertFalse(np.any(table[7]))
                    if mode=="mass":
                        self.assertLess(float(op.clock.min()),1./(1.+mu.max())+1.e-13)

    def test_neutral_direction(self):
        with fixture_models():
            for n in (64,128):
                w=fixture(n,n)
                x,y,q,iq=s.grid(n)[:4]
                v=bracket(w)
                for c in (1.,iq):
                    self.assertLess(abs((c*(1.+(x>0))*w.conj()*v).real.sum()),1.e-12)

    def test_matches_limit(self):
        with fixture_models():
            x=fixture(64,474)
            p=proposal(k=80)
            baseline=s.Cascade("flux",80,.145,scheme="wide4")
            ref,_=diagnostic("kf",baseline,x,12)
            y,_=reference("kf",replace(p,magnitude=1.e-12),x,12)
            self.assertLess(np.linalg.norm(y-ref)/np.linalg.norm(ref),1.e-11)
            for method in (s.Smag("jh",80,.145,scheme="wide4"),p,replace(p,mode="merged")):
                out,events=reference("kf",method,x,12)
                self.assertEqual(events,0)
                self.assertTrue(np.isfinite(out).all())

    def test_bad_configs(self):
        p=proposal()
        for opts in [dict(mode="osc"),dict(fraction=0.),dict(magnitude=-.25),
                     dict(mapping="symmetric"),dict(profile="outward")]:
            with self.assertRaises(ValueError):
                replace(p,**opts)
        self.assertAlmostEqual(s.jhs_amplitude(2.),.24825659794945,13)
        with self.assertRaises(ValueError):
            s.Smag("jh",80,.145,scheme="wide4",A=1.63)

    def test_pressure_projection(self):
        w=8*fixture(64,11)
        with fixture_models():
            for p in (proposal(),s.Smag("jh",80,.145,scheme="wide4")):
                _,hits=reference("kf",p,w,12)
                self.assertEqual(hits,6)

    def test_panel(self):
        import roster_tail as prior
        import verify_device
        m=config.options()
        old=prior.configure({k:m[v["tag"]] for k,v in config.choose([]).items()})
        with s.bind(s,previous=lambda:(old,None)):
            jobs=s.choose()
            self.assertEqual(len(jobs),40)
            self.assertEqual(len(verify_device.targets(jobs)),36)
            for n in ("jhs22","eki","radial","remainder","twin_jh","ladder"):
                j=jobs[n]
                self.assertEqual(j.work(64,499),4*(j.steps(499)+18))


if __name__=="__main__":
    unittest.main()
