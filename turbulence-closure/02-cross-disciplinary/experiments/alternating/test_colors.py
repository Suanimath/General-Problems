"""Independent stress/Jacobian check, real-tile simulation and method identities."""
from dataclasses import replace
from fractions import Fraction
import unittest
import numpy as np
from design import Design,N,G,grid,FORMULAS,PADS,support,layout
from emit import emit
from direct_color import extension,stress,exact,reference,fixture,resize


def tile_oracle(w,p,c,z,f):
    """Exercise the exact integer maps used by populate and selected on the CPU."""
    m=p.width
    address,route,inputs,outputs=layout(p)
    x,y,_,iq=grid(G)[:4]
    v=resize(w*np.conj(f),G)+z
    v=np.stack([1j*x*iq*v,1j*y*iq*v])
    def read(a,k):
        b=a.reshape(2,-1)
        s=b.shape[1]
        a=b[:,k%s]
        return np.where(k<0,0.,np.where(k>=s,a.conj(),a))
    if p.tiles==2:
        a,b,d,e=[read(v,k) for k in address]
        r=inputs[0] if c else 1.
        y0=r*(a+b+(-1)**c*(d+e))
        y1=r*inputs[1]*(a-b-(-1)**c*(d-e))
        tiles=[y0,y1]
    else:
        tiles=[read(v,address[0])*(inputs[0].conj() if c else inputs[0])]
    records=[]
    for tile in tiles:
        np.testing.assert_allclose(tile[:,:,[0,m//2]],tile[:,(-np.arange(m))%m][:,:,[0,m//2]].conj(),
                                   rtol=1.e-14,atol=1.e-15)
        a,b=np.fft.irfft2(tile,norm="forward")
        t=np.fft.rfft2([a*a-b*b,a*b],norm="forward")
        x,y=grid(N)[:2]
        u,q=read(t,route)
        records.append(x*y*u+(y*y-x*x)*q)
    if p.tiles==2:
        return .5*(records[0]+records[1]*outputs[1].conj())*(outputs[0].conj() if c else 1.)*f
    return records[0]*(outputs[0] if c else outputs[0].conj())*f


def params(rule,**kwargs):
    return Design("line",144,folded=True,every=4,rule=rule,
                  mode="fixed" if rule=="full" else "alternate",**kwargs)


class Colors(unittest.TestCase):
    def test_proved_formula(self):
        from taps.formulas import METHODS
        for key,proof in (("cancel","cancel"),("second","double6"),
                          ("third","triple7"),("low","low9")):
            a,b=FORMULAS[key]
            for left,right in zip((a,b,-np.cumsum(a[:0:-1])[::-1]),
                                  METHODS[proof].floats(),strict=True):
                np.testing.assert_array_equal(left,right)

    def test_fft_maps(self):
        for rule in PADS:
            for aligned in (False,True):
                p=params(rule,aligned=aligned)
                for wave in (True,False):
                    w=fixture(N,512,int(wave))/grid(N)[-1]
                    z,f=extension(w,p)
                    values=[]
                    for c in (0,1):
                        y=tile_oracle(w,p,c,z,f)
                        exp=stress(w,p,c,z,f)
                        np.testing.assert_allclose(y,exp,rtol=1.e-11,atol=5.e-15)
                        values.append(y)
                    np.testing.assert_allclose(.5*(values[0]+values[1]),exact(w,p,z,f),
                                               rtol=1.e-11,atol=5.e-15)

    def test_folded_nyquists(self):
        w=np.zeros((N,N//2+1),complex)
        for k,j in ((24,0),(24,24),(24,-24),(16,-23),(17,29),(31,31),(1,1),(0,24)):
            w[j,k]=.34-.61j
        w[-24,0]=w[24,0].conj()
        z=np.zeros((G,G//2+1),complex)
        for k,j in ((32,0),(32,32),(32,-32),(32,1),(32,-2),(1,32),(1,-32),(0,32)):
            z[j,k]=.71+.22j
        z[-32,0]=z[32,0].conjugate()
        p=params("checker")
        a,b=[tile_oracle(w,p,c,z,1.) for c in (0,1)]
        g=exact(w,p,z,1.)
        np.testing.assert_allclose(.5*(a+b),g,rtol=1e-12,atol=1e-13)
        self.assertGreater(np.linalg.norm(a-b),.1)
        self.assertGreater(np.linalg.norm(g[:,24].imag),.001)

    def test_support(self):
        x,y=grid(N)[:2]
        for rule in PADS:
            p=params(rule)
            r=layout(p)[1]
            keep=(x**2+y**2<32.5**2)&(np.maximum(x,abs(y))<32)&(x**2+y**2>0)
            self.assertTrue((r[keep]>=0).all())
            self.assertTrue((r[N//2]<0).all() and (r[:,-1]<0).all())
            if rule.startswith("oct"):
                u,v=grid(G)[:2]
                self.assertLess(3*(u+abs(v))[support(p,u,v)].max(),2*p.width)

    def test_consistency(self):
        for key,(a,b) in FORMULAS.items():
            a,b=([Fraction(x) for x in h] for h in (a,b))
            self.assertEqual(sum(a),1)
            for r in range(1,5):
                self.assertEqual(sum(h*(-j)**r+r*k*(-j)**(r-1)
                                     for j,(h,k) in enumerate(zip(a,b))),1)
            for r in range({"wide":0,"cancel":1,"second":2,"third":3,"low":2}[key]):
                self.assertEqual(sum(k*j**r*(-1)**j for j,k in enumerate(b)),0)
            mat=np.roots([1.,*(-float(h) for h in a)])
            self.assertLess(max(abs(mat[abs(mat-1)>1e-6])),.9999)
            src=emit(key,48,2)
            self.assertIn(f"V[i+{len(a)-2}*n]=axpy(d,",src)
            self.assertIn(f"V[i+{len(a)-2}*n]=axpy(v,",src)
            self.assertIn(f"V[i+{len(a)-2}*n]={{}};",src)

    def test_cost(self):
        for key in FORMULAS:
            for style in ("alternate","average","fixed"):
                for rule in ("oct72","checker"):
                    p=replace(params(rule,formula=key),mode=style)
                    t=p.start
                    self.assertGreaterEqual(t,len(p.coefficients[0])-1)
                    self.assertEqual(t%4,0)
                    self.assertEqual(p.fft_count(N,0),0.)
                    adv,gates=p.calls(5)
                    self.assertEqual(adv,4*t*(1+(style!="fixed"))+(5*p.k-t)*(1+(style=="average")))
                    self.assertEqual(gates,4*t+(5*p.k-t)//4)
                    price=p.fft_count(N,5)
                    self.assertGreater(price,0.)
                    self.assertAlmostEqual(price,adv*4*p.tiles*(p.width/G)**2*
                                           np.log(p.width)/np.log(G)+gates*(2+4/G),places=10)
                    self.assertAlmostEqual(replace(p,folded=False).fft_count(N,5)-price,
                                           gates*(2.-4./G),places=10)

    def test_step_zero(self):
        x=np.zeros((N,N//2+1),complex)
        for key in FORMULAS:
            p=replace(params("checker",formula=key),k=16)
            states,requests=reference(p,x,15)
            self.assertEqual(requests,0)
            self.assertTrue(np.isfinite(states).all())
            self.assertGreater(np.linalg.norm(states[-1]),1.)
            # A forced flow from rest cannot pass a relative-to-initial energy test.
            with self.assertRaisesRegex(ArithmeticError,"100 times"):
                reference(p,x,16)
            from law import scalar,DT
            data=scalar("kf",N,p)
            f=grid(N)[-1]
            y=np.zeros_like(x)
            y[4,0]=y[-4,0]=-.5
            target=data.force/data.decay
            expected=(target+(y-target)*np.exp(-data.decay*DT["kf"]))*f
            numerical,_=reference(p,y*f,16)
            np.testing.assert_allclose(numerical[-1],expected,rtol=1.e-12,atol=2.e-14)

    def test_reject(self):
        for settings in (dict(rule="full"),dict(aligned=True),dict(mode="x"),dict(folded=True),
                         dict(mapping="symmetric"),dict(formula="x"),dict(rule="x")):
            with self.assertRaises(ValueError):
                Design("visible",144,**settings)


if __name__=="__main__":
    unittest.main()
