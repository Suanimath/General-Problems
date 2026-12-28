"""Optimize the 7 shapes at fixed focal length by complex-step differentiation.
All coordinates are in mm or mm^-1. Complex algebra is only used near a known
regular front-tangent solution. No absolute value in the analytic continuation.
"""
from fractions import Fraction as Fr
import json, os
from pathlib import Path
import numpy as np
from r2_path import grid
import base
from duty import pace


def read(path):
    return json.loads(Path(path).read_text())


def report(k):
    return read('models/'+k+'.report.json')


def exact(d):
    """Recover physical coordinates from the *re-opened* output, in rationals."""
    rows = d['prescription']['surfaces']
    assert len(rows) == 5 and rows[0]['radius_mm'] is None
    assert rows[0]['thickness_after_mm'] == 0 and rows[0]['clear_radius_mm'] == 6.25
    c = [1/Fr(s['radius_mm']) for s in rows[1:]]
    t = [Fr(s['thickness_after_mm']) for s in rows[1:]]
    n = [Fr(1)]
    for m in d['geometry']['elements']:
        n += [Fr(m['refractive_indices_FdC'][1]),Fr(1)]
    a,v = 1,0
    for j in range(4):
        v -= c[j]*(n[j+1]-n[j])*a
        if j<3:a += v*(t[j]/n[j+1])
    f = -1/v
    return c[:3] + t[:3] + [t[3]-a*f,f]


class Jet:
    def __init__(self,d,xp,frame,rings=16):
        self.xp = xp
        self.mat = xp.asarray(frame)
        self.n, self.nd = [1.], [1.]
        for m in d['geometry']['elements']:
            g=m['refractive_indices_FdC']
            self.n += [xp.asarray(g)[None,None,:,None],1.]
            self.nd += [g[1],1.]
        x,y,q = grid(rings,4*rings)
        self.p = xp.asarray(6.25*x),xp.asarray(6.25*y)
        self.weight = xp.asarray(q / np.sum(q) / 3.)
        theta = xp.asarray(np.deg2rad([0.,1.5,3.]))[None,:,None,None]
        self.ang = (xp.sin(theta),xp.cos(theta))

    def rays(self,xvec):
        xp = self.xp
        c,t = [],[]
        a,v = 1.,0.
        for j in range(3):
            c.append(xvec[:,j,None,None,None])
            t.append(xvec[:,j+3,None,None,None])
            v = v - c[j]*(self.nd[j+1]-self.nd[j])*a
            a = a + v*(t[j]/self.nd[j+1])
        f = xvec[:,7,None,None,None]
        c.append((v + 1./f)/(a*(1.-self.nd[3])))
        t.append(a*f+xvec[:,6,None,None,None])
        X,Y = self.p
        l = 0.
        m,w = self.ang
        for j in range(4):
            eta=self.n[j]/self.n[j+1]
            B=w-c[j]*(X*l+Y*m)
            rr=X*X+Y*Y
            inc=xp.sqrt(B*B-c[j]*c[j]*rr)
            L=c[j]*rr/(B+inc)
            x,y,h=X+l*L,Y+m*L,w*L
            K=xp.sqrt(1.-eta*eta*(1.-inc*inc))-eta*inc
            l,m,w=eta*l-K*c[j]*x,eta*m-K*c[j]*y,eta*w+K*(1.-c[j]*h)
            step=(t[j]-h)/w
            X,Y=x+l*step,y+m*step
            if xp is not np:pace(xp)
        return X,Y

    def score(self,xvec):
        X,Y = self.rays(xvec)
        X = X - (X*self.weight).sum(axis=(2,3),keepdims=True)
        Y = Y - (Y*self.weight).sum(axis=(2,3),keepdims=True)
        return ((X*X+Y*Y)*self.weight).sum(axis=(1,2,3))*(2500./3.)

    def gradients(self,x,delta=1.e-17):
        xp=self.xp
        p=xp.asarray(np.atleast_2d(x))
        result=self.score((p[:,None,:]+(1j*delta)*self.mat.T[None,:,:]).reshape(-1,8))
        if xp is not np:
            result=xp.asnumpy(result)
            pace(xp)
        return result.real[::8], result.imag.reshape(-1,8)/delta


def run(name='r3focus',orig='r2edge',margin=2.e-10):
    if os.getenv('DEVICE_RMS')=='gpu':
        import cupy as xp
        assert xp.cuda.Device(0).compute_capability
        print('GPU',xp.cuda.runtime.getDeviceProperties(0)['name'],'complex128')
    else:xp=np
    d=report(orig)
    B=np.array(read('runs/r2_certexact.json')['frame'])
    F=B[:,:7]
    x0=np.array(exact(d),dtype=float)
    X=x0.copy()
    X[7]=101.-margin
    J=Jet(d,xp,B)
    steps=[]
    def record(x,k,eps):
        val,gg=J.gradients(x,eps)
        dist=np.linalg.solve(B,x-x0)
        out=dict(position=dist.tolist(),rule_score=float(val[0]),gradient=gg[0].tolist(),
                 norm=float(np.linalg.norm(gg[0,:7])),h=eps,iteration=k)
        print('iteration',k,'objective',val[0],'grad',out['norm'],'df',gg[0,7])
        steps.append(out)
        return gg[0,:7]
    g=record(X,-1,1.e-17)
    for k,h in enumerate([3.e-7,1.e-7]):
        _,gr=J.gradients(np.vstack([X+F.T*h,X-F.T*h]))
        H=((gr[:7,:7]-gr[7:,:7])/(2.*h)).T
        E=(H+H.T)/2.
        print('spectrum',np.linalg.eigvalsh(E),'symmetry',np.linalg.norm(H-H.T))
        assert np.min(np.linalg.eigvalsh(E))>0.
        steps[-1]['hessian']=H.tolist()
        shift=np.linalg.solve(E,-g)
        X+=F@shift
        g=record(X,k,1.e-17)
    g2=record(X,2,1.e-15)
    assert np.linalg.norm(g-g2)<1.e-9
    z,i,s=base.load(orig)
    assert s==10
    z[:3]=100.*X[:3]
    z[3:6]=.1*X[3:6]
    z[6]=10.*X[6]
    z[8]=1.-margin
    rms,violation,state=base.measure(z,i,s,k=5,eps=0.)
    assert violation<=0. and state[8]==6.25 and state[9]<101.
    assert np.linalg.norm(g)<5.e-9
    base.save(name,z,i,s,5,0.)
    print('native',(rms/20.)**2,'constraint',violation,'efl',state[9])
    Path('runs/'+name+'_newton.json').write_text(json.dumps(dict(
        device=xp.__name__,type='complex128',initial=orig,goal_margin=margin,steps=steps),indent=2)+'\n')


if __name__=='__main__':run()

