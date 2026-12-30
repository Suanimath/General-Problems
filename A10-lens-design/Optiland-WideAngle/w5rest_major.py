"""Unwrapped 20 lp/mm phase upper bound for the physically sampled merit.

An auxiliary angle delta is fixed at a stage boundary. Zero delta gives a
global unwrapped phase model. Choosing the current phase relative to the
registered complex OTF makes the bound tangent, including weight and lag
derivatives. Scores accepted for ranking use the original complex OTF only.
"""
from w5rest_solver import Task,Budget,Timeout
from w5rest_trace import Kernel,lag
from w5rest_chart import ROOT,Anchor,put
from w5rest_carry import carry,start
from w5rest_bench import Candidate
from optimize import D,cat,du_nodes,convert,grid,wl
import numpy as np,os,sys
from time import monotonic
from contextlib import contextmanager
# Shared overlap, registration, amplitude, chief-sphere and weight equations
# from optimize.otf. A counted raw ray function is passed in explicitly.
def pupil_terms(raw,a,slot,indices,absorb,pr,fields,n,m,freq=20.,energy_weights=None):
 rays=pr[:,:,0,:6]
 # shape (field, wavelength, orientation, quadrature)
 sign=np.array([0.,1.])[:,None];coeff=1.-sign
 mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
 du=mt[:,:,None,None]*coeff+ms[:,:,None,None]*sign
 f=(freq*wl[None,:,None,None])/du
 N=int(os.getenv('WIDE_DISCRETE','0'))
 if N:
  from discrete import compressed
  vx,vy,weights,deriv=compressed(f.v[...,0],N,n,m)
  zeros=np.broadcast_to(np.zeros(f.j.shape[-1]),vx.shape+(f.j.shape[-1],))
  px=D(vx,zeros);py=D(vy,zeros)
  w=D(weights,deriv[...,None]*f.j)
 else:
  along,across,w=du_nodes(f,n,m)
  # left point and right point, oriented along the pupil lag
  S=np.array([-1.,1.])[:,None];x=along[:,:,:,None,:]+f[:,:,:,None,:]*S
  y=across[:,:,:,None,:]
  px=x*sign[:,None,:]+y*coeff[:,None,:];py=x*coeff[:,None,:]+y*sign[:,None,:]
 pupil=np.stack([px.v,py.v],axis=-1)
 q=pupil.reshape(len(fields),3,-1,2);r=[]
 for k,theta in enumerate(fields):
  r.append([raw(a.v,slot,indices[t],absorb[t],theta,q[k,t],6) for t in range(3)])
 z=np.array(r).reshape(px.v.shape+(6,-1))
 h=convert(z,a);h.j+=z[...,35,None]*px.j[...,None,:]+z[...,36,None]*py.j[...,None,:]
 ref=rays[:,:,None,None,None,:]
 X=h[...,0]-ref[...,0];Y=h[...,1]-ref[...,1]
 dot=X*h[...,2]+Y*h[...,3]
 R=(a[39]*a[39]+ref[...,1]*ref[...,1]).sqrt()
 rad=(X*X+Y*Y-dot*dot)/R
 opd=h[...,4]-ref[...,4]-dot+rad/(1.+(1.-rad/R).sqrt())
 p=(opd[:,:,:,0,:]-opd[:,:,:,1,:])*(2*np.pi/wl[None,:,None,None])
 p=p-(rays[:,:,1]-rays[:,1:2,1])[:,:,None,None]*coeff*(2*np.pi*freq)
 # Detected-energy normalization by a separate fixed disk quadrature.
 den=pr[:,:,5:,5];weights=grid(1)[1:-3,2] if energy_weights is None else energy_weights
 amp=(den*2.).exp()*weights;energy=amp.sum(2)[:,:,None,None]
 W=w*(h[:,:,:,0,:,5]+h[:,:,:,1,:,5]).exp()/energy/3.
 return W,p
def reduce(v):return v.sum(3).sum(1)
def value(W,p):
    re=reduce(W*p.cos());im=reduce(W*p.sin())
    mag=(re*re+im*im).sqrt()
    return mag,np.arctan2(im.v,re.v)
def upper(W,p,delta):
    # For every real x and delta,
    # 2(1-cos x) <= (x-delta+sin delta)^2 + (1-cos delta)^2.
    B=reduce(W)
    if np.any(B.v>1.+1.e-12) or np.any(B.v<=0.) or np.any(W.v<=0.):raise ArithmeticError('invalid measure')
    z=p+np.sin(delta)-delta
    shift=reduce(W*z)/B
    u=z-shift[:,None,:,None]
    v=1.-np.cos(delta)
    V=reduce(W*(u*u+v*v))
    A=1.-B
    y=(W*(A+.25*V)[:,None,:,None]).sqrt()
    return cat([A,y*u,y*v]),A+.5*V
class Potential:
    def __init__(self,K,weight=0.,live=False):
        assert 0.<=weight<=1.
        self.raw=K.raw;self.weight=weight;self.live=live
        self.delta=None
        self.calls=0
        self.first=None;self.last=None
        self.low=np.inf;self.high=-np.inf
    def __call__(self,*args,**kwargs):
        W,p=pupil_terms(self.raw,*args,**kwargs)
        M,phase=value(W,p)
        if self.delta is None or self.live:
            self.delta=(p.v-phase[:,None,:,None])*self.weight
        r,u=upper(W,p,self.delta)
        score=float(np.mean((1.-M.v)**2))
        cost=float(np.mean(u.v**2))
        d=cost-score
        if d<-2.e-12 or abs(lag.val(r)-cost)>2.e-11*(1.+cost):raise AssertionError((score,cost,lag.val(r)))
        self.last=dict(score=score,bound=cost,margin=d)
        self.calls+=1
        if self.first is None:self.first=self.last
        self.low=min(self.low,d);self.high=max(self.high,d)
        return r,M
    def log(self):
        return dict(beta=self.weight,live=self.live,calls=self.calls,initial=self.first,last=self.last,
                  least=self.low if self.calls else None,largest=self.high if self.calls else None)
@contextmanager
def use(K,weight=0.,live=False):
    current=K.otf
    p=Potential(K,weight,live)
    K.otf=p
    try:yield p
    finally:K.otf=current

def validate(key='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    K=Kernel()
    w=Budget(18.)
    b=Anchor(key);x=np.r_[b.z['z'],b.z['efl'],b.z['fno']]
    tests=[Candidate(x,b.ids,(3,),{},[]),start(carry(),'inverse')]
    doc=[];rng=np.random.default_rng(8457)
    for i,q in enumerate(tests):
        job=Task(K,w,q.x,q.I,q.c)
        for n,m,disk in ((4,5,0),(5,6,256)):
            r,g,M=lag.state(job,q.x,n,m,disk)
            score=lag.val(r)
            with use(K,1.) as p:
                z,a,V=lag.state(job,q.x,n,m,disk)
                err=float(max(abs(lag.val(z)-score),np.max(abs(V.v-M.v))))
                grad=float(np.max(abs(.25*(z.v@z.j-r.v@r.j))))
                assert err<1.e-11 and grad<1.e-6,(err,grad)
                d=rng.normal(size=35);d[33:]=0.;d/=np.linalg.norm(d)
                h=2.e-7
                left=job.evaluate(q.x-h*d,n,m)[0];right=job.evaluate(q.x+h*d,n,m)[0]
                slope=float(abs((lag.val(right)-lag.val(left))/(2.*h)-.25*z.v@(z.j@d)))
                assert slope<8.e-5,(slope,grad)
                t=p.log()
            with use(K,0.) as plain:
                u,_,_=lag.state(job,q.x,n,m,disk)
                margin=lag.val(u)-score
                assert margin>=-2.e-12
            row=dict(candidate=i,n=n,m=m,disk=disk,score=score,unwrapped=lag.val(u),error=err,
                    grad=grad,slope=slope,tangent=t)
            print('major',i,n,m,disk,score,lag.val(u),err,grad,slope,flush=True)
            doc.append(row)
    put(ROOT/(key+'_major.json'),dict(rows=doc,cost=w.elapsed(),wall=monotonic()-w.wall,rays=K.drain(),stats=w.stats))
if __name__=='__main__':validate(*sys.argv[1:])
