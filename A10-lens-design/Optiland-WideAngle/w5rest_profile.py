"""Precondition a catalogue/shape change by an isotropic pupil derivative.

For fixed stop position (x,y), Snell requires equality of optical tangential
momenta on the sphere. The rear system is shot to a prescribed common sensor
point, producing the true inverse map and image derivative. The loss used
here estimates a first-order aperture term and a second-order phase term.
Neither is accepted as the final OTF score.
"""
from dataclasses import dataclass
from collections import Counter
import numpy as np,sys,os
from w5rest_chart import Anchor,N,ABS,VALID,NAMES,INDEX,ROOT,put
from w5rest_generator import near
from w5rest_factor import Factor
from w5rest_trace import Kernel,physical_config,normalized
from w5rest_solver import Budget,partition,robust,Timeout
from w5rest_momentum import shoot,Basis,drain
from w5rest_match import radial
def sag(c,r):
    return c*r*r/(1.+np.sqrt(1.-(c*r)**2))

def envelope(a,radii,c,basis,delta):
    # At each shared face all cemented elements use the same physical blank.
    r=radii*1.00001+.00012
    for group in partition(c):r[group]=np.max(r[group])
    cap=np.abs(a[:16])*r
    if np.max(cap)>=.99999996:raise ArithmeticError('cap')
    i=np.array([k for k in range(15)if (k+1)/2 not in c],int)
    t=a[16+i]
    common=np.minimum(r[i],r[i+1])
    edge=t+sag(a[i+1],common)-sag(a[i],common)
    d=(delta[1:,1,0,1]+basis.sensor[1:,0,0,1])/(basis.anchor.z['efl']*np.tan(np.deg2rad(basis.fields[1:])))-1.
    return np.r_[t-np.where(i%2,.0003,2.00006),edge-np.where(i%2,.0003,1.00006),.999954-cap,
                 .019992-d,.019992+d]

def optical(P,L,R,delta,factor=1.):
    nr=(len(P)-1)//2
    w=radial(nr)
    weight=np.exp(-L[...,2]-R[...,2])
    energy=weight@w
    arc=abs(P[1:nr+1])
    rim=weight[...,1:nr+1]@arc/arc.sum(0)
    width=np.stack((R[...,1+nr//2,6]-R[...,1,6],R[...,1+3*nr//4,7]-R[...,1+nr//4,7]),-1)
    if np.min(width)<.05 or energy.min()<1.e-8:raise ArithmeticError('band')
    bands=(4.*20.*np.array([.0004861327,.0005875618,.0006562725])/np.pi)[:,None]/width
    area=(bands*rim/energy[...,None]).mean(1)
    q=weight*w/energy[...,None]/3.
    phase=2.*np.pi*20.*delta*factor
    mu=(phase*q[...,None]).sum((1,2))
    phase-=mu[:,None,None,:]
    var=(phase**2*q[...,None]).sum((1,2))
    r=phase*np.sqrt(q[...,None]*(area+.25*var)[:,None,None,:])
    res=np.r_[area.ravel(),r.ravel()]/np.sqrt(8.)
    return res,area,var,float(energy.min())

@dataclass
class Event:
    x:np.ndarray
    a:np.ndarray
    I:np.ndarray
    contacts:tuple
    residual:np.ndarray
    g:np.ndarray
    area:np.ndarray
    var:np.ndarray
    transmission:float
    def loss(self):return float(self.residual@self.residual)
    def merit(self):
        v=np.maximum(-self.g,0.)
        return self.loss()+1.6*v.max()+.008*v.sum()
    def log(self):
        area=float(np.mean(np.square(self.area)))
        return dict(loss=self.loss(),merit=self.merit(),area=area,phase=self.loss()-area,
                    min_margin=float(self.g.min()),transmission=self.transmission)

class Profile:
    def __init__(self,basis,w):
        self.b=basis
        self.f=Factor(basis.anchor)
        self.w=w
        self.contact=(3,)
        self.edges=None
        self.phi=1.
        self.weights=radial(basis.ring)
        self.chart=None
    def sample(self,x,I,contacts=(3,)):
        w=self.w;w.check();w.stats['profile_calls']+=1
        with np.errstate(all='raise',under='ignore'):
            a=self.f.produce(x,I,contacts=contacts)
            if not (3.<a[32]<6.):raise ArithmeticError('stop')
            b=self.b
            front,hL=shoot(0,a,I,contacts,b.left)
            back,hR=shoot(1,a,I,contacts,b.right)
            J=back[...,10:14].reshape(back.shape[:-1]+(2,2))
            dp=front[...,:2]-back[...,:2]
            delta=np.einsum('...ij,...j->...i',J,dp)
            r,area,var,T=optical(b.P,front,back,delta,self.phi)
            g=envelope(a,np.maximum(hL,hR),contacts,b,delta)
            if min(front[...,9].min(),back[...,9].min())<.05:raise ArithmeticError('grazing')
            return Event(x,a,I,contacts,r,g,area,var,T)
    def tryone(self,x,I,c=(3,)):
        try:return self.sample(x,I,c)
        except (ValueError,ArithmeticError) as e:
            self.w.stats['profile_invalid']+=1
            self.w.stats['invalid_'+str(e.args[0])[:22]]+=1
            return None
    def jac(self,q,ids=None,both=False):
        self.w.stats['profile_jacobians']+=1
        ids=np.arange(25) if ids is None else ids
        step=5.e-6
        J=np.zeros((len(q.residual)+len(q.g),25))
        ref=np.r_[q.residual,q.g]
        for j in ids:
            x=q.x.copy();x[j]+=step
            up=self.tryone(x,q.I,q.contacts)
            if up is None or both:
                x[j]-=2.*step
                low=self.tryone(x,q.I,q.contacts)
            else:low=None
            if up is None and low is None:continue
            p=np.r_[up.residual,up.g] if up else ref
            n=np.r_[low.residual,low.g] if low else ref
            J[:,j]=(p-n)/(step*(1.+int(both and low is not None and up is not None)))
        return J[:len(q.residual)],J[len(q.residual):]
    def solve(self,q,steps,ridge=1.e-5,fixed=None,stepmax=.5):
        cur=q
        for it in range(steps):
            J,A=fixed if fixed is not None else self.jac(cur)
            g=cur.g
            H=2.*J.T@J;v=2.*J.T@cur.residual
            move=False
            for retry in range(4):
                try:dx,_=robust(H+ridge*np.eye(25),v,g,A)
                except np.linalg.LinAlgError:break
                z=max(abs(dx))
                if z>stepmax and retry<3:
                    ridge*=min(100.,max(z/stepmax,2.));continue
                for beta in (1.,.5,.2,.075):
                    nxt=self.tryone(cur.x+dx*beta,cur.I,cur.contacts)
                    if nxt is not None and nxt.merit()<cur.merit():
                        cur=nxt;move=True
                        self.w.stats['profile_steps']+=1
                        ridge=max(ridge*.35,3.e-10)
                        break
                if move:break
                ridge*=8.
            if not move:break
        return cur
    def target(self,x,I,c):
        """Predict an index-compensating coordinate retraction.

        The metric compares actual power of each air-reference surface,
        reduced propagation and the on-axis E3 entrance footprint. A first
        iterate pushes the regenerated seed toward the same operator.
        """
        a,J=self.f.station(x,I,c)
        g=N[I,1];g0=N[self.b.I,1]
        beta=np.r_[np.repeat((g-1.)/(g0-1.),2)*100.,np.ones(16)]
        beta[16:32:2]=g0/g
        H=J[:32]*beta[:,None]
        b=a[:32]*beta-self.b.a[:32]*np.r_[np.ones(16)*100.,np.ones(16)]
        d=np.linalg.solve(H.T@H+.015*np.eye(25),-H.T@b)
        return x+d
    def init(self,I,c=(3,),x=None):
        x=np.zeros(25) if x is None else x.copy()
        first=self.tryone(x,I,c)
        if first and first.merit()<.025:return first
        best=first
        for j in range(3):
            self.w.check()
            try:x=self.target(x,I,c)
            except (np.linalg.LinAlgError,ArithmeticError):break
            trial=self.tryone(x,I,c)
            if trial and (not best or trial.merit()<best.merit()):best=trial
            if best and best.merit()<.025:break
        return best

def validate(src='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    k=Kernel();drain();w=Budget(30.)
    base=Anchor(src);I=base.ids
    b=Basis(base,k,4)
    p=Profile(b,w)
    q=p.sample(np.zeros(25),I)
    J,A=p.jac(q,both=True)
    v=np.random.default_rng(721).normal(size=25);v/=np.linalg.norm(v)
    e=1.e-5
    lo=p.sample(-e*v,I)
    hi=p.sample(e*v,I)
    d=float(abs((hi.loss()-lo.loss())/(2.*e)-2.*q.residual@(J@v)))
    dq=float(abs((hi.g-lo.g)/(2.*e)-A@v).max())
    assert d<1.e-5 and dq<1.e-3,(d,dq)
    print('gradient',d,dq,'initial',q.log(),flush=True)
    records=[]
    cases=[(None,(3,)),('CDGM:D-ZK79',(3,5)),('SUMITA:K-LaFK58',(3,5)),
           ('CDGM:D-ZPK1A-25',(3,5))]
    for name,c in cases:
        ids=I.copy()
        if name:ids[5]=INDEX[name]
        out=dict(glass6=name,contacts=list(c))
        s=p.init(ids,c)
        if s is not None:
            out['start']=s.log()
            final=p.solve(s,6)
            out['final']=final.log();out['x']=final.x.tolist()
        print({u:v for u,v in out.items()if u!='x'},flush=True)
        records.append(out)
    n=k.drain();n.update(drain())
    put(ROOT/(src+'_profile.json'),dict(calls=n,stats=w.stats,tests=records,difference=[d,dq],cpu=w.elapsed()))
if __name__=='__main__':validate(*sys.argv[1:])
