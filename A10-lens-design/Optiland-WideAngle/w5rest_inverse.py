"""Full-aperture reverse matching of E1-E3 at a fixed real spherical stop.

The position at the stop and the desired E3 incidence are specified. A
candidate then determines its own entrance ray. Exact agreement of the
incoming direction is sufficient to recover the desired post-stop ray:
the entrance height is free for a plane wave. All proposed designs still
require forward aiming and official physical checks.
"""
from w5rest_chart import Anchor,ROOT,N,NAMES,INDEX,ABS,VALID,put,read
from w5rest_trace import Kernel,normalized,physical_config
from w5rest_momentum import Basis,snell,drain
from w5rest_factor import Factor,matrix
from w5rest_match import radial
from w5rest_abs import GREY,front
from w5rest_solver import Budget,robust,Timeout
from w5rest_profile import sag
from w5rest_bench import Candidate
from w5rest_carry import sample
from time import process_time,monotonic
import numpy as np,sys,os
from dataclasses import dataclass
def sum3(a):return a.sum(-1)
def trace(a,n,Q,V):
    """Stacked reciprocal rays. All operations are holomorphic inside each valid branch."""
    assert a.ndim==2 and Q.shape[-1]==V.shape[-1]==3
    x=Q;u=V
    prev=n[:,2]
    rim=[];safe=[];traversal=[];beam=[]
    for j in range(4,-1,-1):
        x=x+np.array([0.,0.,1.])*a[:,16+j,None,None]
        c=a[:,j,None]
        b=u[...,2]-c*sum3(x*u)
        h=x[...,2]-.5*c*sum3(x*x)
        ca=np.sqrt(b*b+2.*c*h)
        L=2.*h/(b+ca)
        x=x-L[...,None]*u
        norm=np.array([0.,0.,1.])-x*c[...,None]
        ni=n[:,j//2] if j%2 else 1.
        ratio=prev/ni
        cb=np.sqrt(1.-ratio*ratio*(1.-ca*ca))
        u=ratio[...,None]*u+(cb-ratio*ca)[...,None]*norm
        safe.extend((ca.real,cb.real,u[...,2].real,norm[...,2].real,L.real))
        traversal.append(L)
        rim.append(sum3(x[...,:2]**2))
        prev=ni
    return u[...,:2],np.stack(rim[::-1],1),np.min(np.stack(safe),axis=(0,2)),np.stack(traversal[::-1],1)
@dataclass
class State:
    x:np.ndarray
    I:np.ndarray
    a:np.ndarray
    residual:np.ndarray
    g:np.ndarray
    J:np.ndarray
    A:np.ndarray
    def loss(self):return float(self.residual@self.residual)
    def merit(self):
        s=np.minimum(self.g,0.)
        return self.loss()+.35*abs(s).max()+.01*abs(s).sum()
    def display(self):
        return dict(inverse_mm=float(np.linalg.norm(self.residual)),slack=float(self.g.min()),merit=self.merit())
class Inverse:
    use=np.array([0,2,9,10,11,12])
    def __init__(self,b,w):
        self.b=b
        self.w=w
        self.f=Factor(b.anchor)
        al=b.left.reshape(-1,8)
        P=al[:,:2]
        self.wi=al[:,2].astype(int)
        self.theta=al[:,3]
        self.target=np.column_stack([np.zeros(len(P)),np.sin(self.theta)])
        self.weight=np.tile(radial(b.ring),12)
        R=b.a[32];k=b.a[5]
        pos=P*R
        Q=np.column_stack([pos,sag(k,np.linalg.norm(pos,axis=1))])
        self.Q=Q
        self.P=P
        self.n=N[b.I]
        self.F=b.front[...,6:8].reshape(-1,2)
        self.V=np.column_stack([self.F,np.sqrt(1.-sum3(self.F*self.F))])
        self.h=self.b.front[...,:2].reshape(-1,2)
        self.sights=np.array([np.ravel_multi_index((3,1,0),b.front.shape[:3]),
                              np.ravel_multi_index((3,0,1+b.ring*3//4),b.front.shape[:3])])
        self.J=b.true[...,10:14].reshape(-1,2,2)
        # Angular response for each field and wavelength. Vary the incoming
        # tangential wavevector on the physical sphere, using complex steps.
        D=[]
        for j in range(2):
            h=self.h+np.eye(2)[j]*1.e-24j
            U=snell(h,self.P,R,k,self.n[2,self.wi,None])
            V=np.column_stack([U,np.sqrt(1.-sum3(U*U))])
            y=self.shoot(b.a[None,:],b.I[None,:],V=V)[0][0]
            D.append(y.imag*1.e24)
        A=np.stack(D,-1)
        self.transfer=-self.J@np.linalg.inv(A)
        self.base_delta=b.dtarget.reshape(-1,2)
        self.col=np.r_[0,1,2,3]
        self.reg=.00000006
        self.plane=0.
    def shoot(self,a,I,subset=None,V=None):
        self.w.check()
        sel=slice(None) if subset is None else subset
        vel=self.V if V is None else V
        n=N[I[:,:3]][:,:,self.wi[sel]]
        self.w.stats['inverse_started']+=len(a)*len(self.Q[sel])
        out=trace(a,n,self.Q[sel],vel[sel])
        self.w.stats['inverse_completed']+=int(np.sum(out[2]>0.))*len(self.Q[sel])
        return out
    def anchors(self,ls=None,nit=7,t1=2.00006):
        # Match specifically the d chief and the F meridional ray that
        # sets the common E3/E4 sphere margin. The d transfer is exact.
        ls=VALID if ls is None else ls
        m=N[ls,1]
        I=np.broadcast_to(self.b.I,(len(m),8)).copy()
        I[:,0]=GREY;I[:,1]=ls
        y=np.column_stack([np.full(len(m),.0654),np.full(len(m),3.89)])
        scale=np.array([.005,.35])
        J=np.zeros((len(m),2,2))
        def read(z):
            a=front(self.b.anchor,m,z[:,0],t1,z[:,1])
            r,_,s,_=self.shoot(a,I,self.sights)
            return a,r[...,1]-self.target[self.sights,1],s
        self.w.stats['generated']+=len(ls)
        with np.errstate(all='ignore'):
            for it in range(nit):
                a,r,s=read(y)
                for j in range(2):
                    yc=y.astype(complex);yc[:,j]+=1.e-24j*scale[j]
                    J[:,:,j]=read(yc)[1].imag*1.e24
                # Do not trust complex continuation across a failed ray.
                good=(s>0.)&np.isfinite(J).all((1,2))&np.isfinite(r).all(1)
                d=J[:,0,0]*J[:,1,1]-J[:,1,0]*J[:,0,1]
                inc=np.stack((J[:,0,1]*r[:,1]-J[:,1,1]*r[:,0],J[:,1,0]*r[:,0]-J[:,0,0]*r[:,1]),1)/d[:,None]
                good&=np.isfinite(inc).all(1)
                inc/=np.maximum(1.,np.max(abs(inc),axis=1))[:,None]
                y[good]+=scale*inc[good]
                self.w.stats['newton_rows']+=int(good.sum())
            a,r,s=read(y)
            good=(s>0.)&(np.max(abs(r),axis=1)<1.e-9)
            self.w.stats['exact_pair']+=int(good.sum())
            good&=(a[:,18]>2.)&(a[:,17]>.0003)&(np.max(abs(a[:,:4])*self.b.anchor.r[:2].repeat(2),1)<1.04)
            self.w.stats['loose_pair']+=int(good.sum())
        return a[good],I[good]
    def state(self,x,I,jac=False):
        self.w.check()
        df=np.eye(25)[self.use]*1.e-24j
        X=np.vstack([x,x+df]) if jac else x[None,:]
        self.w.stats['inverse_jacobians' if jac else 'inverse_calls']+=1
        with np.errstate(all='raise',under='ignore'):
            a=self.f.produce(X,I)
            u,r2,safe,L=self.shoot(a,np.broadcast_to(I,(len(a),8)))
            if not np.isfinite(safe).all() or np.min(safe)<=0.:raise ArithmeticError('path')
            err=u-self.target
            Xpred=np.matmul(self.transfer,err[...,None])[...,0]+self.plane*self.base_delta
            residual=(Xpred*np.sqrt(self.weight/12.)[:,None]).reshape(len(a),-1)
            # Preserve a single target sensor and the prescribed chief.
            # The residual is not recentered wavelength by wavelength.
            ii=np.argmax(r2[0].real,axis=-1)
            r=np.sqrt(r2[:,np.arange(5),ii])*1.00001+.00012
            r12=[]
            for j in (0,2):r12.extend([r[:,j+int(r[0,j].real<r[0,j+1].real)]]*2)
            radius=np.stack([*r12,r[:,4],r[:,4]],1)
            d=a[:,16:21];c=a[:,:6]
            r0=radius[:,np.r_[0:5]+(radius[0,1:].real<radius[0,:5].real).astype(int)]
            cap=c*radius
            if np.max(abs(cap[0,:5].real))>.99999:raise ArithmeticError('cap')
            # The final E3 cap belongs to the high-curvature shared stop.
            # The sag is real only inside its radius; reject exterior seeds
            # before forming a complex Jacobian.
            if cap[0,-1].real>=1.:raise ArithmeticError('E3')
            edge=d+sag(c[:,1:],r0)-sag(c[:,:5],r0)
            g=np.column_stack([d-[2.00006,.0003,2.00006,.0003,2.00006],
                               edge-[1.00006,.0003,1.00006,.0003,1.00006],.999954-cap,.999954+cap])
            J=residual[1:].imag.T*1.e24;A=g[1:].imag.T*1.e24
            if not (np.isfinite(residual).all() and np.isfinite(g).all()):raise ArithmeticError('nonfinite')
            return State(x.copy(),I.copy(),a[0].real.copy(),residual[0].real.copy(),g[0].real.copy(),J,A)
    def attempt(self,x,I,jac=False):
        try:return self.state(x,I,jac)
        except (ValueError,ArithmeticError):
            self.w.stats['inverse_invalid']+=1
            return None
    def solve(self,s,steps=15,ridge=1.e-6):
        for _ in range(steps):
            cur=self.attempt(s.x,s.I,True)
            if cur is None:break
            J,A=cur.J,cur.A
            H=2.*J.T@J;c=2.*J.T@cur.residual
            move=False
            for retry in range(4):
                dx,_=robust(H+ridge*np.eye(len(c)),c,cur.g,A)
                r=abs(dx).max()
                if r>.65 and retry<3:
                    ridge*=max(2.,r/.65)
                    continue
                for beta in (1.,.5,.25,.1):
                    x=s.x.copy();x[self.use]+=beta*dx
                    t=self.attempt(x,s.I)
                    if t and t.merit()<s.merit()-1.e-14:
                        s=t;move=True
                        self.w.stats['inverse_steps']+=1
                        ridge=max(ridge*.35,1.e-10)
                        break
                if move:break
                ridge*=8.
            if not move:break
        return s
def validate(src='s4ash',tag='inverse',n='6'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    K=Kernel();drain()
    w=Budget(55.)
    b=Basis(Anchor(src),K,4)
    z=Inverse(b,w)
    s0=z.state(np.zeros(25),b.I,True)
    assert np.max(abs(s0.residual))<2.e-10
    v=np.random.default_rng(63414).normal(size=6);v/=np.linalg.norm(v)
    d=1.e-6*np.eye(25)[z.use].T@v
    s1=z.state(d,b.I);s2=z.state(-d,b.I)
    de=float(np.max(abs((s1.residual-s2.residual)/2.e-6-s0.J@v)))
    dg=float(np.max(abs((s1.g-s2.g)/2.e-6-s0.A@v)))
    assert de<1.e-5 and dg<2.e-4,(de,dg)
    print('derivative',de,dg,flush=True)
    a,I=z.anchors()
    k=np.flatnonzero(I[:,1]==INDEX['OHARA:S-NBH55'])
    assert len(k)==1
    q=read(ROOT/'s4ash_reverse.json')
    err=float(np.max(abs(a[k[0],:4]-q['front'])))
    assert err<1.e-8,err
    e=float(np.max(abs(matrix(a,N[I,1],0,16)-z.f.target)))
    assert e<1.e-9,e
    starts=[]
    for x,L in zip(a,I):
        s=z.attempt(z.f.invert(x,L),L)
        if s is not None:starts.append(s)
    starts.sort(key=lambda m:m.merit())
    print('seed',err,e,len(starts),w.stats,flush=True)
    tests=[]
    for s in starts[:int(n)]:
        f=z.solve(s,20)
        t=dict(glass=NAMES[f.I[1]],before=s.display(),after=f.display(),initial=s.x.tolist(),x=f.x.tolist())
        try:t['profile']=sample(K,Candidate(normalized(f.a,f.I,b.anchor),f.I,(3,),{},[]))
        except (ArithmeticError,ValueError) as ex:t['failure']=repr(ex)
        tests.append(t)
        print(t['glass'],t['after'],t.get('profile',{}).get('total_rms_um'),t.get('failure'),flush=True)
    counts=K.drain();counts.update(drain())
    put(ROOT/(src+'_'+tag+'.json'),dict(method='reverse',err=[de,dg,err,e],rows=tests,stats=w.stats,
                 counts=counts,cpu=w.elapsed(),wall=monotonic()-w.wall))
if __name__=='__main__':validate(*sys.argv[1:])
