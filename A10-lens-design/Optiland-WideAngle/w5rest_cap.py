"""Retraction onto a chosen E3/E4 spherical-stop boundary.

At the outer F-line meridional pupil point the first E3 intercept has
radius r=R+v_y*L. Invert this relation with a prescribed downstream ray
to propose an entrance curvature. Re-aim the actual front ray to replace
the proposal by its closest local physical root. Both reconstructions
are at fixed total d-line transfer and mechanical length. The optical
and mechanical constraints for *all* the other rays remain in force.
"""
from w5rest_chart import N,ABS,Anchor,ROOT,NAMES,VALID,INDEX,put
from w5rest_factor import Factor,matrix
from w5rest_momentum import Basis,shoot,snell,drain
from w5rest_profile import Profile,sag
from w5rest_trace import Kernel,normalized,physical_config
from w5rest_solver import Budget,Task,robust,Timeout
import numpy as np
import sys,os
from time import monotonic

class Rim:
    def __init__(self,p,c=(3,)):
        self.p=p;self.b=p.b;self.f=p.f;self.c=c
        assert 2 not in c
        self.i=3*self.b.ring//4+1
        self.F=(slice(-1,None),slice(0,1),slice(self.i,self.i+1))
        self.ray=self.b.left[self.F].copy().reshape((1,8))
        self.goal=self.b.true_rows[self.F].copy().reshape((1,8))
        assert np.max(abs(self.ray[0,:4]-[0.,-1.,0.,np.pi/6]))<1.e-13
        self.radius=shoot(0,self.b.a,self.b.I,(3,),self.ray)[1][4]
        self.k=self.b.a[5]
        self.cap=self.radius*self.k
        self.reserve=1.-self.cap
        self.N=N[self.b.I,1]
    def point(self,x,I):
        y=x.copy()
        # At fixed H, stop, axial lengths, rear catalogue and external
        # variables the entire rear subsystem is independent of c_E3.
        f=self.f;a=f.produce(x,I,contacts=self.c)
        c=a[5];R=a[32];r=self.cap/c
        if r<=R or c<=0.:raise ValueError('radius')
        back,h=shoot(1,a,I,self.c,self.goal)
        uv=snell(back[:,:2],self.ray[:,:2],R,c,N[I[2],0])[0]
        vz=np.sqrt(1.-uv@uv)
        if not (abs(uv[0])<1.e-10 and uv[1]>.05 and vz>.05):raise ArithmeticError('downstream')
        L=(r-R)/uv[1]
        z=a[20]+sag(c,R)-vz*L
        if not abs(z)<r:raise ArithmeticError('back cap')
        target=2.*z/(r*r+z*z)
        y[0]=(target-f.x0[0])/f.scales[0]
        return y,dict(reverse_c=float(target),target_chord=float(L),target_vy=float(uv[1]),
                      target_radius=float(r),stop_curvature=float(c),stop_radius=float(R))
    def at(self,x,I):
        self.p.w.check()
        a=self.f.produce(x,I,contacts=self.c)
        front,h=shoot(0,a,I,self.c,self.ray)
        v=front[0,6:8]
        if v[1]<.05:raise ArithmeticError('orientation')
        r=h[4];d=r*a[5]-self.cap
        L=(r-a[32])/v[1]
        return d,dict(ray_radius=float(r),chord=float(L),alphaL=float(ABS[I[2],0]*L),
                      vy=float(v[1]),c=float(a[4]),residual=float(d))
    def root(self,x,I,project=True):
        with np.errstate(all='raise',under='ignore'):
            if project:x,report=self.point(x,I)
            else:x=x.copy();report={}
            last=None
            for it in range(9):
                self.p.w.stats['cap_iterations']+=1
                a,extra=self.at(x,I)
                if abs(a)<1.e-10:
                    return x,dict(**report,**extra,iterations=it+1)
                if last is None:
                    e=1.e-4
                    z=x.copy();z[0]+=e
                    b=(self.at(z,I)[0]-a)/e
                else:b=(a-last[0])/(x[0]-last[1])
                if abs(b)<1.e-9:raise ArithmeticError('singular')
                last=a,x[0]
                x[0]-=np.clip(a/b,-1.45,1.45)
            raise ArithmeticError('cap nonconvergence')
    def start(self,dk,I):
        # Opposite powers of a common spherical interface. The shear is
        # chosen to preserve the virtual-air covector on *both* blocks,
        # to first order, in a least-squares sense.
        x=np.zeros(25)
        n=N[I,1];c=self.k+dk
        left=(n[2]-1.)*c-(self.N[2]-1.)*self.k
        right=(n[3]-1.)*c-(self.N[3]-1.)*self.k
        x[4]=dk/self.f.scales[4]
        x[5]=.5*(left+right)/self.f.scales[5]
        return x
    def sample(self,x,I,project=True):
        y,meta=self.root(x,I,project=project)
        q=self.p.sample(y,I,self.c)
        return q,meta
    def tangent(self,q,fix=(4,)):
        # Derivative of the retraction via the implicit-function theorem:
        # dx0/dx_i = -f_i/f_0, f=k*r-const. E4 tilt and stop shift stay
        # true free variables, while k is held only for the continuation.
        x=q.x
        ids=np.array([i for i in range(1,25) if i not in fix])
        eps=1.e-5
        w=np.zeros(25)
        for i in [0,*ids]:
            z=x.copy();z[i]-=eps
            a=self.at(z,q.I)[0]
            z[i]+=2.*eps
            b=self.at(z,q.I)[0]
            w[i]=(b-a)/(2.*eps)
        if abs(w[0])<1.e-9:raise ArithmeticError('singular')
        J=np.eye(25)[:,ids]
        J[0]=-w[ids]/w[0]
        return J,w
    def refine(self,x,I,steps=5,freeze=(4,),ridge=1.e-5):
        q,meta=self.sample(x,I)
        trace=[dict(q.log(),**meta)]
        for i in range(steps):
            M,w=self.tangent(q,freeze)
            J,A=self.p.jac(q)
            J=J@M;A=A@M
            G=2.*J.T@J
            c=2.*J.T@q.residual
            better=False
            for j in range(4):
                d,_=robust(G+ridge*M.T@M,c,q.g,A)
                dx=M@d
                length=np.max(abs(dx))
                if length>1.8 and j<3:
                    ridge*=max(4.,length)
                    continue
                for alpha in (1.,.5,.2,.08):
                    try:
                        new,aux=self.sample(q.x+alpha*dx,q.I,False)
                    except (ValueError,ArithmeticError):
                        self.p.w.stats['cap_failed']+=1
                        continue
                    if new.merit()<q.merit()-1.e-12:
                        q=new;meta=aux
                        trace.append(dict(new.log(),**aux))
                        ridge=max(ridge*.35,3.e-11)
                        better=True
                        break
                if better:break
                ridge*=8.
            if not better:break
        return q,trace

def validate(src='s4ash',tag='cap',steps='4'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    K=Kernel();drain()
    w=Budget(45.)
    anchor=Anchor(src)
    b=Basis(anchor,K,4)
    p=Profile(b,w)
    r=Rim(p);I=anchor.ids
    x=np.zeros(25)
    anchor0,t=r.sample(x,I)
    assert np.max(abs(anchor0.x))<1.e-9
    ratio=r.cap
    assert abs(t['target_chord']-t['chord'])<1.e-9
    M,J=r.tangent(anchor0)
    v=np.random.default_rng(7123).normal(size=M.shape[1]);v/=np.linalg.norm(v)
    e=1.e-5
    y0=r.root(x-e*(M@v),I,False)[0]
    y1=r.root(x+e*(M@v),I,False)[0]
    grad=float(abs((y1-y0)/(2.*e)-M@v).max())
    assert grad<1.e-5,grad
    print('origin',t,'error',grad,flush=True)
    result=[]
    for dk in (.0002,-.0001,-.0003,-.0007,-.0015,-.003,-.005,-.008):
        out=dict(dk=dk)
        try:
            x=r.start(dk,I)
            q,tr=r.refine(x,I,int(steps))
            Y=normalized(q.a,I,anchor)
            s,j,R=physical_config(Y,I,(3,))
            p0=np.vstack((b.P[[0,2,4,1,3]],b.P[5:]))
            X=np.array([[K.beam(s,j,R,theta,jw,p0) for jw in range(3)] for theta in b.fields])
            spot=X[...,:2]-X[...,:2].mean(axis=(1,2),keepdims=True)
            mat=matrix(q.a,N[I,1],0,16)
            out.update(trace=tr,x=q.x.tolist(),width_rms_mm=float(np.sqrt((spot*spot).sum(-1).mean())),
                       matrix_err=float(abs(mat-r.f.target).max()),a=q.a.tolist())
            print(dk,len(tr),tr[-1]['chord'],tr[-1]['loss'],tr[-1]['min_margin'],out['width_rms_mm'],flush=True)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
            out['error']=repr(e)
            print(dk,repr(e),flush=True)
        result.append(out)
    counts=K.drain();counts.update(drain())
    put(ROOT/(src+'_'+tag+'.json'),dict(initial=t,fraction=ratio,retraction_derivative_error=grad,
                rows=result,counts=counts,stats=w.stats,cpu=w.elapsed(),wall=monotonic()-w.wall))
if __name__=='__main__':validate(*sys.argv[1:])
