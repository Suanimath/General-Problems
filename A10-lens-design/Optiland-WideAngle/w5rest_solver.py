"""One constrained optical oracle for every paired topology arm.

Geometry derivatives use the same implicit stop aiming as opt.wave. A cemented
boundary has one physical surface. The first of two virtual slots is an
identity in the preceding medium, with its position and curvature tied to the
second slot. The independent score always removes that identity.
"""
from collections import Counter
from time import process_time,monotonic
from contextlib import redirect_stdout
from types import FunctionType
import sys,os,io
import numpy as np
from w5rest_chart import ROOT,Anchor,put,N,ABS
from w5rest_trace import Kernel,physical_config,project,normalized,lag,opt,bind
from optimize import cat

class Timeout(Exception):pass
class Budget:
    def __init__(self,seconds):
        self.start=process_time();self.wall=monotonic()
        self.deadline=self.start+seconds;self.until=self.deadline
        self.stats=Counter()
    def check(self):
        if process_time()>=self.until:raise Timeout
    def elapsed(self):return process_time()-self.start
    def settime(self,frac):
        self.until=self.start+(self.deadline-self.start)*frac

def robust(H,c,g,A):
    return lag.qp(H+np.diag(np.maximum(np.diag(H),1.e-10)*1.e-12),c,g,A)
solve=bind(lag.solve,qp=robust)

def sag(c,r):
    t=c*r
    return c*r*r/(1.+(1.-t*t).sqrt())
def partition(contacts):
    groups=[]
    a=0
    for i in range(1,9):
        if i in contacts:continue
        groups.append(slice(a,i*2));a=i*2
    return groups

def chart(x,I,contacts):
    """Complex-step first derivatives in all 35 geometry coordinates in parallel."""
    y=project(x,contacts)
    a=np.tile(y.astype(complex),(36,1))
    a[1:]+=np.eye(35)*1.e-24j
    for e in contacts:
        k=2*e-1
        a[:,k+1]=a[:,k]
        a[:,16+k]=0.
    a[:,31]=0.
    c=a[:,:16]*.01;d=a[:,16:32].copy()
    A=np.ones(len(a),complex);B=0.*A;C=0.*A;D=A.copy()
    n=N[I,1]
    for i in range(16):
        z=n[i//2]
        p=(1.-2*(i%2))*(z-1.)*c[:,i]
        C=C-p*A;D=D-p*B
        if i==5:aa=A;bb=B
        w=d[:,i]/(z if not i%2 else 1.)
        A=A+C*w;B=B+D*w
    d[:,15]=-A/C+.05*a[:,32]
    sc=-a[:,33]*C
    # For a ray of zero height and unit momentum at the stop, the
    # previous refraction has no effect. The post-stop reduced propagation
    # includes the sensor distance, just as optimize.ph does.
    X=0.*A;V=np.ones(len(a),complex)
    for i in range(5,16):
        z=n[i//2]
        p=(1.-2*(i%2))*(z-1.)*c[:,i]
        V=V-p*X;X=X+d[:,i]*V/(z if not i%2 else 1.)
    h=np.column_stack((c/sc[:,None],d*sc[:,None],aa*a[:,33]/(2.*a[:,34]),
                       .5*np.ones(len(a)),sc,aa,bb*sc,a[:,33],a[:,34],-X*sc/V))
    return opt.D(np.ascontiguousarray(h[0].real),np.ascontiguousarray(h[1:].imag.T*1.e24))

class Task(opt.Task):
    def __init__(self,kernel,budget,x,I,contacts,step=.5,guard=1.,floor=.0):
        super().__init__(I,13,gap=.0003*guard,margin=.00006*guard,atten=False)
        self.kernel=kernel;self.work=budget;self.contacts=tuple(sorted(contacts))
        self.blocks=partition(contacts)
        self.active=np.array([j for j in range(1,15,2) if (j+1)//2 not in contacts],dtype=int)
        self.absorb[:,::2]=ABS[I].T
        self.slot=13
        self.lock=np.ones(8,bool)
        self.zero=int(np.argmax(abs(x[:16])))
        if (self.zero%2==0 and self.zero//2 in contacts):self.zero-=1
        self.cap=1.-max(.000046*guard,1.5e-5)
        self.step=step
        self.extras=tuple(sorted(set(np.arange(step,30.01,step))-set(self.fields)))
        self.blank=(1.+1.e-5*guard,.00012*guard)
        self.floor=floor
        self.dlimit=.02-.000002*min(guard,1.)
        self.spot=False
        self.best=None
        self.call_cap=None
        for e in contacts:
            j=2*e-1
            self.idx[:,j]=self.idx[:,j-1]
            self.absorb[:,j]=self.absorb[:,j-1]
    def evaluate(self,x,n,m):
        self.work.check()
        if self.call_cap is not None:
            if self.call_cap==0:raise Timeout
            self.call_cap-=1
        self.work.stats['gradient_calls']+=1
        self.work.stats['spot_evals' if self.spot else 'otf_evals']+=1
        try:
            with np.errstate(all='raise',under='ignore'):
                return self.run(x,n,m)
        except (ArithmeticError,ValueError) as e:
            self.work.stats['failed_calls']+=1
            raise ArithmeticError(*e.args)
    def run(self,x,n,m):
        a=chart(x,self.I,self.contacts)
        if a.v[32]<=0. or a.v[34]<=0.:raise ValueError('pupil or scale')
        idx=self.idx;ab=self.absorb;raw=self.kernel.raw
        p=np.array([[raw(a.v,13,idx[w],ab[w],t,self.nodes,22) for w in range(3)]for t in self.fields])
        pr=opt.convert(p,a)
        other=opt.convert(np.array([raw(a.v,13,idx[1],ab[1],t,self.nodes[:1],6) for t in self.extras]),a,primary=True)
        targets=cat([pr[1:,1,0,1],other[:,0,1]])/(a[37]*np.tan(np.deg2rad([*self.fields[1:],*self.extras])))-1.
        h=pr[:,:,:5,6:].ravel();h.v=h.v.reshape(-1,16);h.j=h.j.reshape(-1,16,len(x))
        magnify,extra=self.blank
        r=h[np.argmax(h.v,axis=0),np.arange(16)].sqrt()*magnify+extra
        ids=np.arange(16)
        for sl in self.blocks:
            ids[sl]=np.argmax(r.v[sl])+sl.start
        R=r[ids]
        c=a[:16];d=a[16:32]
        if np.max(abs(c.v)*R.v)>=.9999998:raise ArithmeticError('cap')
        radius=-((-R[:-1]).maximum(-R[1:]))
        edges=d[:-1]+sag(c[1:],radius)-sag(c[:-1],radius)
        h0=self.margin;cap=self.cap;sel=self.active
        weights=getattr(self,'energy_weights',opt.grid(1)[1:-3,2])
        self.T=((2.*pr[:,:,5:,5]).exp()*weights).sum(2).ravel()
        cons=[d[::2]-(2.+h0),d[sel]-self.gap,edges[::2]-(1.+h0),edges[sel]-self.gap,cap-c*R,cap+c*R,
              d[-1]-(12.+h0),80.-2*h0-d.sum(0),self.dlimit-targets,self.dlimit+targets,self.T-self.floor]
        self.R=R.v.copy()
        self.distortion=targets.v.copy()
        g=cat(cons)
        if self.spot:
            X,Y=pr[:,:,5:,0],pr[:,:,5:,1]
            W=weights/3.
            mean=(Y*W).sum(2).sum(1)
            residual=cat([X*np.sqrt(2.*W),(Y-mean[:,None,None])*np.sqrt(2.*W)])
            M=mean
        else:residual,M=self.kernel.otf(a,13,idx,ab,pr,self.fields,n,m,energy_weights=weights)
        if not (np.isfinite(residual.v).all() and np.isfinite(residual.j).all() and np.isfinite(g.v).all() and np.isfinite(g.j).all()):
            raise ArithmeticError('nonfinite')
        z=lag.val(residual)
        slack=float(g.v.min())
        merit=z+2.*max(0.,-slack-3.e-8)+.02*np.linalg.norm(np.minimum(0.,g.v))
        if self.best is None or merit<self.best[0]:
            self.best=(float(merit),project(x,self.contacts),z,slack,float(self.T.v.min()))
        return residual,g,M

    def stage(self,x,spot,n,m,disk,cnt,lm,limit=1.2):
        self.best=None
        self.spot=spot
        self.call_cap=cnt
        y=project(x,self.contacts)
        start=self.work.elapsed()
        reason='normal'
        try:
            with redirect_stdout(io.StringIO()):
                y=solve(self,y,n,m,cnt,disk,True,lm=lm,limit=limit)
        except Timeout:reason='time' if self.call_cap else 'calls'
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):reason='failure'
        note=dict(spot=spot,n=n,m=m,disk=disk,calls=cnt-self.call_cap,reason=reason,seconds=self.work.elapsed()-start)
        self.call_cap=None
        if self.best is None:return None,note
        v,y,loss,slack,T=self.best
        note.update(merit=v,objective=loss,slack=slack,T=T)
        return y,note

def validate(key='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    b=Budget(20.)
    k=Kernel()
    a=Anchor(key)
    I=a.ids
    x=np.r_[a.z['z'],a.z['efl'],a.z['fno']]
    task=Task(k,b,x,I,[3])
    v=chart(x,I,[3])
    h=opt.geom(x,I,13);h.j[:,5]+=h.j[:,6];h.j[:,[6,21,31]]=0.
    np.testing.assert_allclose(v.v,h.v,atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(v.j,h.j,atol=1.e-10,rtol=0.)
    rng=np.random.default_rng(15786)
    p=rng.normal(size=35);p[33:]=0.;p/=np.linalg.norm(p)
    losses=[]
    for n,m,disk in ((4,5,0),(6,8,256),(8,10,256)):
        r,g,_=lag.state(task,x,n,m,disk)
        e=2.e-6
        l,a0,_=task.evaluate(x-e*p,n,m);u,b0,_=task.evaluate(x+e*p,n,m)
        lossdiff=abs((lag.val(u)-lag.val(l))/(2.*e)-.25*r.v@(r.j@p))
        gdiff=np.max(abs((b0.v-a0.v)/(2.*e)-g.j@p))
        assert gdiff<1.e-4 and lossdiff<2.e-6,(gdiff,lossdiff)
        losses.append(dict(n=n,m=m,disk=disk,score=lag.val(r),slack=float(g.v.min()),loss_d1_error=lossdiff,g_d1_error=float(gdiff)))
        print(losses[-1])
    y,z=task.stage(x,False,5,6,0,6,1.e-6)
    assert y is not None and z['calls']>=2
    out=dict(anchor=key,values=losses,sqp=z,counters=k.drain(),stats=b.stats,cpu=b.elapsed())
    put(ROOT/(key+'_solver.json'),out)
    print(out['counters'])
if __name__=='__main__':validate(*sys.argv[1:])
