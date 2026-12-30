"""Reconstruct an air-spaced near-equal-index pair followed by a cemented pair.

At fixed total E4-E6 length and target d transfer, choose both sides of
the E4/E5 air gap. Restore t4, t6, c9=c10 and c11 analytically. When the two
air-facing curvatures are equal and the glasses have exactly the same
three-line indices, changing the common negative curvature has zero effect
on ray directions in the limit of zero air gap, but still affects absorption.
All evaluated air gaps are strictly positive. No virtual zero gap is graded.
"""
from w5rest_chart import Anchor,INDEX,NAMES,N,ABS,ROOT,read,put,VALID
from w5rest_factor import matrix
from w5rest_trace import normalized,physical_config,Kernel
from w5rest_solver import Budget,Timeout
from w5rest_carry import carry,sample
from w5rest_bench import Candidate
from w5rest_petz import petz
from w5rest_abs import GREY
from w5rest_audit import controls
from optical import para,wl,path
from time import monotonic,process_time
import sys,os,numpy as np

LOW=INDEX['MISC:Rubin-lowiron']
HIGH=INDEX['SUMITA:K-PSFn215']
def sag(c,r):return c*r*r/(1.+np.sqrt(1.-c*c*r*r))
def invsag(z,r):return 2.*z/(r*r+z*z)
def condition(z):
    """Conditional exclusion bound for a two-element-only reconstruction."""
    b=z.pair(5)
    n=b.n0;A=b.A;B=b.B;T=b.T
    R=5.546630898750363
    cmin=invsag(sag(z.a[7],R)-z.a[23],R)
    H=A+B*(n-1.)*cmin
    m=N[VALID,1].max()
    mmin=(T-2.)/(B-2.*H/n)
    tmax=n*(m*B-T)/(m*H-n)
    cmax=(1.-H)*(m*H-n)/((m-n)*(T*H-n*B))
    assert H>1. and T*H>n*B and mmin>n and tmax<T/2 and cmax<cmin
    unlock=[]
    for mat in [b.m0,m]:
        # k=(1-A-B(n-1)k)(m(A+B(n-1)k)-n) / ((m-n)((A+B(n-1)k)T-nB))
        u=np.poly1d([1.,0.])
        h=u*(B*(n-1.))+float(A)
        f=(1.-h)*(h*mat-float(n))-u*(mat-n)*(h*T-float(n*B))
        for x in np.roots(f):
            if not (abs(x.imag)<1.e-9 and abs(x.real)*R<1.):continue
            c=float(x.real)
            y=A+B*(n-1.)*c
            t=n*(mat*B-T)/(mat*y-n)
            if 2.<t<T-2.:
                gap=sag(z.a[7],R)-sag(c,R)
                unlock.append(dict(m=mat,c=c,t=t,gap=gap,increase=gap-z.a[23]))
    return dict(A=A,B=B,T=T,n=n,R=R,cmin=cmin,H=H,mmin=mmin,mmax=m,tmax=tmax,cmax=cmax,
              chi_max=cmax-cmin,thickness_change=sag(cmax,R)-sag(cmin,R),threshold=unlock)
class Heal:
    def __init__(self,source):
        self.z=source
        self.a=source.a
        self.labels=source.ids
        self.n=N[self.labels,1]
        self.M=matrix(self.a,self.n,6,12)
        self.T=self.a[22:27].sum()
        self.ptz=petz(self.a,self.n[3:6])
    def make(self,I,g,t,c8,c7=None):
        if c7 is None:c7=c8
        A,B,C,D=self.M.ravel()
        a=self.a;k=a[6]
        n4,n,m=np.moveaxis(N[I[...,3:6],1],-1,0)
        A=A+B*k*(n4-1.);C=C+D*k*(n4-1.)
        v=t/n
        p=c7*(1.-n4);q=c8*(n-1.)
        P=p+q-g*p*q
        Z=1.-g*p-v*P
        b=g+v*(1.-g*q)
        w=(Z*(B-A*(self.T-g-t)/n4)-b*A)/(1.-Z*m*A/n4)
        t6=m*w;t4=self.T-t-g-t6
        K=(Z-A-w*P)/(w*Z)
        c=K/(m-n)
        f=(-P-K*Z-C)/A
        row=np.stack(np.broadcast_arrays(c7,c8,c,c,f/(1.-m),t4,g,t,0.,t6),-1)
        a=np.broadcast_to(a,(*row.shape[:-1],len(a))).copy()
        a[...,[7,8,9,10,11,22,23,24,25,26]]=row
        return a
    def makeone(self,I,g,t,c8,c7=None):
        a=self.make(I,g,t,c8,c7)
        err=float(abs(matrix(a,N[I,1],6,12)-self.M).max())
        tau=float(abs(a[22:27].sum()-self.T))
        assert err<1.e-9 and tau<1.e-11
        assert g>=.0003 and I[2]!=I[3] and I[4]!=I[5]
        info=dict(error=err,total=tau,chi=a[9]-a[8],petzval_offset=petz(a,N[I[3:6],1])-self.ptz,
            e4_to_e6=a[np.r_[6:12,22:27]].tolist(),n4eqn5=bool(np.array_equal(N[I[3]],N[I[4]])))
        return Candidate(normalized(a,I,self.z),I.copy(),(3,5),info,[])
    def validate(self):
        rng=np.random.default_rng(7359);size=6000
        z=rng.random((6,size))
        I=np.broadcast_to(self.labels,(size,8)).copy()
        I[:,3]=np.where(z[0]<.3,LOW,rng.choice(VALID,size))
        I[:,5]=rng.choice(VALID,size)
        with np.errstate(all='ignore'):
            a=self.make(I,.0003+z[1]**3*.7,2.00006+z[2],-.07-.07*z[3],-.09-.05*z[4])
        ok=np.isfinite(a).all(1)&(abs(a[:,:16]).max(1)<.3)&(a[:,16:31:2].min(1)>2.)
        assert ok.any()
        v=a[ok];n=N[I[ok],1]
        err=float(abs(matrix(v,n,6,12)-self.M).max())
        tau=float(abs(v[:,22:27].sum(-1)-self.T).max())
        assert err<1.e-10 and tau<1.e-11
        return dict(count=size,checked=int(ok.sum()),matrix=err,track=tau)

def raytest(K,c,P):
    s,j,R=physical_config(c.x,c.I,c.c)
    e,a,X=para(s,j)
    h=np.zeros(len(s))
    y=np.array([[K.beam(s,j,R,f,w,P,h) for w in range(3)] for f in [0.,10.,20.,30.]])
    G,r=controls(s,j,R,np.sqrt(h))
    wv=np.array([[path(a[1:],a[0],X)/wl[t] for t,a in enumerate(u)]for u in y])
    return y,wv,dict(edge=G['edge'],cap=G['cap'],r5=float(r[7]),minL=float(y[...,6].min()),
                 max_dist=float(np.max(abs(y[1:,1,0,1]/(e*np.tan(np.deg2rad([10.,20.,30.])))-1.))))
def invariance(K,chart,I,g,ct):
    t=2.04
    p=np.r_[0.+0.j,np.exp(1j*np.arange(32)*np.pi/16),np.exp(1j*np.arange(16)*np.pi/8)/np.sqrt(2.)]
    P=np.column_stack([p.real,p.imag])
    c0=chart.makeone(I,g,t,ct[0])
    c1=chart.makeone(I,g,t,ct[1])
    a,A,doc0=raytest(K,c0,P);b,B,doc1=raytest(K,c1,P)
    dxy=(a[...,:2]-b[...,:2])*1000.
    diff=b[...,5]**2/a[...,5]**2-1.
    return dict(g=g,curv=list(ct),ids=[NAMES[i] for i in I[3:6]],ray_delta_um=float(abs(dxy).max()),
              phase_delta_waves=float(abs(A-B).max()),T_min=float(diff.min()),T_max=float(diff.max()),
              start=doc0,end=doc1,source=c0.metadata,finish=c1.metadata)
def validate(key='s4ash',tag='heal'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    K=Kernel();z=carry()
    start=process_time();chart=Heal(z)
    bound=condition(z)
    rows=[];inc=[]
    valid=chart.validate()
    print('chart',valid,'bound',bound,flush=True)
    for n4 in (z.ids[3],LOW):
        for n6 in (z.ids[5],HIGH):
            I=z.ids.copy();I[3]=n4;I[5]=n6
            for x in (-.13,-.135):
                arm=chart.makeone(I,.0003,2.04,x)
                rec=dict(arm.metadata,c=x,glass4=NAMES[n4],glass6=NAMES[n6])
                try:rec['profile']=sample(K,arm)
                except (ArithmeticError,ValueError) as e:rec['error']=repr(e)
                print(x,rec['glass4'],rec['glass6'],rec['chi'],rec.get('profile',{}).get('total_rms_um'),rec.get('error'),flush=True)
                rows.append(rec)
            for g in (.0003,.001,.003,.01):
                try:d=invariance(K,chart,I,g,(-.13,-.135))
                except (ArithmeticError,ValueError) as e:
                    d=dict(g=g,ids=[NAMES[i] for i in I[3:6]],error=repr(e))
                inc.append(d)
    put(ROOT/(key+'_'+tag+'.json'),dict(origin='w5_carry[4]',bound=bound,chart=valid,tests=rows,invariance=inc,
                cpu=process_time()-start,rays=K.drain()))
if __name__=='__main__':validate(*sys.argv[1:])
