"""Compound E4-E6 inversion by a single scalar Petzval equation.

Anchors have a true E3/E4 cemented stop. This chart changes the group
starting exactly at the stop and ending at the E6 exit vertex. E4 stays
air-spaced from E5. The other gap is either open or removed; the contact
uses one glass-glass interface. The nominal E4-through-E6 transfer is
kept in full. The E4 entrance power includes only the *virtual* air side
of the coincident stop split. No physical trace uses a virtual interface.
"""
from w5rest_chart import Anchor,N,ABS,NAMES,INDEX,ROOT,VALID,put
from w5rest_factor import matrix
from w5rest_trace import Kernel
from w5rest_momentum import Basis,drain
from w5rest_solver import Budget,Timeout
from w5rest_profile import Profile
from w5rest_abs import GREY,precheck
import numpy as np,sys,os
from time import monotonic

def petz(a,n):
    return np.sum((a[...,6:12:2]-a[...,7:12:2])*(1.-1./n),axis=-1)
def roots(a,b,c):
    # Stable Vieta pair. Geometric degeneracies are pruned independently.
    disc=b*b-4.*a*c
    u=-.5*(b+np.copysign(np.sqrt(disc),b))
    x=u/a
    y=c/u
    return x,y
class Triple:
    def __init__(self,base):
        self.base=base
        a=base.a
        self.n=N[base.ids,1]
        self.kt=a[6]
        self.phi=petz(a,self.n[3:6])
        self.target=matrix(a,self.n,6,12)
        self.tt=a[22:27].sum()
    def invert(self,n4,n5,n6,g,t5,t6,h=0.,c9=None,delta=0.):
        # Curvatures use zero-based virtual slots 6,...,11. Units are
        # mm and 1/mm. L = P_A(U)*K(P_0) with pre-order omitted below.
        A,B,C,D=self.target.ravel()
        t4=self.tt-t5-t6-g-h
        u=t4/n4;v=t5/n5;w=t6/n6
        k=self.kt
        p0=k*(n4-1.)
        A=A+p0*B;C=C+p0*D
        B=B-u*A;D=D-u*C
        glue=c9 is None
        if glue:assert np.all(np.asarray(h)==0.)
        t=0. if glue else (1.-n5)*c9
        # t is the E5 rear AIR power, zero when E5/E6 are cemented.
        # K is then the full shared power. Its Petzval divisor is n5*n6.
        denom=n5*n6 if glue else n6
        d=v+h-v*h*t
        Ei=B-g*A;Ej=-g*B
        Di=D-g*C;Dj=-g*D
        W=w*d*denom
        common=p0/n4+t/n5+(1.-h*t)/(d*n5)+(d+w*(1.-v*t))/W-self.phi-delta
        a=Ej/n4-Ej**2/W
        b=common*Ej+Ei/n4-2.*Ei*Ej/W-B/n5+(Ej-w*Dj)/(w*n6)
        c=common*Ei-Ei**2/W-(w+d*A)/(d*n5)+(Ei-d-w*Di)/(w*n6)
        def result(p):
            E=Ei+Ej*p
            q=(1.-h*t-(w+d*(A+B*p))/E)/d
            K=(d+w*(1.-v*t)-E)/(w*d)
            f=(E-d-w*(Di+Dj*p))/(w*E)
            c10=K/((n6-n5) if glue else (n6-1.))
            ss=np.stack(np.broadcast_arrays(p/(1.-n4),q/(n5-1.),c10 if glue else c9,c10,
                                             f/(1.-n6),t4,g,t5,h,t6),-1)
            y=np.broadcast_to(self.base.a,(*ss.shape[:-1],len(self.base.a))).copy()
            y[...,[7,8,9,10,11,22,23,24,25,26]]=ss
            return y
        return tuple(result(p) for p in roots(a,b,c))
    def check(self,rng):
        a=self.base.a
        v=self.invert(*self.n[3:6],a[23],a[24],a[26],a[25],a[9])
        d0=float(min(abs(x-a).max() for x in v))
        assert d0<2.e-9,d0
        doc=[dict(case='anchor',error=d0)]
        with np.errstate(all='ignore'):
            for side in ('air','glue'):
                t=propose(self,side,rng,4096,0.)
                a,labels,g,delta=t
                p=N[labels,1]
                ok=np.isfinite(a).all(1)&(np.max(abs(a[:,:16]),axis=1)<1.)
                e=float(np.max(abs(matrix(a[ok],p[ok],6,12)-self.target)))
                d=float(np.max(abs(petz(a[ok],p[ok,3:6])-self.phi-delta[ok])))
                L=float(np.max(abs(a[ok,22:27].sum(-1)-self.tt)))
                assert e<1.e-9 and d<1.e-9 and L<1.e-10,(side,e,d,L)
                doc.append(dict(case=side,n=int(ok.sum()),matrix=e,petzval=d,length=L))
        return doc

def propose(t,side,rng,size,sigma=0.,mix=False):
    assert side in ('air','glue')
    ids=np.broadcast_to(t.base.ids,(size,8)).copy()
    z=rng.random((size,12))
    sparse=VALID[(N[VALID,1]<1.58)&(N[VALID,1]>1.425)]
    dense=VALID[N[VALID,1]>1.81]
    ids[:,3]=np.where(z[:,7]<.20,t.base.ids[3],rng.choice(sparse,size))
    ids[:,4]=GREY
    if mix:
        # Auxiliary transparent control, same matrix, thickness and root budget.
        ids[:,4]=np.where(z[:,11]<.34,t.base.ids[4],rng.choice(VALID,size))
    ids[:,5]=np.where(z[:,8]<.55,rng.choice(dense,size),rng.choice(VALID,size))
    delta=rng.normal(size=size)*sigma
    n=N[ids,1]
    gap=np.where(z[:,0]<.35,10.**(-3.+3.*z[:,1]),.012+3.0*z[:,1])
    t5=2.00006+z[:,2]**3*1.7
    t6=2.00006+z[:,3]*3.6
    if side=='air':
        h=np.where(z[:,4]<.42,10.**(-3.+3.*z[:,5]),.02+1.8*z[:,5])
        c9=-.068+z[:,6]*.162
        c=(3,)
    else:h=0.;c9=None;c=(3,5)
    a=t.invert(n[:,3],n[:,4],n[:,5],gap,t5,t6,h,c9,delta)
    return np.vstack(a),np.tile(ids,(2,1)),c,np.tile(delta,2)

def survey(p,mode,rng,loops,sigma=0.,mix=False):
    t=Triple(p.f.data)
    key=mode+'_'
    d=p.w.stats
    records={}
    t0=p.w.elapsed()
    margin=[]
    for it in range(loops):
        p.w.check()
        with np.errstate(all='ignore'):
            a,I,c,delta=propose(t,mode,rng,4096,sigma,mix)
            ok=precheck(a,c,p.f.data,.0)
            possible=precheck(a,c,p.f.data,.15)
            f=np.isfinite(a).all(1)
            n=N[I,1]
            e=matrix(a[ok],n[ok],6,12)
        d[key+'polynomials']+=len(a)//2
        d[key+'real_roots']+=int(f.sum())
        d[key+'loose']+=int(possible.sum())
        d[key+'nominal']+=int(ok.sum())
        if len(e):
            assert np.max(abs(e-t.target))<1.e-8
            assert np.max(abs(petz(a[ok],n[ok,3:6])-t.phi-delta[ok]))<1.e-9
        for j in np.flatnonzero(possible):
            p.w.check()
            x=p.f.invert(a[j],I[j])
            y=p.f.produce(x,I[j],contacts=c)
            if np.max(abs(y[:32]-a[j,:32]))>1.e-7:
                d[key+'ill_conditioned']+=1;continue
            trial=p.tryone(x,I[j],c)
            if trial is None:continue
            d[key+'matched']+=1
            if trial.g.min()>-1.e-7:d[key+'profile_pass']+=1
            label=tuple(I[j])
            rank=trial.merit()
            if label in records and records[label][0]<=rank:continue
            records[label]=(rank,trial,float(delta[j]),bool(ok[j]))
    return sorted(records.values(),key=lambda v:v[0]),p.w.elapsed()-t0

def run(key='s4ash',tag='petz',loops='6',sigma='0.',mix='grey'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    K=Kernel();drain()
    base=Anchor(key)
    test=Triple(base).check(np.random.default_rng(417))
    print('validation',test,flush=True)
    w=Budget(100.)
    b=Basis(base,K,4)
    p=Profile(b,w);p.phi=.12
    examples=[]
    for side in ('air','glue'):
        rng=np.random.default_rng(53)
        v,elapsed=survey(p,side,rng,int(loops),float(sigma),mix=='mix')
        print(side,elapsed,w.stats,flush=True)
        take=[]
        for val,r,d,ok in v[:3]:
            q=p.solve(r,8)
            take.append(dict(delta_petzval=d,nominal=ok,ids=[NAMES[j] for j in r.I],
                   contacts=r.contacts,initial=r.log(),x0=r.x.tolist(),final=q.log(),x1=q.x.tolist()))
        examples.append(dict(mode=side,n=len(v),screen_cost=elapsed,take=take))
        if take:print(side,take[0]['initial'],take[0]['final'],flush=True)
    raycount=K.drain();raycount.update(drain())
    put(ROOT/(key+'_'+tag+'.json'),dict(validation=test,loops=int(loops),sigma=float(sigma),
                source=key,examples=examples,stats=w.stats,cpu=w.elapsed(),
                wall=monotonic()-w.wall,counters=raycount))
if __name__=='__main__':run(*sys.argv[1:])
