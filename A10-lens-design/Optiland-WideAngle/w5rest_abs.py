"""Real highly absorbing catalogue substitutions in compound groups.

The original E3/E8 pair and all wavelengths are retained. Rebuild E1-E2
or E4-E6 with a third physical absorber. The joined 5/6 chart removes
both coincident surfaces before independent tracing. All candidate lenses
must pass the actual constraints again. Throughput is recorded independently.
"""
from w5rest_chart import Anchor,N,ABS,VALID,INDEX,NAMES,ROOT,put
from w5rest_trace import Kernel,physical_config,normalized
from w5rest_solver import Budget,Task,Timeout
from w5rest_factor import Factor,matrix,inverse
from w5rest_momentum import Basis,drain
from w5rest_profile import Profile
from w5rest_generator import near
import numpy as np
import os,sys
from time import process_time,monotonic
GREY=INDEX['MISC:Rubin-grey']

def front(data,m,c1,t1,t2):
    b=data.pair(1)
    gap=b.T-t1-t2
    n=N[GREY,1]
    q=b.air(n,m,t1,gap,(1.-n)*c1)
    a=np.broadcast_to(data.a,(*q.shape[:-1],len(data.a))).copy()
    a[...,b.sl]=q
    return a

def middle(data,n4,n6,c8,d7,t5,t6,d9=0.,c9=None):
    """Exact E4-E6 inverse from four internal free quantities, plus n4,n6.

    Face numbering here is zero-based. The air gap d7 lies between E4 and
    E5. The E5 rear curvature c9 is free when d9 > 0. Otherwise solve for
    the single actual E5/E6 glass-glass surface.
    """
    n5=N[GREY,1]
    A,B,C,D=matrix(data.a,N[data.ids,1],6,12).ravel()
    t4=data.a[22:27].sum()-d7-t5-d9-t6
    u,v,w=t4/n4,t5/n5,t6/n6
    p0=data.a[6]*(n4-1.)
    A=A+B*p0;C=C+D*p0
    B=B-u*A;D=D-u*C
    q=c8*(n5-1.)
    a0=1.-v*q;b0=d7+v-v*d7*q;c0=-q;e0=1.-d7*q
    if c9 is not None:
        # Propagate through E5's prescribed back power and its air rail.
        p=c9*(1.-n5)
        c0=c0-p*a0;e0=e0-p*b0
        a0=a0+d9*c0;b0=b0+d9*e0
    K=(b0+w*e0-B)/(w*b0)
    p=(a0+w*(c0-K*a0)-A)/B
    f=(e0-K*b0-D)/B
    c7=p/(1.-n4)
    if c9 is None:c9=c10=K/(n6-n5)
    else:c10=K/(n6-1.)
    c11=f/(1.-n6)
    q=np.stack(np.broadcast_arrays(c7,c8,c9,c10,c11,t4,d7,t5,d9,t6),-1)
    a=np.broadcast_to(data.a,(*q.shape[:-1],len(data.a))).copy()
    a[...,[7,8,9,10,11,22,23,24,25,26]]=q
    return a

def seeds(data,rng,side,size,neighbors):
    lab=np.broadcast_to(data.ids,(size,8)).copy()
    z=rng.random((size,10))
    pick=lambda j:neighbors[j][np.minimum((len(VALID)**(z[:,j]**1.5)).astype(int)-1,len(VALID)-1)]
    if side=='E1':
        lab[:,0]=GREY
        lab[:,1]=np.where(z[:,8]<.22,data.ids[1],pick(1))
        c=np.clip(.059+rng.normal(size=size)*.0035,.041,.0695)
        t1=2.00006+np.maximum(0.,z[:,2]-.6)*1.5
        t2=np.maximum(2.00006,3.32+.23*rng.normal(size=size))
        c[0]=.059;t1[0]=2.00006;t2[0]=3.3;lab[0,1]=data.ids[1]
        a=front(data,N[lab[:,1],1],c,t1,t2)
        glue=(3,)
    else:
        lab[:,4]=GREY
        lab[:,3]=np.where(z[:,8]<.24,data.ids[3],pick(3))
        dense=VALID[(N[VALID,1]>1.83)&(N[VALID,1]<2.16)]
        lab[:,5]=np.where(z[:,9]<.18,pick(5),rng.choice(dense,size=size))
        n4=N[lab[:,3],1]
        n6=N[lab[:,5],1]
        c8=np.clip(-.097+.035*rng.normal(size=size),-.147,.02)
        g=10.**rng.uniform(-3.,.43,size)
        t5=2.00006+z[:,0]**4*2.2
        t6=2.00006+z[:,1]*3.0
        if side=='E5A':
            c9=rng.uniform(-.062,.115,size)
            d9=10.**rng.uniform(-2.,.45,size)
            a=middle(data,n4,n6,c8,g,t5,t6,d9,c9)
            glue=(3,)
        elif side=='E5C':
            a=middle(data,n4,n6,c8,g,t5,t6)
            glue=(3,5)
        else:raise ValueError(side)
    return a,lab,glue

def precheck(a,c,data,tol=.03):
    """Loose filter only. The aperture must later be sized from real rays."""
    r=data.r.repeat(2)
    if len(c)==2:r[8:12]=r[8:12].max()
    rad=np.minimum(r[:-1],r[1:])
    cap=np.max(abs(a[:,:16])*r,axis=1)
    z=a[:,:16]
    sag=lambda q:q*rad**2/(1.+np.sqrt(np.maximum(1.e-12,1.-(q*rad)**2)))
    edge=a[:,16:31]+sag(z[:,1:])-sag(z[:,:-1])
    gap=np.array([2*j-1 for j in range(1,8)if j not in c])
    return np.isfinite(a).all(1)&(cap<1.06)&(np.min(edge[:,::2],axis=1)>=1.-tol)&(
           np.min(edge[:,gap],axis=1)>=-tol)&(np.min(a[:,16:31:2],axis=1)>=2.)&(
           np.min(a[:,16+gap],axis=1)>1.e-6)

def collect(p,side,seed,cycles,full=False):
    rng=np.random.default_rng(seed)
    data=p.f.data
    target=p.f.target
    h=near(data)
    seen={};stats=p.w.stats
    t=p.w.elapsed();worst=0.;nabs=0
    for z in range(cycles):
        p.w.check()
        with np.errstate(all='ignore'):
            a,I,c=seeds(data,rng,side,384 if side=='E1' else 4096,h)
            viable=precheck(a,c,data,.20)
        stats['generated']+=len(a)
        pos=np.flatnonzero(viable)
        stats['loose_pass']+=len(pos)
        if not len(pos):continue
        v=a[pos];i=I[pos]
        diff=np.max(abs(matrix(v,N[i,1],0,16)-target))
        worst=max(worst,float(diff))
        assert worst<2.e-8,worst
        for q,l in zip(v,i):
            p.w.check()
            x=p.f.invert(q,l)
            xprime=p.f.produce(x,l,contacts=c)
            error=np.max(abs(xprime[:32]-q[:32]))
            if error>2.e-8:raise AssertionError(error)
            r=p.tryone(x,l,c)
            if r is None:continue
            stats['matched']+=1
            label=tuple(l)
            value=r.merit()
            if label not in seen or seen[label][0]>value:seen[label]=(value,r)
    q=sorted(seen.values(),key=lambda t:t[0])
    return [r for _,r in q],dict(mode=side,worst=worst,count=len(q),cpu=p.w.elapsed()-t)

def run(key='s4ash',tag='abs_smoke',sizes='2,16,16',methods='E1,E5A,E5C'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    base=Anchor(key);k=Kernel();drain()
    b=Basis(base,k,4)
    records=[]
    for mode,num in zip(methods.split(','),map(int,sizes.split(','))):
        w=Budget(140.)
        p=Profile(b,w)
        p.phi=.15
        seeds1,meta=collect(p,mode,31,num)
        q=[]
        for r in seeds1[:4]:
            record=dict(labels=[NAMES[i]for i in r.I],contacts=r.contacts,before=r.log(),xi0=r.x.tolist())
            y=p.solve(r,9,2.e-5)
            record['after']=y.log();record['xi1']=y.x.tolist()
            q.append(record)
        count=k.drain();count.update(drain())
        records.append(dict(**meta,stats=w.stats,examples=q,optical=count,seconds=w.elapsed()))
        print(mode,meta,dict(w.stats),q[0]['after'] if q else None,flush=True)
        put(ROOT/(key+'_'+tag+'.json'),records)

if __name__=='__main__':run(*sys.argv[1:])
