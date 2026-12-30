"""Two-lens renewal and balanced optical-momentum shear about the E3/E4 stop.

For D_L -> D_L + chi B_L and A_R -> A_R - chi B_R, the product is
unchanged, as are both stop height coefficients. Only the pupil momentum
changes. Each four-face block is then solved exactly for its glass pair.
"""
import sys,os
from dataclasses import dataclass
import numpy as np
from w5rest_chart import Anchor,Block,N,ABS,VALID,NAMES,ROOT,put,multiply
from w5rest_trace import Kernel,normalized,physical_config
from w5rest_momentum import shoot,Basis,drain
from w5rest_solver import Budget,Timeout,partition
from collections import Counter

def pivot(b,n,m,g1,p,k,chi=0.,other=0):
    """Generically preserve the centre thickness of E3 or E5 (both active).

    b.k=2  given second thickness, first inward power p,
    b.k=4  given second thickness, second inward power p.
    g1 is an array of second glass thicknesses, not an air gap.
    """
    A,B,D,T=b.A,b.B,b.D,b.T
    s=g1
    v=s/m
    if b.k==2:
        D=D+chi*B
        d=D+B*(1.-m)*k
        # B=v*d+g+u-g*p*u and n*u=T-s-g.
        L=T-s;f=n-1.-p*L;h=L+n*(v*d-B)
        disc=f*f-4.*p*h
        root=np.sqrt(disc)
        g=(-f-root)/(2.*p) if other else -2.*h/(f+root)
        t=L-g;u=t/n
        q=(1.-u*p-d)/(g+u-u*g*p)
        c=(1.-(g+v)*p-v*q+g*v*p*q-A)/(B*(n-1.))
        f=k
    else:
        assert b.k==4
        A=A-chi*B
        z=A+B*(n-1.)*k
        # B=u*z+g+v-g*q*v and n*u=T-s-g.
        q=p
        g=(B-z*(T-s)/n-v)/(1.-z/n-q*v)
        t=T-s-g;u=t/n
        p=(1.-v*q-z)/(g+v-v*g*q)
        c=k
        f=(1.-u*p-(g+u)*q+u*g*p*q-D)/(B*(1.-m))
    return np.stack(np.broadcast_arrays(c,p/(1.-n),q/(m-1.),f,t,g,s),-1)

def spectrum(a,I,w=1,stop=16):
    A=1.;B=C=0.;D=1.
    for j in range(stop):
        n=N[I[j//2],w]
        p=a[j]*(n-1.)*(1.-2*(j%2))
        C-=p*A;D-=p*B
        if j<stop-1:
            d=a[j+16]/(1. if j%2 else n)
            A+=d*C;B+=d*D
    return np.array([[A,B],[C,D]])
def choose(ref,i,n,rng,amp,known):
    basis=ref[i]
    q=rng.random(n)
    rank=known[i]
    local=np.minimum((np.exp(amp*np.log(len(rank))*rng.random(n)**1.5)).astype(int),len(rank)-1)
    return np.where(q<.38,basis,rank[local])
def near(data):
    a=N[VALID]
    d=a[:,1];h=np.column_stack([20/d,50*(a[:,0]-a[:,2])/(d-1),1350*(.3*a[:,0]-d+.7*a[:,2])/(d-1)])
    result=[]
    for k in data.ids:
        u=h[np.flatnonzero(VALID==k)[0]]
        result.append(VALID[np.argsort(((h-u)**2).sum(-1))])
    return result

@dataclass
class Side:
    j:int
    model:np.ndarray
    ids:np.ndarray
    glue:tuple
    target:np.ndarray
    violation:float
    residual:np.ndarray
    power:float
    sig:tuple

def geometry(a,contact,r,back):
    """Only reject already impossible caps or gross geometric violations.
    A full true-stop re-evaluation checks coupled radii at the join.
    """
    P=np.repeat(np.maximum(r[::2],r[1::2]),2)
    for q in partition(contact):P[q]=P[q].max()
    ids=np.arange(6,16) if back else np.arange(0,6)
    z=np.max(abs(a[ids])*P[ids])
    if z>=.9999995:raise ArithmeticError('cap')
    u=ids[:-1];u=np.setdiff1d(u,[2*j-1 for j in contact],assume_unique=True)
    b=np.minimum(P[u],P[u+1]);h=a[16+u]
    def sag(c):return c*b*b/(1+np.sqrt(1.-(c*b)**2))
    gap=h+sag(a[u+1])-sag(a[u])
    slack=min((h-np.where(u%2,.0003,2.00006)).min(),
               (gap-np.where(u%2,.0003,1.00006)).min(),
               .999954-z)
    return max(0.,-slack)

def candidate_anchor(basis,back,contacts=(3,)):
    r=basis.back if back else basis.front
    return Side(0,basis.a,basis.I,contacts,r,0.,r[...,:2],0.,())

class Generator:
    def __init__(self,basis,rng,work):
        self.b=basis;self.rng=rng;self.w=work
        self.data=basis.anchor
        self.near=near(self.data)
        self.blocks=[None]+[self.data.pair(i) for i in range(1,8)]
    def bulk(self,j,amount,k,chi,amp=1.,glue=False):
        ref=self.data
        rng=self.rng;b=self.blocks[j]
        assert j in (1,2,4,5,6,7)
        self.w.stats['proposals']+=amount
        ids=np.broadcast_to(ref.ids,(amount,8)).copy()
        for h in b.ij:
            if h in (2,7):continue  # keep two measured absorbers
            ids[:,h]=choose(ref.ids,h,amount,rng,amp,self.near)
        n,m=N[ids[:,b.ij],1].T
        strength=10.**rng.uniform(-2.,-.3,amount)*amp
        with np.errstate(all='ignore'):
            if glue:
                assert j in (5,6) and chi==0.
                lo,hi,ok=b.intervals(n,m)
                t=np.maximum(2.00006,lo)+(np.minimum(b.T-2.00006,hi)-np.maximum(2.00006,lo))*rng.random(amount)**2
                q=b.contact(n,m,t)
                q[~ok]=np.nan
            elif j in (2,4):
                s=np.full(amount,b.orig[6])
                mask=rng.random(amount)<.43
                s[mask]+=abs(rng.normal(size=mask.sum()))*strength[mask]
                p=(1.-b.n0)*b.orig[1] if j==2 else (b.m0-1.)*b.orig[2]
                std=.012 if j==2 else .045
                x=p+rng.normal(size=amount)*strength*std
                q=pivot(b,n,m,s,x,k,chi)
            else:
                t,s=b.orig[4],b.orig[6]
                t=np.maximum(2.00006,t+strength*rng.normal(size=amount)*1.7)
                s=np.maximum(2.00006,s+strength*rng.normal(size=amount)*1.7)
                g=b.T-t-s
                p=(1.-b.n0)*b.orig[1]+rng.normal(size=amount)*strength*.025
                q=b.air(n,m,t,g,p)
            good=np.isfinite(q).all(1)&(np.min(q[:,[4,6]],axis=1)>1.85)&(abs(q[:,:4]).max(1)<.26)
            if not glue:good&=q[:,5]>.000005
            # A loose radius check based on nominal footprints. No ranking
            # uses a guessed glass index or a nonphysical spectrum.
            rr=np.repeat(self.data.r[b.ij],2)
            if glue:rr[:]=rr.max()
            good&=(abs(q[:,:4])*rr).max(1)<1.12
        self.w.stats['analytic_pass']+=int(good.sum())
        return ids[good],q[good]
    def batch(self,j,amount,k=None,chi=0.,amp=1.,glue=False):
        if k is None:k=self.b.a[5]
        back=j>=4
        rows=self.b.right if back else self.b.left
        contacts=(3,j) if glue else (3,)
        ids,xs=self.bulk(j,amount,k,chi,amp,glue)
        out=[]
        for I,row in zip(ids,xs):
            self.w.check()
            a=self.b.a.copy();a[self.blocks[j].sl]=row
            a[5:7]=k
            try:
                p,r=shoot(back,a,I,contacts,rows)
                err=geometry(a,contacts,r,back)
                if err>.6:raise ArithmeticError('large')
                if p[...,9].min()<.06:raise ArithmeticError('grazing')
            except ArithmeticError as e:
                self.w.stats['blocked_'+str(e.args[0])]+=1
                continue
            self.w.stats['side_pass']+=1
            sig=(j,tuple(I[self.blocks[j].ij]),glue)
            out.append(Side(j,a,I,contacts,p,err,p[...,:2],chi,sig))
        return out

def merge(left,right):
    assert left.model[5]==right.model[6] and left.power==right.power
    a=left.model.copy();a[6:16]=right.model[6:16];a[22:32]=right.model[22:32]
    I=left.ids.copy();I[3:]=right.ids[3:]
    return a,I,tuple(sorted(set(left.glue+right.glue)))

def validate(src='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    k=Kernel();drain();w=Budget(35.)
    base=Anchor(src)
    basis=Basis(base,k,4);rng=np.random.default_rng(31)
    g=Generator(basis,rng,w);out=[]
    for j in (2,4):
        b=g.blocks[j]
        p=(1.-b.n0)*b.orig[1] if j==2 else (b.m0-1.)*b.orig[2]
        ans=pivot(b,b.n0,b.m0,b.orig[6],p,base.a[5],0.)
        assert abs(ans-b.orig).max()<3.e-11
    target=spectrum(base.a,base.ids)
    stop=spectrum(base.a,base.ids,stop=6)
    for chi,ck in ((0.,0.),(.0003,-.0003),(-.0005,-.0009)):
        data={}
        for j in ((1,2,4,5,6) if chi==0. else (2,4)):
            data[j]=g.batch(j,128,base.a[5]+ck,chi,amp=.75)
        errs=[]
        for left,right in zip(data[2],data[4]):
            a,I,c=merge(left,right)
            errors=[abs(spectrum(a,I)-target).max(),abs(spectrum(a,I,stop=6)[0]-stop[0]).max(),abs(a[16:32].sum()-base.a[16:32].sum())]
            errs.append(float(max(errors)))
        if chi==0.:
            assert errs
            data[55]=g.batch(5,1024,base.a[5],chi,amp=1.,glue=True)
        assert not errs or max(errs)<1.e-9
        row=dict(chi=chi,curvature_shift=ck,counts={str(j):len(x) for j,x in data.items()},max_error=max(errs) if errs else None)
        print(row,flush=True);out.append(row)
    cnt=k.drain();cnt.update(drain())
    put(ROOT/(src+'_generator.json'),dict(examples=out,counters=cnt,stats=w.stats,cpu=w.elapsed()))
if __name__=='__main__':validate(*sys.argv[1:])
