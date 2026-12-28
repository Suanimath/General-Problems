"""Both orders, exact finite-colour coordinates, real rays and a shared sensor."""
from r2_closure import coordinates,physical,allpairs,G,V,N,names
from base import NC
from duty import pace
from endpoint_seeds import memory
import numpy as np
import time,sys


def proposal(xp,rng,rev,style,n):
    def sample():return rng.random_sample(n)
    u=sample();v=sample();w=sample();x=sample()
    c=sample();d=sample()
    sign=1. if rev else -1.
    mode=style%10
    anchor=None
    exp=xp.exp
    if mode==0:
        a=.5+.4*u
        r=sign*exp(.3+1.1*v)
        g=exp(-7.+4.*w)
        t=exp((-3.35 if rev else -2.3)+2.25*x)
    elif mode==1:
        a=.55+.42*u
        r=sign*exp(-3.+3.8*v)
        g=exp(-5.+4.5*w)
        t=exp(-.3+2.8*x)
    elif mode==2:
        a=.012+1.6*u
        r=sign*exp(-3.5+6.5*v)
        g=exp(-9.+10.*w)
        t=exp(-5.+7.*x)
    elif mode==3:
        a=.18+.8*u
        r=sign*exp(.75+3.2*v)
        g=exp(-11.+8.5*w)
        t=exp(-6.+5.3*x)
    elif mode==4:
        # Permit contrary height signs, including after a possible crossover.
        a=xp.where(u<.5,-exp(-4.+8.5*u),.002+.45*(u-.5))
        r=sign*exp(-4.+6.5*v)
        g=exp(-7.+9.5*w)
        t=exp(-4.+6.8*x)
    elif mode==5:
        a=1.+exp(-5.+6.5*u)
        r=sign*exp(-2.+6.*v)
        g=exp(-7.+8.5*w)
        t=exp(-5.+8.*x)
    else:
        anchors=("r2orb1_0","r2ron1_0","track150","r2orb1_0")if rev else ("plane","r2ron0_0","r2exit","r2fit200")
        anchor=coordinates(anchors[mode-6])[-1]
        scale=1. if style<20 else .2
        a=anchor[0]+scale*.20*(u-.5)
        r=anchor[1]*exp(scale*.65*(v-.5))
        g=anchor[2]*exp(scale*2.8*(w-.5))
        t=anchor[3]*exp(scale*.9*(x-.5))
    if style<10:
        phi=0.*c;kap=0.*d
    elif style<20:
        phi=(c-.3)*.00092
        kap=-phi+(d-.5)*.00036
    else:
        phi=(anchor[4] if anchor is not None else .00019)+.00020*(c-.5)
        kap=-phi+(anchor[5]+anchor[4] if anchor is not None else 0.)+.00013*(d-.5)
    return xp.stack((a,r,g,t,phi,kap),axis=1)


def choose(xp,raw,z,h,glass,style):
    a,r,g,u,phi,kap=raw.T
    c0,c1,c2,c3,d2,d3,A,P,fc,_,b,act,lng=h.T
    t1=10.*z[:,3];t2=10.*z[:,5]
    m=glass[:,1,1]
    second=(m-1.)*(c2-c3+(m-1.)*t2*c2*c3/m)
    ok=(xp.isfinite(z).all(axis=1)&xp.isfinite(h).all(axis=1)&
        (t1>=1.7)&(t2>=1.7)&(t1<=6000.)&(t2<=6000.)&(10.*z[:,4]<6000.)&
        (A>.575)&(A<90.)&(xp.abs(fc)<.113)&
        (xp.abs(act-phi)<2.e-10)&(xp.abs(lng-kap)<2.e-10)&
        (xp.maximum(abs(c0),abs(c1))*xp.maximum(1.,abs(a))*6.25<.977)&
        (xp.maximum(abs(c2),abs(c3))*xp.maximum(abs(b),A)*6.25<.977)&
        (r*second<0.))
    if style%10 in (1,8):
        slot=xp.where(c3<0.,11,3)
    else:
        slot=xp.where(c0>0.,10,0)
    return ok,slot.astype(xp.int32)


def probe(z,g,s,k=12):
    from gpu import grids,merit,cp
    y=grids(z,g,s,k,.0001)[:,0,:-NC]
    up=z.copy();up[:,6]+=2.
    dy=grids(up,g,s,k,.0001)[:,0,:-NC]-y
    delta=-cp.sum(y*dy,axis=1)/cp.maximum(1.e-22,cp.sum(dy*dy,axis=1))
    z[:,6]+=2.*cp.clip(delta,-4.5,4.5)
    y=grids(z,g,s,k,.0001)[:,0]
    return cp.sqrt(merit(y,.087))*1.e3


def scan(tag,seed,per,styles,batch=65536,constructor=None):
    from gpu import grids,merit,cp
    start=time.monotonic()
    catalog=cp.asarray(G)
    P=allpairs()
    rng=cp.random.RandomState(seed)
    print("GPU",cp.cuda.runtime.getDeviceProperties(0)['name'],"pairs",len(P),"seed",seed,"styles",styles)
    trace=[];count=[]
    for rev in (0,1):
        pairs=P[:,::-1]if rev else P
        Q=cp.ascontiguousarray(cp.asarray(pairs,dtype=cp.int32))
        for pattern in styles:
            raw=[];admitted=0;ray_ok=0
            for j in range(0,len(Q),batch):
                pace(cp)
                q=Q[j:j+batch]
                g=cp.ascontiguousarray(catalog[q])
                if constructor is None:
                    x=proposal(cp,rng,rev,pattern,len(q))
                    z,h=physical(cp,g,x)
                    mask,s=choose(cp,x,z,h,g,pattern)
                else:
                    x,z,h,mask,s=constructor(cp,rng,rev,pattern,g)
                idx=cp.flatnonzero(mask)
                admitted+=len(idx)
                if not len(idx):continue
                costs=cp.empty(len(idx))
                for k in range(0,len(idx),8192):
                    pace(cp)
                    sl=slice(k,k+8192);u=idx[sl]
                    zs=cp.ascontiguousarray(z[u])
                    costs[sl]=probe(zs,cp.ascontiguousarray(g[u]),s[u])
                    z[u]=zs
                good=cp.flatnonzero(costs<250.)
                ray_ok+=len(good)
                if not len(good):continue
                ix=good[cp.argsort(costs[good])[:per]]
                a=idx[ix]
                raw.append((z[a].get(),q[a].get(),s[a].get(),costs[ix].get(),x[a].get(),
                            h[a].get(),np.full(len(a),pattern+100*rev)))
            best=1.e30
            if raw:
                row=list(map(np.concatenate,zip(*raw)))
                sel=np.argsort(row[3])[:per*6]
                best=row[3][sel[0]]
                trace.append([d[sel]for d in row])
            count.append([rev,pattern,len(pairs),admitted,ray_ok,best])
            print("row",rev,pattern,admitted,ray_ok,best,"seconds",round(time.monotonic()-start,2))
        memory("order done")
    z,i,s,c,coord,h,source=map(np.concatenate,zip(*trace))
    np.savez('models/'+tag+'.npz',z=z,i=i,s=s,c=c,coord=coord,h=h,source=source,
             counts=np.array(count))
    print('totals',np.sum(np.array(count),axis=0)[2:5],'selected',len(z),'elapsed',time.monotonic()-start)


if __name__=='__main__':
    name=sys.argv[1]
    seed,per=map(int,sys.argv[2:4])
    patterns=list(map(int,sys.argv[4:]))
    scan(name,seed,per,patterns)
