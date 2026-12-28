"""Geometry-aware matching of relaxed optics to discrete materials."""
from r2_extended import extend
extend()
from r2_relax import evaluate,run as relax,space
from gpu import cp,grids,merit
from base import G,N,V,unique,names,NC,load,measure
from r2_curvature import SG
from duty import pace
from endpoint_seeds import memory
import numpy as np
import json,sys,time
from pathlib import Path

kernel=cp.RawModule(code=Path("r2_project.cu").read_text(),options=("--std=c++17",))
table=np.column_stack((space[unique],V[unique]))


def local(u,s,damping):
    # Fixed EFL and stop; only x[0:7] move. Include the penalty tangent of
    # nearly active inequalities when estimating projection cost.
    y=evaluate(u,s,2,True)
    y[:,:,-NC:]*=.45*(y[:,0:1,-NC:]>=-3.e-5)
    y*=1000.
    J=y[:,1:8]
    C=cp.concatenate([y[:,:1],y[:,10:16]],axis=1)
    a=1.64+.1*u[:,9]
    b=1.64+.1*u[:,12]
    # Hold first-order power and reduced thickness during spectral transport.
    for l,m,k in ((0,a,1),(1,a,1),(2,b,4),(3,a,1),(5,b,4)):
        shift=(-.1/(m-1.)if l<3 else .1/m)*u[:,l]
        C[:,k]+=J[:,l]*shift[:,None]
    J=J*cp.asarray(SG)[None,:,None]
    Jt=J.transpose(0,2,1)
    U=-cp.linalg.solve(J@Jt+damping*cp.eye(7)[None],J@C.transpose(0,2,1))
    R=C+U.transpose(0,2,1)@J
    K=R@R.transpose(0,2,1)+damping*U.transpose(0,2,1)@U
    return cp.ascontiguousarray(U),cp.ascontiguousarray(K)


def raw(q,u,k,reverse,rho):
    B=len(k);M=len(q)
    c=cp.empty((B,2,M));j=cp.empty(c.shape,dtype=cp.int32)
    x=cp.ascontiguousarray(u[:,9:])
    kernel.get_function('closest')((B*2*M,),(128,),(q,x,k,reverse,np.int32(M),np.float64(rho),c,j))
    return c,j


def verify(c,j,u,k,rev,rho):
    # All feasible alternatives with one glass fixed in either position.
    errors=[]
    for b in range(min(2,len(c))):
        for flip in (0,1):
            for row in [10,94,418,876,1321,1495]:
                d=np.ones((len(table),7))
                anchor=table[row,3]
                d[:,1:4]=(table if flip else table[row]) [ ..., :3]-u[b,9:12]
                d[:,4:]=(table[row] if flip else table)[...,:3]-u[b,12:15]
                left=table[:,3] if flip else anchor
                right=anchor if flip else table[:,3]
                ok=left>right if rev[b] else left<right
                if not np.any(ok):continue
                r2=np.sum(d[:,1:]**2*np.array([1.,.6,.18,1.,.6,.18]),axis=1)
                value=np.sum((d@k[b])*d,axis=1)+rho*r2*r2
                value[~ok]=np.inf
                obj=c[b,flip,row]
                idx=j[b,flip,row]
                assert ok[idx]
                err=max(abs(value.min()-obj),abs(value[idx]-obj))
                assert err<2.e-8*(1.+abs(obj))
                errors.append(err)
    print("conditional projection checked",len(errors),"max abs cost deviation",max(errors))
    return max(errors)


def bank(cap):
    saved=[];seen=set()
    def add(z,i,s):
        if s==0 and z[0]>0.:s=10
        if s not in (0,3,10,11):return
        key=(int(i[0]),int(i[1]),int(s),int(np.floor(z[3]/4)))
        if key in seen:return
        saved.append((z.copy(),i.copy(),int(s)))
        seen.add(key)
    for tag in ("plane","r2exit","r2finite","r2fit180","r2fit200","r2reverse","r2quartz","r2silica"):
        add(*load(tag))
    for tag,lim in [('r2latentfit',48),('r2atlasfinal',20),('r2bac',20),
           ('r2ch',48),('r2fcfit',36),('r2ron0',50),('r2po0',34),
           ('r2orb0',36),('r2orb1',12),('r2po1',12),('r2ron1',12),
           ('r2silicafit',8),('r2ch_coarse',96)]:
        with np.load('models/'+tag+'.npz')as f:
            z,i,s,c=[f[k]for k in ('z','i','s','c')]
        n=len(saved)
        for j in np.argsort(c):
            if c[j]>2.50 or len(saved)-n>=lim:break
            add(z[j],i[j],s[j])
    z,i,s=map(np.stack,zip(*saved[:cap]))
    print("anchors",len(z),np.unique(s,return_counts=True))
    return np.ascontiguousarray(z),np.ascontiguousarray(i),s


def solutions(u,s,U,x,c,j):
    b=len(u);m=len(x);n=m*2
    index=cp.arange(m,dtype=cp.int32)
    primary=cp.stack((cp.broadcast_to(index,(b,m)),j[:,1]),axis=1)
    secondary=cp.stack((j[:,0],cp.broadcast_to(index,(b,m))),axis=1)
    key=cp.stack((primary,secondary),axis=-1).reshape(b,n,2)
    spec=x[key][:,:,:,:3].reshape(b,n,6)
    h=spec-u[:,None,9:]
    d=cp.concatenate([cp.ones((b,n,1)),h],axis=-1)
    ds=d@U.transpose(0,2,1)
    length=cp.sqrt(cp.sum(ds**2,axis=2))
    ds*=cp.minimum(1.,4.8/cp.maximum(length,1.e-12))[:,:,None]
    z=cp.broadcast_to(u[:,None,:9],(b,n,9)).copy()
    z[:,:,:7]+=ds*cp.asarray(SG)[None,None,:]
    old=1.64+.1*u[:,9::3]
    new=1.64+.1*spec[:,:,::3]
    z[:,:,0:2]*=((old[:,None,0]-1.)/(new[:,:,0]-1.))[:,:,None]
    z[:,:,2]*=(old[:,None,1]-1.)/(new[:,:,1]-1.)
    z[:,:,3:6:2]*=new/old[:,None,:]
    ids=cp.asarray(unique)[key]
    allz=cp.ascontiguousarray(z.reshape(-1,9));glass=cp.ascontiguousarray(cp.asarray(G)[ids.reshape((-1,2))])
    stops=cp.ascontiguousarray(cp.repeat(s,n))
    raw=cp.empty(b*n)
    for k in range(0,len(raw),12288):
        pace(cp)
        sl=slice(k,k+12288)
        raw[sl]=cp.sqrt(merit(grids(allz[sl],glass[sl],stops[sl],12,.0001)[:,0],.098))*1.e3
    raw=raw.reshape(b,n)
    loss=raw+.003*cp.sqrt(cp.maximum(0.,c.reshape(b,n)))
    ix=cp.argsort(loss,axis=1)[:,:70]
    rows=cp.arange(b)[:,None]
    return (z[rows,ix].get(),ids[rows,ix].get(),raw[rows,ix].get(),
            c.reshape(b,n)[rows,ix].get(),length[rows,ix].get())


def execute(tag,cap):
    t0=time.monotonic()
    z,i,s=bank(cap)
    x=cp.asarray(table)
    rev=(V[i[:,0]]>V[i[:,1]]).astype(np.int32)
    lat=np.concatenate([z,space[i].reshape(len(i),6)],axis=1)
    stages=[(lat,np.zeros(len(lat)),0.)]+relax(z,i,s)
    retained=[];checks=[]
    for k,(W,before,weight) in enumerate(stages):
        err=0.;seen=0
        for a in range(0,len(z),24):
            pace(cp)
            sl=slice(a,a+24)
            u=cp.ascontiguousarray(cp.asarray(W[sl]))
            slot=cp.asarray(s[sl],dtype=cp.int32)
            reverse=cp.asarray(rev[sl])
            damping=.00065 if k%2 else .0025
            rho=.00060 if k<2 else .00019
            U,K=local(u,slot,damping)
            c,j=raw(x,u,K,reverse,rho)
            if a==0:
                err=verify(c.get(),j.get(),u.get(),K.get(),rev[sl],rho)
            y,p,v,pred,l=solutions(u,slot,U,x,c,j)
            n=len(y);B=y.shape[1]
            retained.append((y.reshape(-1,9),p.reshape(-1,2),np.repeat(s[sl],B),
               v.ravel(),pred.ravel(),l.ravel(),np.repeat(np.arange(a,a+n),B),np.full(n*B,k)))
            seen+=n
        checks.append((k,weight,seen,err,damping,rho))
        print("phase",k,"elapsed",round(time.monotonic()-t0,2))
        memory("projection")
    Z,I,S,c,pred,l,origin,source=map(np.concatenate,zip(*retained))
    eligible=np.isfinite(c)&(c<90.)&(pred<1.e9)
    order=np.flatnonzero(eligible)
    score=c+.018*np.sqrt(np.maximum(pred,0.))+.001*l
    order=order[np.argsort(score[order])]
    geom=np.clip((Z[:,3]/3.).astype(np.int64),0,10)
    key=(geom*100+S)*10000000+4096*I[:,0]+I[:,1]
    _,j=np.unique(key[order],return_index=True)
    rank=order[np.sort(j)]
    select=rank[:16384]
    print("ranked",len(c),"screened",len(order),"unique",len(rank),"selected",len(select))
    np.savez('models/'+tag+'.npz',z=Z[select],i=I[select],s=S[select],c=c[select],
       pred=pred[select],origin=origin[select],source=source[select],checks=np.array(checks),
       seed_i=i,seed_z=z,seed_s=s,chosen=np.bincount(source[select],minlength=4),
       # Internal free-material diagnostics; never exported as a prescription.
       latent_coordinates=np.stack([q[0]for q in stages]))
    print("best coarse",c[select[0]],*[names[k]for k in I[select[0]]],
          "seconds",round(time.monotonic()-t0,2))
    memory("metric done")


if __name__=='__main__':execute(sys.argv[1],int(sys.argv[2]))
