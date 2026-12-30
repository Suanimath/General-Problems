"""Regenerate and pair the two three-lens groups across the true S6 stop.

Each regenerated pair exactly preserves its d-line ABCD matrix, the
physical length and the shared stop curvature. All rows are catalogue
triplets. Rank by chromatic transfer, or by the real spherical covector
mismatch including the two orthogonal off-axis directions.
"""
import json,os,sys,hashlib,time,platform
from dataclasses import dataclass
from collections import Counter
from scipy.spatial import cKDTree
import numpy as np
from r5rest_momentum import qc,OUT,Basis,shoot,drain,sofile
from r5rest_engine import Work,End,State,choose_glass,finish_candidates,count
from r5rest_chart import matrix
from r5rest_inverse import half
from r5rest_trace import beam

P=(0,1,3,4)
def coeff(a,j,n):
    k=2*j
    p,q=n[...,0],n[...,1]
    return matrix(a[...,k]*(p-1.),a[...,k+1]*(1.-p),a[...,k+2]*(q-1.),a[...,k+3]*(1.-q),
                  a[...,12+k]/p,a[...,14+k]/q,a[...,13+k])

def reconstruct(b,j,labels,rng,glue):
    original=b.a
    I=b.I
    labels=np.asarray(labels)
    B=len(labels)
    a=np.broadcast_to(original,(B,24)).copy()
    k=j*2
    n,m=qc.G[labels,1].T
    A,W,C,D=coeff(original,j,qc.G[I[j:j+2],1])
    t0,g0,s0=a[:,12+k:15+k].T
    T=t0+g0+s0
    amp=rng.choice([0.,.002,.008,.035,.1],B,p=[.18,.16,.32,.21,.13])
    z=rng.normal(size=(3,B))*amp
    s=np.clip(s0+z[0]*np.minimum(4.,s0),2.000002,T-2.000002)
    if glue:
        g=0.*s
        if j==1:
            d=D+W*(1.-m)*a[:,5]
            s=(W-T/n)/(d/m-1./n)
        t=T-s;u=t/n;v=s/m
        h=(u+v-W)/(u*v)/(m-n)
        p=h*(1.-n);q=h*(m-1.)
    elif j==1:
        # Preserve the actual S6 curvature for independent rear matching.
        d=D+W*(1.-m)*a[:,5]
        q=(m-1.)*(a[:,4]+.04*z[1]);v=s/m
        J=W-v*d
        g=(J-(T-s)/n)/(J*q+d-1./n)
        t=T-s-g;u=t/n
        p=(1.-(g+u)*q-d)/(u*(1.-g*q))
    else:
        g=np.minimum(g0*np.exp(3.*z[1]),T-4.000004)
        s=np.minimum(s,T-g-2.000002)
        t=T-s-g;u=t/n;v=s/m
        p=(1.-n)*(a[:,k+1]+.035*z[2])
        q=(u+v+g-u*(g+v)*p-W)/(v*(g+u-g*u*p))
    c=(1.-(g+v)*p-v*q+g*v*p*q-A)/(W*(n-1.))
    f=(1.-u*p-(g+u)*q+u*g*p*q-D)/(W*(1.-m))
    a[:,k]=c;a[:,k+1]=p/(1.-n);a[:,k+2]=q/(m-1.);a[:,k+3]=f
    if glue:a[:,k+2]=a[:,k+1]
    if j==1:a[:,5]=original[5]
    a[:,12+k]=t;a[:,13+k]=g;a[:,14+k]=s
    return a

def mechanics(a,rim,mask,back):
    r=np.repeat(np.maximum(rim[::2],rim[1::2])+1.e-6,2)
    for i in P:
        if mask&(1<<i):
            h=slice(2*i,2*i+4);r[h]=max(r[h])
    rng=np.arange(6,12) if back else np.arange(6)
    cap=abs(a[rng])*r[rng]
    if cap.max()>=.99999:raise ArithmeticError('cap')
    h=np.array([x for x in rng[:-1]if not(x%2 and mask&(1<<(x//2)))])
    R=np.minimum(r[h],r[h+1])
    def sag(c):return c*R*R/(1.+np.sqrt(1.-np.square(c*R)))
    d=a[12+h]
    e=d+sag(a[h+1])-sag(a[h])
    return float(max(0.,np.max(np.where(h%2,1.e-6,2.000001)-d),np.max(np.where(h%2,1.e-6,1.000001)-e)))

@dataclass
class Piece:
    a:np.ndarray
    I:np.ndarray
    mask:int
    p:np.ndarray
    violation:float
    j:int

def draw(b,work,rng,j,n=80,glue=False):
    N=choose_glass(rng,b.I[j:j+2],n,False)
    work.stats['generated']+=n
    with np.errstate(all='ignore'):
        a=reconstruct(b,j,N,rng,glue)
    k=j*2;back=j>=3
    labels=np.broadcast_to(b.I,(n,6)).copy()
    labels[:,j:j+2]=N
    change=(abs(qc.G[labels]-qc.G[b.I]).max(axis=(1,2))>2.e-5)
    # Exclude pure near-duplicate switches so a returned known LF6/E-LF6
    # sibling cannot dominate the structural search.
    allowed=change|glue
    valid=np.isfinite(a).all(1)&(abs(a[:,:12]).max(1)<.25)&(a[:,12:23:2].min(1)>1.75)
    if not glue:valid&=a[:,13+k]>.0
    else:valid&=(N[:,0]!=N[:,1])
    work.stats['analytic_pass']+=int(np.sum(valid&allowed))
    dest=[]
    mask=1<<j if glue else 0
    for i in np.flatnonzero(valid&allowed):
        work.check()
        try:
            r,h=shoot(back,a[i],labels[i],mask,b.R,b.right if back else b.left)
            margin=mechanics(a[i],h,mask,back)
        except ArithmeticError:
            work.stats['side_invalid']+=1;continue
        if margin>.6:continue
        dest.append(Piece(a[i],labels[i],mask,r[...,:2],margin,j))
    work.stats['side_pass']+=len(dest)
    return dest

def spectrum(a,I,left):
    n=qc.G[I]
    A=np.ones(n.shape[::2]);D=A.copy();C=0.*A
    B=0.*A if left else a[:,17,None]*A
    for i in (range(6) if left else range(6,12)):
        v=n[:,i//2]
        p=a[:,i,None]*(v-1.)*(1.-2*(i%2))
        C-=p*A;D-=p*B
        if i!=5:
            g=a[:,12+i,None]/v if not i%2 else a[:,12+i,None]
            A+=g*C;B+=g*D
    return np.stack([A,B,C,D],-1).reshape(len(I),3,2,2)
def features(b,bank,mode,back):
    if mode=='matrix':
        L=half(b.a,b.I[None,:],True);R=half(b.a,b.I[None,:],False)
        cur=spectrum(np.stack([q.a for q in bank]),np.stack([q.I for q in bank]),not back)
        M=-(cur-R)@L if back else R@(cur-L)
        v=np.array([b.R/L[0,1,0,0],np.tan(np.deg2rad(14.))])
        out=((M*v*np.array([1.,.42])[:,None])*1.e3).reshape(len(bank),-1)
    else:
        p=np.stack([q.p for q in bank])
        delta=np.einsum('fwnij,bfwnj->bfwni',b.J,p-b.B[...,0:2])
        weights=np.sqrt(b.W/15.)[:,None]
        d=b.center(delta)*weights*1.e3
        out=d.reshape(len(bank),-1)
        if mode=='directional':
            # FC difference at large fields is an additional proposal prior,
            # not a separate focus adjustment or any change in scoring.
            q=(d[:,2:,0]-d[:,2:,2]).reshape(len(bank),-1)
            out=np.column_stack([out,.45*q])
    pen=9.*np.asarray([q.violation for q in bank])
    return np.column_stack([out,pen if back else 0.*pen,0.*pen if back else pen])

def couple(L,R,b,mode,work):
    A=features(b,L,mode,False);B=features(b,R,mode,True)
    work.check()
    result=[]
    for switch,(ref,query) in enumerate(((A,B),(B,A))):
        k=min(4,len(ref))
        d,j=cKDTree(ref).query(query,k=k,workers=1)
        i=np.repeat(np.arange(len(query)),k)
        l,r=(i,j.ravel())if switch else (j.ravel(),i)
        result.extend((float(q),int(a),int(b))for q,a,b in zip(d.ravel(),l,r))
    seen=set()
    for score,i,j in sorted(result):
        if i==0 and j==0 or (i,j) in seen:continue
        seen.add((i,j))
        p=L[i];q=R[j]
        z=p.a.copy();z[6:12]=q.a[6:12];z[18:24]=q.a[18:24]
        I=p.I.copy();I[3:]=q.I[3:]
        x=b.pack(z,I)
        yield score,x,I,p.mask|q.mask

def reservoir(b,w,seed,mode):
    rng=np.random.default_rng(seed)
    table={}
    step=0
    try:
        while True:
            w.check();step+=1
            L=[Piece(b.a,b.I,0,b.F[...,:2],0.,-1)]
            R=[Piece(b.a,b.I,0,b.B[...,:2],0.,-1)]
            for j in P:
                arr=L if j<2 else R
                arr.extend(draw(b,w,rng,j))
                arr.extend(draw(b,w,rng,j,24,True))
            w.stats['restarts']+=1
            for k,(score,x,I,m) in enumerate(couple(L,R,b,mode,w)):
                w.check()
                if k==94:break
                key=(tuple(I),m)
                if key not in table or score<table[key][0]:table[key]=(score,x,I,m)
    except End:pass
    return sorted(table.values(),key=lambda r:r[0])

def optimize(key,mode,seed,seconds):
    drain()
    w=Work(seconds)
    b=Basis(key,2,4)
    w.limit=w.start+seconds*.20
    ranked=reservoir(b,w,seed,mode)
    w.stats['distinct']=len(ranked)
    w.limit=w.start+.82*seconds
    new=[]
    try:
        for _,x,I,m in ranked:
            w.check()
            raw=w.state(x,I,m,5,6.)
            if raw is None:continue
            w.stats['valid_jump']+=1
            if m:w.stats['bonded']+=1
            got=w.optimize(raw,5,6.,20)
            if got is not None:new.append(got)
    except End:pass
    new.sort(key=lambda q:q.cost)
    _,finish,_,_=finish_candidates(w,new,[],None)
    best=sorted([r for r in finish if r.gap>=-5.e-7 and r.distloss==0.],key=lambda r:r.rms)
    cpu=time.process_time()-w.start
    return dict(config=dict(anchor=key,method=mode,seed=seed,budget_cpu_s=seconds),
           stats=w.stats,coarse=[r.record() for r in new[:4]],completed=[r.record() for r in finish],
           proxy_pass=len(best),proxy_total=len(finish),proxy_rms_um=best[0].rms if best else None,
           cpu=cpu,wall=time.monotonic()-w.wall,within_cap=cpu<=seconds,
           audit_rays=b.audit_rays,rays=count(),sides=drain())
def run(tag='couple',seconds='4',keys='f4n1,f4c,f4gAlt',seeds='31,71,123',methods='matrix,covector,directional'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    assert tag.isidentifier()
    root=OUT/tag;root.mkdir(exist_ok=True)
    versions={str(k):qc.sha(k)for k in ['r5rest_momentum.py','r5rest_pair.py','r5rest_engine.py',sofile(),'r5rest_runs/trace.so',
              'glass.json','excluded.json','runs/q4_catalog.json']}
    spec=dict(platform=platform.python_version(),numpy=np.__version__,seconds=seconds,keys=keys,seeds=seeds,methods=methods,files=versions)
    if (root/'precommit.json').exists():assert qc.read(root/'precommit.json')==spec
    else:qc.save(root/'precommit.json',spec)
    for seed in map(int,seeds.split(',')):
        for key in keys.split(','):
            for mode in np.random.default_rng(seed).permutation(methods.split(',')):
                p=root/(f'{key}_{seed}_{mode}.json')
                if p.exists():continue
                r=optimize(key,str(mode),seed,float(seconds))
                tmp=p.with_suffix('.tmp');qc.save(tmp,r);tmp.replace(p)
                print(key,seed,mode,r['cpu'],r['stats']['distinct'],r['proxy_rms_um'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
