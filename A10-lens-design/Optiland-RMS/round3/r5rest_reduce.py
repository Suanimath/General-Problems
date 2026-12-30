"""Bridge US03560079: reduce an isolated adjacent pair to one real thick lens.

Each of the three legal pair choices has 1,501 material replacements. The d-line
matrix at the replacement's two vertices is held exactly, but the physical
distance, entrance-angle mapping at a displaced stop and aberrations change.
"""
import numpy as np
import json,sys,math
from pathlib import Path
from r5rest_engine import qc,End,Work,S,OUT,clock
from r5rest_chart import matrix
from r5rest_link import canon,REF

def raw(row=REF):
    x=np.asarray(row['lens'],float)
    glass=np.flatnonzero(x[:,2]>1.001)
    I=np.array([canon(x[j,2])[0] for j in glass])
    d=qc.G[I,1]
    a=(d-1)*x[glass,0]
    b=-(d-1)*x[glass+1,0]
    e=x[glass,1]/d
    g=np.array([x[i+1:j,1].sum() for i,j in zip(glass,[*glass[1:],len(x)])])
    bond=np.diff(glass)==1
    return I,a,b,e,g,bond

def full(a,b,e,g):
    A=B=C=D=0.
    A=D=1.
    for m,(p,q,r,t) in enumerate(zip(a,b,e,g)):
        C=C-p*A;D=D-p*B
        A=A+C*r;B=B+D*r
        C=C-q*A;D=D-q*B
        if m+1<len(a):A=A+t*C;B=B+t*D
    return np.array([A,B,C,D])

def reduce(j,row=REF):
    I,a,b,e,g,bond=raw(row)
    assert len(I)==7 and j+1<len(I)
    assert not (j>0 and bond[j-1]) and not (j<5 and bond[j+1])
    M=full(a,b,e,g)
    G=qc.G[I]
    f=(G-1)/(G[:,1:2]-1)
    t=G[:,1:2]/G
    k=j+1
    pair=np.stack(matrix(a[j]*f[j],b[j]*f[j],a[k]*f[k],b[k]*f[k],
                         e[j]*t[j],e[k]*t[k],g[j]),-1)
    A,B,C,D=pair[1]
    assert abs(A*D-B*C-1)<1e-10 and B>0
    p=(1-A)/B
    q=(1-D)/B
    P=(a[j]+b[j])/G[j,1]+(a[k]+b[k])/G[k,1]
    # Parallel family with the same paraxial matrix at d.
    ids=qc.catalogue
    n=qc.G[ids];h=(n-1)/(n[:,1:2]-1);z=B*n[:,1:2]/n
    mat=np.stack([1-z*p*h,z,-p*h-q*h+z*p*q*h*h,1-z*q*h],-1)
    np.testing.assert_allclose(mat[:,1]-pair[1],0.,atol=2e-13)
    c=((mat-pair)*np.array([1.,.05,25.,1.]))**2
    colour=c.sum((1,2))
    petz=((p+q)/n[:,1]-P)**2
    # Construct the six-slot state. The final distance belongs to the detector.
    a=np.delete(a,k);a[j]=p
    b=np.delete(b,k);b[j]=q
    e=np.delete(e,k);e[j]=B
    g=np.delete(g,j)
    mask=sum(int(v)<<i for i,v in enumerate(np.delete(bond,j)))
    labels=np.tile(np.delete(I,k),(len(ids),1))
    labels[:,j]=ids
    state=np.zeros((len(ids),43))
    state[:,25:]=qc.h[labels].reshape(len(ids),18)
    state[:,:12:2]=a/S
    state[:,1:12:2]=-b/S
    state[:,12:23:2]=e*1.65
    state[:,13:23:2]=g[:-1]
    state[:,23]=5.
    state[:,24]=(g[-1]+M[0]/M[2])/.05
    err=float(np.max(abs(M-full(a,b,e,g))))
    assert err<2e-12
    z,_=qc.unpack(state)
    for i in range(5):
        if (mask>>i)&1:
            assert np.max(abs(z[:,2*i+1]-z[:,2*i+2]))<1e-12
            assert np.max(abs(z[:,13+2*i]))==0.
    assert np.max(abs(state[:,25:]-qc.h[labels].reshape(len(ids),18)))==0
    return state,labels,mask,9 if j==1 else 11,colour,petz,dict(B=B,A=A,C=C,D=D,p=p,q=q,
                airmask=int(mask),efl=-1./M[2],old_BFD_mm=g[-1],max_transfer_error=err)
def run(tag='reduce',seconds='5'):
    seconds=float(seconds)
    trial=OUT/tag
    trial.mkdir(exist_ok=True)
    rows=[]
    for j in (1,3,5):
        for mode in ('random','petzval','chromatic','combined','track','joint'):
            path=trial/(f'pair{j}_{mode}.json')
            if path.exists():
                data=qc.read(path)
                assert data['budget']==seconds
                rows.append(data);continue
            work=Work(seconds)
            Y,L,mask,slot,colour,petz,src=reduce(j)
            work.slot=slot
            feasible=np.ones(len(Y),dtype=bool)
            changes=np.zeros(len(Y))
            if mode in ('track','joint'):
                from r5rest_track import restore
                Y,feasible,_,changes=restore(Y,L,mask)
            rng=np.random.default_rng([851,j])
            order=dict(random=rng.permutation(len(L)),petzval=np.argsort(petz),
                      chromatic=np.argsort(colour),combined=np.argsort(colour+(.5*25)**2*petz),
                      track=np.argsort(colour+(.5*25)**2*petz),
                      joint=np.argsort(colour+(.5*25)**2*petz+1.e-5*changes))[mode]
            order=order[feasible[order]]
            done=[];pos=-1
            work.limit=work.end-.004
            try:
                for pos,u in enumerate(order):
                    cand=work.state(Y[u].copy(),L[u].copy(),mask,5,2.)
                    if cand is None:continue
                    for level,weight,n in ((5,2.,40),(7,6.,40),(13,30.,35),(14,600.,15)):
                        cand=work.optimize(cand,level,weight,n)
                        if cand is None:break
                    if cand is not None:done.append(cand)
            except End:pass
            elapsed=clock()-work.start
            valid=sorted([z for z in done if z.distloss==0 and z.gap>=-5e-7],key=lambda z:z.rms)
            best=sorted(done,key=lambda z:z.cost)
            data=dict(pair=j,mode=mode,slot=slot,budget=seconds,elapsed=elapsed,wall=__import__('time').monotonic()-work.wall,
                      rays=count_restore(),stats=work.stats,src=src,labels=len(L),projected=len(order),attempted=pos+1,completed=len(done),
                      proxy_valid=len(valid),top=[z.record() for z in best[:3]],valid=[z.record() for z in valid[:3]])
            tmp=path.with_suffix('.tmp')
            qc.save(tmp,data);tmp.replace(path)
            rows.append(data)
            print(j,mode,pos,len(done),len(valid),valid[0].rms if valid else None,best[0].cost if best else None,elapsed,flush=True)
    qc.save(trial/'summary.json',[{k:v for k,v in z.items() if k not in ('top','valid')} for z in rows])
def count_restore():
    from r5rest_trace import count
    return count()
if __name__=='__main__':run(*sys.argv[1:])
