"""Frozen-geometry all-pairs inverse across the true stop.

L maps the first vertex to S6. R maps S6 to the fixed sensor. Instead of
approximating a product by L/R perturbations, query the left operator against
R(j)^(-1) R0 L0, for all three wavelengths. Only the ranking metric differs
from a norm on the output, since its factor uses R0. This step runs no rays.
"""
import numpy as np
from scipy.spatial import cKDTree
from r5rest_trace import qc,OUT
from r5rest_frozen import Fixed

def half(physical,I,left):
    n=qc.G[I]
    c=physical[:12]
    t=physical[12:]
    A=np.ones(n.shape[::2]);D=A.copy()
    B=0.*A if left else t[5]*A
    C=0.*A
    for i in (range(6) if left else range(6,12)):
        k=n[:,i//2]
        p=c[i]*(k-1.)*(1 if not i%2 else -1)
        C-=p*A;D-=p*B
        if i!=5:
            g=t[i]/k if i%2==0 else t[i]
            A+=g*C;B+=g*D
    return np.stack((A,B,C,D),-1).reshape(len(I),3,2,2)
def inv(m):
    t=m.copy()
    t[...,0,0]=m[...,1,1];t[...,1,1]=m[...,0,0]
    t[...,0,1]*=-1;t[...,1,0]*=-1
    return t
def candidates(I,start):
    labels=np.broadcast_to(I,(3*(len(qc.catalogue)-1),6)).copy()
    p=0
    for i in range(start,start+3):
        z=qc.catalogue[qc.catalogue!=I[i]]
        assert len(z)==len(qc.catalogue)-1
        labels[p:p+len(z),i]=z
        p+=len(z)
    return labels
def assemble(solver,k=8,check=lambda:None):
    ref=solver.I
    geom=solver.orig
    fr=candidates(ref,0);re=candidates(ref,3)
    L0=half(geom,ref[None,:],True)
    R0=half(geom,ref[None,:],False)
    M0=R0@L0
    c=geom[:12:2]-geom[1:12:2]
    def petz(I):
        n=qc.G[I,1]
        return ((n-1.)*c/n).sum(-1)
    P0=petz(ref)
    L=half(geom,fr,True)
    R=half(geom,re,False)
    assert np.max(abs(R@inv(R)-np.eye(2)))<2.e-12
    check()
    b=abs(geom[23])
    # Apply the same aperture/field scaling in all three spectral blocks.
    h=np.array([solver.radius/L0[0,1,0,0],np.tan(np.deg2rad(14.))])
    scale=np.array([1.,.04*b])[:,None]
    def encode(delta,stop,P):
        mat=((R0@delta)*h*scale).reshape(len(delta),-1)
        return np.column_stack((mat,.03*(stop*h).reshape(len(mat),-1),8.*P))
    A=encode(L-L0,L[:,:,0]-L0[:,:,0],petz(fr)-P0)
    B=encode(inv(R)@M0-L0,np.zeros_like(L[:,:,0]),P0-petz(re))
    near=cKDTree(A)
    far=cKDTree(B)
    small=[]
    for which,t,v in ((0,near,B),(1,far,A)):
        for a in range(0,len(v),256):
            check()
            q,z=t.query(v[a:a+256],k=k,workers=1)
            i=np.repeat(np.arange(a,a+len(z)),k)
            l=z.ravel()
            small.append((q.ravel(),l,i) if which==0 else (q.ravel(),i,l))
    costs,ii,jj=(np.concatenate(v) for v in zip(*small))
    check()
    u=np.unique(ii*len(re)+jj,return_index=True)[1]
    ii=ii[u];jj=jj[u];costs=costs[u]
    # Stable candidate-specific transfer recheck. Retain the common stop and
    # Petzval terms. The exact sensor matrix can be recomputed at low cost.
    select=np.argsort(costs)[:min(12000,len(costs))]
    cands=fr[ii[select]].copy()
    cands[:,3:]=re[jj[select],3:]
    check()
    real=(((R[jj[select]]@L[ii[select]])-M0)*h*scale).reshape(len(select),-1)
    other=(A[ii[select],12:]-B[jj[select],12:])
    out=np.sqrt(np.square(real).sum(1)+np.square(other).sum(1))
    rank=np.argsort(out)
    d=dict(front=len(fr),rear=len(re),implicit_pairs=len(fr)*len(re),retrieved=len(costs),
           rechecked=len(select),best=float(out[rank[0]]),median=float(np.median(out)),
           max_norm_residual=float(abs(out-costs[select]).max()))
    return cands[rank],d

def validate():
    rec=[]
    for key in ('f4n1','f4c','f4gAlt'):
        fixed=Fixed(key)
        labels,d=assemble(fixed,4)
        assert np.isin(labels,qc.catalogue).all()
        assert ((labels!=fixed.I).sum(1)==2).all()
        sample=labels[::251]
        l=half(fixed.orig,sample,True)
        r=half(fixed.orig,sample,False)
        residual=inv(r)@(r@l)-l
        err=np.max(abs(residual)/(1+abs(l)))
        assert err<4.e-12
        d['key']=key;d['inverse_error']=float(err)
        rec.append(d)
        print(d,flush=True)
    qc.save(OUT/'inverse.json',rec)
if __name__=='__main__':validate()
