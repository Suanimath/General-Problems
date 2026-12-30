"""Finite-rank factorization of the *proposal* across two glass catalogs.

Use exactly the F/d/C indices. At fixed d-line refractions and reduced
spacings, the leading geometric aberrations are additive in the two glasses.
The two off-reference sensor rows are products of a front two-by-two transfer
and a rear length-two readout. A common linearized geometry solve therefore
leaves a catalog-pair matrix of rank at most 26. The naive symmetric lifting
gives 45. Nonlinear Snell scores have no such claim.
"""
import numpy as np, json, time, sys
from pathlib import Path
from r2_extended import extend
extend()
from base import G,V,unique,load,names
from d5gc_block import load_frame,observables,regression,optical
from d5gc_chart import key_data
from d5gc_buch import setup
U,W=np.triu_indices(9)
def element(L,p,q,e):
    n=L[:,1,None];N=L[:,[0,2]]
    c=(N-1.)/(n-1.)
    d=e*n/N
    A=1.-d*p*c
    return A,d,-p*c-q*c*A,1.-d*q*c
def blocks(t,front,rear):
    z=t['Z'];k=t['activation']['opt'];p,e=setup(t)
    A,B,C,D=element(G[front],p[0],p[1],e[0])
    g=e[1]
    prefix=np.stack([A+g*C,B+g*D,C,D],-1).reshape(len(front),2,2,2)
    A,B,C,D=element(G[rear],p[2],p[3],e[2])
    suffix=np.stack([A+z*C,B+z*D],-1)
    return prefix,suffix
def linear_metric(t):
    q=t['activation']
    P=np.vstack([np.zeros(6),q['A']])
    V=q['response']
    D=np.eye(9)+P@V
    H=D.T@q['H']@D+q['regularizer']*V.T@V
    return (H+H.T)*.5
def residuals(t,front,rear):
    """Return front forms M_i and rear features b_j."""
    a,b=t['i']
    rows=np.column_stack([front,np.full(len(front),b)])
    cols=np.column_stack([np.full(len(rear),a),rear])
    obs=t['activation'];k=obs['opt']
    lf=observables(k,G[rows],obs['df'])-obs['origin']
    rr=observables(k,G[cols],obs['df'])-obs['origin']
    F,H=blocks(t,front,rear)
    _,H0=blocks(t,np.array([a]),np.array([b]))
    M=np.zeros((len(front),9,9));M[:,:,0]=np.column_stack([np.ones(len(front)),lf])
    M[:,1:5,1:5]=np.eye(4)
    for w in (0,1):
        M[:,5+w,5+2*w:7+2*w]=F[:,w,:,0]
        M[:,7+w,5+2*w:7+2*w]=F[:,w,:,1]
    B=np.column_stack([np.ones(len(rear)),rr[:,:4],(H-H0).reshape(len(rear),4)])
    return M,B
def factors(t,front,rear):
    """First check against the 45-column symmetric-square expansion."""
    M,B=residuals(t,front,rear)
    Q=linear_metric(t)
    T=M.transpose(0,2,1)@Q@M
    P=np.ascontiguousarray(T[:,U,W]*(2.-(U==W)))
    R=np.ascontiguousarray(B[:,U]*B[:,W])
    return M,B,P,R
def transfer_span(t,R):
    """R_i-R_0 needs only three coefficients per spectral line.

    Before the air gap, B=d, A=1-p*d*gamma, D=1-q*d*gamma.
    After the gap, the two rows are [A+g*C,B+g*D] and [C,D].
    A division by p or q individually would lose validity for plane caps.
    """
    p,e=setup(t);p,q=p[:2];g=e[1]
    D=R-R[0]
    basis=np.zeros((6,9,4))
    coeff=np.zeros((len(R),6))
    for w in range(2):
        a=5+w;b=7+w;j=2*w;k=3*w
        # The one nonzero 2x2 spectral block is the transposed transfer.
        dC=D[:,a,j+1];dD=D[:,b,j+1]
        dA=D[:,a,j]-g*dC
        coeff[:,k]=D[:,b,j]-g*dD
        if p*p+q*q>0.:coeff[:,k+1]=-(p*dA+q*dD)/(p*p+q*q)
        coeff[:,k+2]=dC
        basis[k,b,j]=1.
        basis[k+1,a,j]=-p
        basis[k+1,b,j]=-g*q
        basis[k+1,b,j+1]=-q
        basis[k+2,a,j]=g
        basis[k+2,a,j+1]=1.
    return coeff,basis
def reduced(t,M,B,Q=None):
    """26-column factorization of the same un-clipped linearized score."""
    if Q is None:Q=linear_metric(t)
    u=M[:,:,0];R=M[:,:,5:];x,T=transfer_span(t,R)
    v=B[:,1:5];h=B[:,5:]
    qu=u@Q
    # Terms independent of front i: pure rear geometry and the constant
    # part of the rear-geometry / rear-spectrum interaction.
    vq=v@Q[1:5]
    rear=(vq[:,1:5]*v).sum(1)+2.*((vq@R[0])*h).sum(1)
    # Six remaining terms couple rear geometry and rear spectrum.
    mix=2.*np.einsum('jr,ark,jk->ja',vq,T,h)
    # The 10 independent upper entries of a symmetric 4x4 spectral form.
    j,k=np.triu_indices(4)
    SS=R.transpose(0,2,1)@Q@R
    front=np.column_stack([(qu*u).sum(1),2.*qu[:,1:5],
            2.*np.einsum('ij,ijk->ik',qu,R),np.ones(len(u)),x,SS[:,j,k]*(2.-(j==k))])
    back=np.column_stack([np.ones(len(v)),v,h,rear,mix,h[:,j]*h[:,k]])
    assert front.shape[1]==26 and back.shape[1]==26
    return np.ascontiguousarray(front),np.ascontiguousarray(back)
def scores(t,front,rear):
    M,B=residuals(t,front,rear)
    F,H=reduced(t,M,B)
    return F@H.T,M,B
def radial_scores(t,front,rear):
    """Compute all radially clipped model values without an iterative window.

    The exact change for a radial clipping factor a is (1-a)^2 times the
    saving from the unconstrained step. Direction components themselves
    are products of two short rectangular factors.
    """
    q=t['activation'];V=q['response']
    z,M,B=scores(t,front,rear)
    P,Y=reduced(t,M,B,q['H']-linear_metric(t))
    savings=P@Y.T
    a=np.ones_like(z);u=M[:,:,0]@V.T;v=B[:,1:5]@V[:,1:5].T
    h=B[:,5:].T
    for j in range(6):
        face=np.einsum('k,ikb->ib',V[j],M[:,:,5:])
        move=face@h
        move+=u[:,j,None];move+=v[None,:,j]
        np.minimum(a,2./np.maximum(2.,abs(move)),out=a)
        if j in (0,3,4,5):
            cap=.91*q['opt'][j]/np.maximum(1.e-20,-q['tol'][j]*move)
            np.minimum(a,cap,out=a)
    return z+(1.-a)**2*savings
def radial_ranking(t,front,rear,limit=384,complete=False):
    Z=radial_scores(t,front,rear)
    if complete:Z[V[front,None]>=V[rear][None,:]]=np.inf
    n,m=Z.shape;valid=int(np.isfinite(Z).sum());limit=min(limit,valid)
    if limit<1:raise ValueError('no pairs')
    vec=Z.ravel()
    ids=np.argpartition(vec,limit-1)[:limit]
    ids=ids[np.argsort(vec[ids],kind='stable')]
    i,j=np.divmod(ids,m)
    pairs=np.column_stack([front[i],rear[j]])
    return pairs,vec[ids],dict(legal=valid,front=n,rear=m,rank_before_clip=26,
           scalar_rank=6,checked=valid,k=limit,last_retained=float(vec[ids[-1]]))
def clipped(t,M,B,i,j):
    q=t['activation']
    r=np.einsum('nij,nj->ni',M[i],B[j])
    step=r@q['response'].T
    a=1./np.maximum(1.,np.max(np.abs(step),axis=1)/2.)
    k=q['opt']
    for z in (0,3,4,5):
        a=np.minimum(a,.91*k[z]/np.maximum(1.e-20,-step[:,z]*q['tol'][z]))
    step*=a[:,None]
    r[:,1:]+=step@q['A'].T
    return np.einsum('ni,ij,nj->n',r,q['H'],r)+q['regularizer']*np.sum(step*step,1)
def ranking(t,front,rear,limit=256,complete=False):
    """Use the unclipped model as screening evidence for the clipped one.

    This finite-precision reduction has *no* global physical exclusion.
    Candidates are returned in order of the clipped linear proxy.
    """
    Z,M,B=scores(t,front,rear)
    if complete:Z[V[front,None]>=V[rear][None,:]]=np.inf
    n,m=Z.shape
    valid=int(np.isfinite(Z).sum())
    limit=min(limit,valid)
    if limit<1:raise ValueError('no pairs')
    vector=Z.ravel()
    # Expand the rank window until each omitted lower model is above the
    # retained upper threshold. The guard band is only numeric, not certified.
    width=min(valid,max(128,2*limit));tried=0
    while True:
        tail=np.argpartition(vector,width-1)[:width]
        ii,jj=np.divmod(tail,m)
        value=clipped(t,M,B,ii,jj)
        tried+=width
        order=np.argsort(value,kind='stable')[:limit]
        bound=float(np.max(vector[tail]))
        vmax=float(value[order[-1]])
        if width==valid or bound>vmax+1.e-8*max(1.,abs(vmax),abs(bound)):break
        width=min(valid,2*width)
    panel=np.column_stack([front[ii[order]],rear[jj[order]]])
    return panel,value[order],dict(legal=valid,front=n,rear=m,rank_cap=26,visited=width,
           checked=tried,k=limit,last_lower=bound,last_retained=vmax)
def test(tag='d5gc_tensor',broad='0'):
    out=[]
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        tic=time.process_time()
        t=key_data(key);t['key']=key;t,rays=load_frame(t)
        rng=np.random.default_rng(8831)
        a=rng.choice(unique,97,replace=False)
        b=rng.choice(unique,101,replace=False)
        zz,M,B=scores(t,a,b)
        i,j=np.indices(zz.shape).reshape(2,-1)
        X=np.column_stack([a[i],b[j]])
        q=t['activation']
        D=observables(q['opt'],G[X],q['df'])-q['origin']
        raw=np.column_stack([np.ones(len(X)),D])
        est=np.einsum('nij,nj->ni',M[i],B[j])
        err=float(np.max(abs(est-raw)))
        assert err<1.e-11
        H=linear_metric(t)
        w=np.einsum('ni,ij,nj->n',raw,H,raw)
        e=float(np.max(abs(zz.ravel()-w)/np.maximum(1.,abs(w))))
        assert e<1.e-7
        _,_,A45,B45=factors(t,a,b)
        e45=float(np.max(abs(zz-A45@B45.T)/np.maximum(1.,abs(zz))))
        x,T=transfer_span(t,M[:,:,5:])
        es=float(np.max(abs(M[:,:,5:]-M[0,:,5:]-np.einsum('ia,ark->irk',x,T))))
        assert e45<1.e-7 and es<1.e-11
        singular=np.linalg.svd(zz,compute_uv=False)
        ratio=float(singular[26]/singular[0])
        assert ratio<1.e-12
        hard=regression(t,X,False)[0]
        rh=radial_scores(t,a,b).ravel()
        radial=float(np.max(abs(rh-hard)/np.maximum(1.,hard)))
        assert radial<1.e-7
        gap=float(np.max((w-hard)/np.maximum(1.,abs(hard))))
        assert gap<1.e-7
        rows,val,info=ranking(t,a,b,128)
        d=np.max(abs(val-np.sort(hard)[:128])/np.maximum(1.,val))
        assert d<1.e-7
        record=dict(key=key,paths=rays,identity=err,score_relative=e,
           reference45_relative=e45,transfer_identity=es,radial_error=radial,
           tail_relative=ratio,lower_residual=gap,rank_error=d,panel=info)
        if int(broad):
            z,c,H=radial_ranking(t,unique,unique,512,True)
            assert H['legal']==len(unique)*(len(unique)-1)//2
            assert np.all(V[z[:,0]]<V[z[:,1]])
            f=Path('runs/'+tag+'_'+key+'.npz')
            np.savez_compressed(f,I=z,proxy=c)
            record['broad']=dict(**H,first=[names[j]for j in z[0]],
                           proxy=float(c[0]),current=[int(k)+1 for k in np.flatnonzero(np.all(z==t['i'][None],axis=1))])
        record['cpu_s']=time.process_time()-tic
        print(record,flush=True)
        out.append(record)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
