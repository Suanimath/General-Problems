"""Construct local *joint* glass energies after eliminating all free geometry.

For an optical residual, its true-aim Jacobian, a mechanical contact set,
and a positive diagonal trust term use QR, not a material-wise diagonal
surrogate. The cross blocks are kept during every catalogue update.
"""
from p4_lock import *
from scipy.linalg import solve_triangular

def response(key,lam=4.e-5,eta=8.,k=7,policy='local'):
    x,I=load_root(key)
    v=raw(x)
    sl=RawSlice(x,product,k=k,lam=lam)
    assert np.array_equal(sl.col,qc.free)
    g=np.flatnonzero(sl.s[:40]<1.e-5)
    if policy=='dual':g=np.flatnonzero(sl.mu[:40]>1.e-7)
    if policy=='loose':g=np.flatnonzero(sl.s[:40]<1.e-6)
    t=np.sqrt(lam)*qc.metric[sl.col]
    a=np.vstack([sl.J.T,eta*sl.Q[g],np.diag(t)])
    z=np.r_[sl.r,eta*sl.s[g],np.zeros(len(t))]
    nf=len(sl.col)-18
    # The resulting reduced energy is c+2*q^T u + u^T H u.
    r=np.linalg.qr(np.column_stack((a,z)),mode='r')
    G=solve_triangular(r[:nf,:nf],-r[:nf,nf:])
    m=r[nf:,nf:]
    H=m.T@m
    assert np.linalg.eigvalsh(H[:18,:18])[0]>0.
    rng=np.random.default_rng(5341)
    errs=[]
    for u in [np.r_[rng.normal(0,.018,18),1.],np.r_[np.zeros(18),1.]]:
        dy=np.r_[G@u,u[:18]];res=z+a@dy
        errs.append([abs(res@res-u@H@u),np.max(abs(a[:,:nf].T@res))])
    return dict(x=x,v=v,ids=I,Q=H,N=G,active=np.isin(np.arange(40),g),merit=sl.r@sl.r,
                errors=np.asarray(errs),eta=eta,lam=lam,col=sl.col)
def anchors(dst='p4rawPost',source='all'):
    roots=['f4n1','f4c']
    for key,indices in [('p4Long',[0,1,2,3,4,5,6,7,8,10,12,15]),('p4nAfter',[0,1,2,3,4,5,6,7,8,10,12,16,19])]:
        roots.extend([key+':'+str(j) for j in indices])

    if source=='small':roots=['f4n1','p4Long:2','p4nAfter:8','p4nAfter:18']
    elif source!='all':roots=source.split(',')
    settings=[(4.e-5,8.,'local'),(.00026,17.,'local'),(.000012,5.,'dual'),(.0012,4.,'loose')]
    rows=[];meta=[];t=time.monotonic()
    for key in roots:
        for lam,eta,policy in settings:
            r=response(key,lam,eta,7,policy)
            meta.append((key,policy));rows.append(r)
        print(key,np.sqrt(r['merit']),float(np.max(r['errors'])),np.linalg.eigvalsh(r['Q'][:18,:18])[[0,-1]],flush=True)
    values={k:np.array([r[k] for r in rows]) for k in rows[0]}
    assert np.max(values['errors'])<.00001
    np.savez('models/'+dst+'.npz',**values,meta=meta,glasspoints=V[catalogue],library=catalogue)
    print('complete',len(rows),np.max(values['errors'],axis=(0,1)),time.monotonic()-t)
if __name__=='__main__':anchors(*sys.argv[1:])

