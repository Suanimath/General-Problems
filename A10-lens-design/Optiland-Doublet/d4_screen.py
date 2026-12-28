"""All 1,501^2 ordered choices projected on the residual transfer.
Score simultaneous dispersion changes only after eliminating the geometric
columns and clipping focal changes to the allowed interval. A geometry step
penalty gives a family of trust models, with no optical lower bound claim.
"""
from d4_projection import *
from scipy.linalg import cho_factor,cho_solve

def select(dst='d4pool',reference='d4project',keep='32'):
    start=time.monotonic()
    p=np.load('runs/'+reference+'.npz')
    J=p['J'];R=p['R'];L=p['L']
    z=p['z'];ids=p['ids']
    full=G[unique]@C.T
    assert len(full)==1501
    diff=full[:,None,:]-L@C.T
    same=unique[:,None]==unique[None,:]
    scales=np.array([1.,1.,1.,6.,1.,4.])
    combinations={};summary=[]
    # Compress 18,000+ residuals to a norm-preserving 15-dimensional chart.
    T=np.linalg.qr(np.column_stack([J[:,:14],R]),mode='r')
    for ridge in [0.,1.e-9,1.e-7,1.e-5,1.e-3]:
        A=np.vstack([T,np.column_stack([np.diag(np.sqrt(ridge)/scales),np.zeros((6,9))])])
        Q=np.linalg.qr(A[:,:6],mode='complete')[0]
        X=Q[:,6:].T@A
        n=X[:,7:13];f=X[:,6];v=X[:,13];r=X[:,-1]
        alpha=diff[:,0]@n[:,:3].T;beta=diff[:,1]@n[:,3:].T
        B=(alpha@beta.T)*2.
        for target in [-1.,.1,1.,3.,10.,-2.]:
            # -1 with objective residual, -2 centroid-preserving shape only
            if target==-1.:offset=r.copy()
            elif target==-2.:offset=0.*v
            else:offset=-v*target
            a=alpha+offset
            M=B+np.sum(a*a,axis=1)[:,None]+(np.sum(beta*beta,axis=1)+2.*beta@offset)[None,:]
            w=(a@f)[:,None]+(beta@f)[None,:]
            df=np.clip(-w/(f@f),-1.-z[6]+1.e-7,0.)
            M+=df*(2.*w+(f@f)*df)

            M[same]=np.inf
            M[np.ix_(unique==ids[0],unique==ids[1])]=np.inf
            # Include both the original order and reversed power assignments.
            k=int(keep)
            finite=float(M.min());indices=[]
            for subset in (M,np.where(V[unique,None]>V[unique][None,:],M,np.inf)):
                a0=np.argpartition(subset.ravel(),k)[:k]
                indices.extend(a0.tolist())
            top=np.unravel_index(np.argmin(M),M.shape)
            first=[names[unique[j]] for j in top]
            summary.append(dict(reference=reference,ridge=ridge,target=target,best=finite,first=first,
                count_lower=int((M<(offset@offset)).sum()),unchanged=float(offset@offset)))
            for index in indices:
                i,j=divmod(index,len(unique));key=int(unique[i]),int(unique[j])
                h=np.r_[diff[i,0],diff[j,1]]
                rhs=A[:,7:13]@h+offset_full(A,target)+df[i,j]*A[:,6]
                move=np.linalg.lstsq(A[:,:6],-rhs,rcond=None)[0]
                x=z.copy();x[:6]+=move;x[6]+=df[i,j]
                cost=float(M[i,j]);residual=rhs+A[:,:6]@move
                assert abs(residual@residual-cost)<1.e-7*max(1.,cost)
                combinations.setdefault(key,[]).append((target,ridge,cost,x))
        print('exhaustive',ridge,len(combinations),time.monotonic()-start,flush=True)
    facts=[]
    for key,hits in combinations.items():
        # Choose the smallest physical displacement among the best half.
        obj=[x for x in hits if x[0]==-1.]
        src=obj or hits
        best=min(src,key=lambda y:sum(((y[3][:6]-z[:6])/scales)**2))
        facts.append((key,best[3],len(hits)))
    np.savez('models/'+dst+'.npz',I=[q[0] for q in facts],z=[q[1] for q in facts],counts=[q[2]for q in facts],source=reference)
    P.joinpath(dst+'_linear.json').write_text(json.dumps(dict(triples=len(full),ordered=len(full)**2,
        unique_retained=len(facts),selection=summary,seconds=time.monotonic()-start),indent=1)+'\n')

def offset_full(A,target):
    return A[:,-1] if target==-1. else (-A[:,13]*target if target!=-2. else 0.*A[:,13])
if __name__=='__main__':select(*sys.argv[1:])

