"""J09. Joint finite catalog choices with a profiled geometric step.
The two-list nearest-neighbor problem is exact for the specified additive
unconstrained ridge model. Re-ranking, nonlinear refinement and candidate
thinning are heuristics. No claim of global optimality in real lens space.
"""
from blocks import *
from scipy.spatial import cKDTree
from scipy.optimize import lsq_linear
from math import prod

def sets(z,width=10,strategy='spread',scale=12.,pool=2.):
    """Preselect catalog points using (n_d, 12 (n_F-n_C))."""
    m=model()
    gg=triples(z)
    grids=[]
    uv=m.chart*np.array([1.,scale])
    for v in gg:
        a=uv-np.array([v[0],(v[1]-v[2])*scale])
        size=np.sum(a*a,axis=1)
        rank=np.argsort(size,kind='stable')
        if strategy=='near':ids=rank[:width]
        elif strategy=='spread':
            # Thin optical duplicates. Each step trades additional distance for coverage.
            idx=rank[:max(int(pool*width),width)]
            ids=[idx[0]]
            dmin=np.full(len(idx),np.inf)
            for t in range(1,width):
                gap=np.sum((a[idx]-a[ids[-1]])**2,axis=1)
                dmin=np.minimum(dmin,gap)
                w=dmin/np.power(.00015+size[idx],1.40)
                w[np.isin(idx,ids)]=-1.
                ids.append(idx[np.argmax(w)])
            ids=np.array(ids)
        else:raise ValueError(strategy)
        grids.append(ids)
    return grids

def geom_scale(z,trust=.0):
    floor=np.r_[np.full(8,.35),np.full(11,1.5)]
    if trust<=0:return floor
    lo,hi=limits(np.sign(z[:8]))
    near=np.minimum(z[:19]-lo,hi-z[:19])
    return np.maximum(trust*floor,np.minimum(floor,near))

def reduced(B,r,groups,ridge=.02,units=None):
    """QR of [B; sqrt(lambda)*D] and [r,U;0]. No dense normal inverse.
    ridge is sqrt(lambda) in the units specified by 'units'."""
    dim=B.shape[1]
    if units is None:units=np.ones(dim)
    Baug=np.vstack([B,ridge*np.diag(1./units)])
    V=np.column_stack([r,*groups])
    A=np.vstack([V,np.zeros((dim,V.shape[1]))])
    Q,R=np.linalg.qr(Baug,mode='reduced')
    proj=Q.T@A
    residual=A-Q@proj
    step=-np.linalg.solve(R,proj)
    # Orthogonal compression of the entire projected dictionary.
    _,s,h=np.linalg.svd(residual,full_matrices=False)
    keep=s>max(1.e-14,s[0]*3.e-13)
    Y=s[keep,None]*h[keep]
    cuts=np.cumsum([1]+[i.shape[1] for i in groups])
    v=np.split(Y,cuts[:-1],axis=1)
    return v[0].ravel(),v[1:],step,s,keep

def half(groups):
    sizes=tuple(v.shape[1] for v in groups)
    ids=np.indices(sizes).reshape(len(sizes),-1).T
    mat=sum(v.T[ids[:,j]] for j,v in enumerate(groups))
    return ids,np.ascontiguousarray(mat)

def join(t,groups,best=8):
    """First 3 glasses vs last 3. Exact top k costs up to round-off/ties."""
    L,left=half(groups[:3]);R,right=half(groups[3:])
    kd=cKDTree(right)
    k=min(best,len(R))
    val,where=kd.query(-left-t,k=k,workers=1,eps=0.)
    val=val.reshape(-1,k);where=where.reshape(-1,k)
    take=np.argsort(val.ravel(),kind='stable')[:best]
    i,y=np.divmod(take,k)
    a=np.c_[L[i],R[where[i,y]]]
    return a,val[i,y]**2

def stack_choice(vv,indices):
    return sum(u[:,i] for u,i in zip(vv,indices))

def search(z,spec=BASE_SPEC,beta=1.,width=10,mode='anchored',ridge=.012,trust=.0,best=8,rerank=True,
           settings=(3,8,9,True),strategy='spread',ids=None,cache=None,pool=2.,margin=.35,buff=.01,w=1.):
    t0=perf_counter();c0=process_time()
    e=color_rule(tuple(spec),*settings)
    r,J,meta=cache if cache is not None else e.evaluate(z,True,beta,margin,buff,w)
    if ids is None:ids=sets(z,width,strategy,pool=pool)
    m=model()
    choices=[m.index[ii] for ii in ids]
    cols,moves=switch_responses(z,choices,e,r,J,beta=beta,mode=mode,clip=True)
    lo,hi=limits(np.sign(z[:8]))
    B=J[:,:19]
    units=geom_scale(z,trust)
    t,W,step,s,keep=reduced(B,r,cols,ridge,units)
    indices,costs=join(t,W,best)
    size=prod(len(u) for u in ids)
    rr=np.r_[0,np.cumsum([len(k) for k in ids[:-1]])]+1
    candidates=[]
    AA=np.vstack([B,ridge*np.diag(1./units)])
    # Economic QR makes the box least-squares subproblem only 19 by 19.
    Q,R=np.linalg.qr(AA,mode='reduced')
    eps=1.e-9
    for j,(ix,value) in enumerate(zip(indices,costs)):
        ip=np.array([row[k] for row,k in zip(ids,ix)])
        g=list(m.names[ip])
        anchor=new_state(z,m.index[ip])
        change=stack_choice(moves,ix)
        require(max(abs(anchor[:19]-z[:19]-change))<1.e-11,'block transport')
        delta=step[:,0]+step[:,rr+ix].sum(axis=1)
        v=r+stack_choice(cols,ix)
        lower=lo-anchor[:19];upper=hi-anchor[:19]
        if rerank and ((delta>upper+eps).any() or (delta<lower-eps).any()):
            reduced_rhs=-(Q[:len(v)].T@v)
            delta=lsq_linear(R,reduced_rhs,bounds=(lower,upper),method='bvls',tol=1.e-11).x
        approx=anchor.copy();approx[:19]=np.clip(anchor[:19]+delta,lo,hi)
        adjusted=approx[:19]-anchor[:19]
        zval=v+B@adjusted
        penalty=ridge*adjusted/units
        candidates.append(dict(rank=j,profiled=float(value),pred=zval@zval+penalty@penalty,
                               glasses=g,anchor=anchor,warm=approx,ix=ix))
    candidates.sort(key=lambda x:x['pred'])
    return candidates,dict(charged_jac=int(cache is None),jac_rays=e.cost*int(cache is None),pairs=size,
        rank=int(sum(keep)),tail=float(np.linalg.norm(s[~keep])),ids=ids,mode=mode,width=width,
        seconds=perf_counter()-t0,cpu=process_time()-c0)
def verify():
    root=DATA/'J09';guard=Guard(root)
    z=np.array(read(DATA/'J07/trial_3.json')['rounded']['z'])
    e=color_rule();r,J,meta=e.evaluate(z,True)
    width=3
    ids=sets(z,width)
    choices=[model().index[a] for a in ids]
    out=[]
    for mode in ['cubic','anchored','linear','ambient']:
        cols,moves=switch_responses(z,choices,e,r,J,mode=mode)
        units=geom_scale(z);ridge=.012
        t,V,step,s,keep=reduced(J[:,:19],r,cols,ridge,units)
        idx,dcost=join(t,V,12)
        all_ix=np.array(list(product(range(width),repeat=6)))
        D=r[:,None]+sum(v[:,all_ix[:,j]] for j,v in enumerate(cols))
        D=np.vstack([D,np.zeros((19,D.shape[1]))])
        A=np.vstack([J[:,:19],ridge*np.diag(1./units)])
        sol=np.linalg.lstsq(A,-D,rcond=None)[0]
        exact=np.sum((D+A@sol)**2,axis=0)
        score_error=max(abs(dcost-np.sort(exact)[:len(idx)]))
        ix=np.ravel_multi_index(idx.T,[width]*6)
        index_error=max(abs(dcost-exact[ix]))
        print(mode,int(sum(keep)),score_error,index_error,flush=True)
        out.append(dict(mode=mode,profiled=dcost,best=idx,rank=sum(keep),
                 brute=np.sort(exact)[:len(idx)],worst_compression=max(score_error,index_error)))
        save(root/'join.json',out)
        require(max(score_error,index_error)<1.e-10,'profile')
        guard.tick(len(out),4)
if __name__=='__main__':verify()

