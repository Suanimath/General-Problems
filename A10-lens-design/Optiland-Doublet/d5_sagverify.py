"""Independent forward and numerical optimum comparisons for the joint projection."""
from d5_sagfit import *
def validate(tag='d5_sagverify',num='6000',seed='92733'):
    import scipy.optimize as so
    t=time.monotonic()
    d=srcdata('d5_bestApex');goal=direct(d['x'],d['L'])[0];nom=d['mat'];f=d['f']
    rng=np.random.default_rng(int(seed));N=int(num);cat=pairs(1)
    ids=rng.choice(len(cat),N,replace=False)
    i=cat[ids];L=G[i];g=geometry(d,L,'jump191',ids)
    p,q,w,M=tables(L,g,goal,nom,f)
    m=L[:,1,1]
    C=rng.uniform(.5,10.,len(m));k=rng.uniform(.015,1.2,len(m))
    T=C*(m+C*M[2])*k
    Y=fromct(L,g,M[0],M[2],C,T);x=recover(Y,i,f)
    hv=spectral_matrices(x,L)[1]-nom
    eye=np.column_stack([direct(x,L)-goal,hv[:,:,0]@colors.T,hv[:,:,1]@colors.T])
    val=residual(p,q,np.arange(N),C,T)
    err=(abs(val-eye)/(1.+abs(eye))).max(0)
    assert max(err)<1.e-7
    print('row check',err,flush=True)
    D,b,h,Z=minpoly(p,q,w)
    T0=-pve(b,C)/pve(h,C)
    atmin=np.sum((residual(p,q,np.arange(N),C,T0)*w)**2,1)
    dif=abs(pve(Z,C)/(C*C*pve(h,C))-atmin)/(1.+atmin)
    print('Schur form',np.quantile(dif,[0,.5,.99,1.]),flush=True)
    assert np.max(dif)<2.e-7
    # Independent gradient of the direct residual, after eliminating T.
    full=(residual(p,q,np.arange(N),C,T0)*w)**2
    dr=(residual(p,q,np.arange(N),C+1.e-23j,T0).imag*1.e23)*w
    rate=(2*dr*residual(p,q,np.arange(N),C,T0)*w).sum(1)
    eq=pve(D,C)/(C**3*pve(h,C)**2)
    delta=abs(eq-rate)/(1.+abs(rate))
    print('derivative',np.quantile(delta,[.5,.99,1.]),flush=True)
    assert max(delta)<1.e-7
    lo=.25;hi=12.
    a,c,z=proots(D,lo,hi)
    count=np.bincount(a,minlength=N)
    A=np.r_[a,np.arange(N),np.arange(N)];scale=np.r_[z,np.full(N,lo),np.full(N,hi)]
    optT=-pve(b[A],scale)/pve(h[A],scale)
    vv=np.sum((residual(p,q,A,scale,optT)*w)**2,1)
    best=np.full(N,np.inf)
    np.minimum.at(best,A,vv);klist=np.where(count>1)[0]
    test_ix=np.unique(np.r_[np.arange(N)[::max(1,N//52)],klist[:44],np.argmin(best),np.argmax(count)])
    docs=[]
    for k in test_ix:
        def v(t):
            t=np.atleast_1d(t)
            pol=np.column_stack([np.ones(len(t)),t,t*t,t**3,t**4])
            v=(pol@p[k].T)*w;grad=(pol[:,:4]@q[k].T)*w
            tau=-(v*grad).sum(1)/(grad*grad).sum(1)
            cost=np.sum((v+tau[:,None]*grad)**2,1)/t**2
            return cost if len(t)>1 else float(cost[0])
        grid=np.linspace(lo,hi,901);yy=v(grid)
        local=np.flatnonzero((yy[1:-1]<=yy[:-2])&(yy[1:-1]<=yy[2:]))+1
        vals=[float(yy[0]),float(yy[-1])]
        for j in local:
            vals.append(float(so.minimize_scalar(v,bounds=(grid[j-1],grid[j+1]),method='bounded',
                      options=dict(xatol=1.e-12,maxiter=180)).fun))
        rel=(min(vals)-best[k])/(1.+best[k])
        assert rel>-1.e-8,(rel,k)
        docs.append([int(k),int(count[k]),float(best[k]),float(rel)])
    tests=[]
    for spec in ['seidel','sfc','qfc','sfy','qfy','sorth','qorth','joint']:
        idx,j,Y,pred,eq=solve(L,g,goal,nom,f,spec)
        msk=viable(Y,i[idx],f)
        sel=idx[msk];X=recover(Y[msk],i[sel],f)
        diff=spectral_matrices(X,L[sel])[1]-nom
        jj=np.column_stack([direct(X,L[sel])-goal,diff[:,:,0]@colors.T,diff[:,:,1]@colors.T])
        w0=jj[:,2];w1=jj[:,4]
        dev=np.sum((jj*w)**2,1)
        error=np.max(abs(dev-pred[msk])/(1.+dev),initial=0.)
        if spec=='joint':
            test=np.max(eq[msk],initial=0.)
        elif spec=='seidel':test=np.max(abs(jj[:,:2]),initial=0.)
        else:
            color=w0 if spec[1:]=='fc' else w1 if spec[1:]=='fy' else M[3][sel]*w0-M[2][sel]*Y[msk,6]*w1
            test=max(np.max(abs(color),initial=0.),np.max(abs(jj[:,int(spec[0]=='q')]),initial=0.))
        print(spec,len(sel),test,error,flush=True)
        assert max(error,test)<1.e-6
        tests.append(dict(method=spec,viable=len(sel),objective=float(error),identity=float(test)))
    info=dict(seed=int(seed),N=N,shape='jump191',rows=err.tolist(),degree=D.shape[-1]-1,
     polynomial=float(dif.max()),profile_gradient=float(delta.max()),roots_hist=np.bincount(count).tolist(),
     direct_comparisons=docs,methods=tests,min_rel=min(x[-1]for x in docs),wall=time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':validate(*sys.argv[1:])
