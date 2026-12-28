"""Projected second derivatives of the constrained optical loss.

Gradient differences use fixed optical weights in the Lagrangian at
a real stationary centre. No optical constraint is deleted in the QP.
A positive term in the binding constraint normals can regularize an
indefinite geometry block without modifying the tangent curvature.
"""
from x4focal import *
from x4sparse import primal

def derive(src,tag,floor='.60',n='6',m='7',step='.000004'):
    assert tag.startswith('x4')and not Path('models/'+tag+'.npz').exists()
    job,x=chart(src,float(floor));job.split_cap=True
    assert job.I[2]==grey and sum(job.I==grey)==1
    H,h,s,J,cols,base=x4price.tangent(job,x,8,10,False)
    sc=SCALES[cols[:32]]
    K=H[:32,:32]+np.diag(2.e-7/sc**2)
    dx,mu,diag=primal(K,h[:32],s,J[:,:32],report=True)
    v=np.r_[x,alpha[job.I].ravel()]
    free=np.flatnonzero((np.arange(80)<44)|(np.arange(80)>=50))
    n,m=int(n),int(m)
    step=float(step);tick=time.monotonic()
    H0,h0,s0,J0,cols0,base0=x4price.tangent(job,x,n,m,False)
    assert np.array_equal(cols,cols0)
    assert np.max(abs(J0[:-12]-J[:-12]))<1.e-9
    def lag_grad(t):
        r,g,_=job.evaluate(t,n,m)
        return (.25*r.v@r.j-mu@g.j)[cols],val(r)-mu@g.v
    center,cost=lag_grad(v)
    diff=np.zeros_like(H)
    scale=np.r_[sc,np.tile([1.,.7,.55,.02,.02,.02],8)]
    err=[]
    for a in free:
        delta=step*scale[a]
        e=np.zeros_like(v);e[cols[a]]=delta
        f,y=lag_grad(v+e);g,z=lag_grad(v-e)
        diff[:,a]=(f-g)/(2.*delta)
        err.append(np.abs(y-z-2.*delta*center[a])/(2*delta))
        if a in [10,30,54,79]:print('derivative',tag,a,round(time.monotonic()-tick,3),flush=True)
    gm=diff[np.ix_(free,free)]
    skew=np.linalg.norm(gm-gm.T)/np.linalg.norm(gm)
    skewmax=np.max(np.abs(gm-gm.T))
    assert skew<.01,(skew,skewmax)
    dH=np.zeros_like(H)
    dH[np.ix_(free,free)]=.5*(gm+gm.T)-H0[np.ix_(free,free)]
    # The dropped glass 3 is fixed. All later displacements there vanish.
    exact=H+dH
    binding=np.flatnonzero(mu>1.e-10)
    A=J[binding];U=A[:,:32]*sc
    nn=np.linalg.norm(U,axis=1);U/=nn[:,None]
    q,R=np.linalg.qr(U.T,'complete')
    rank=np.linalg.matrix_rank(U)
    X=q[:,rank:]
    eig0=np.linalg.eigvalsh(exact[:32,:32]*np.outer(sc,sc))
    eig1=np.linalg.eigvalsh(X.T@(exact[:32,:32]*np.outer(sc,sc))@X)
    doc=dict(source=src,tag=tag,floor=job.floor,score_model=base,score_derivative=base0,
        n=n,m=m,step=step,geometry_delta=float(max(abs(dx))),binding=binding.tolist(),dual=mu[binding].tolist(),
        scaled_geometry_low=eig0[:7].tolist(),scaled_tangent_low=eig1[:7].tolist(),
        skew=float(skew),max_skew=float(skewmax),gradient_error=float(max(err)),
        seconds=time.monotonic()-tick,sqp=diag)
    Path('runs/'+tag+'_curvature.json').write_text(json.dumps(doc,indent=1)+'\n')
    np.savez('models/'+tag+'.npz',src=src,score=base,ref=x,zero=job.zero,H=H,dH=dH,
        vars=cols,mu=mu,J=J,c=h,slack=s,scale=sc)
    print('done',tag,skew,skewmax,max(err),eig0[:4],eig1[:4],round(doc['seconds'],2),flush=True)

def replace(H,h,s,J,cols,base,curv,reg):
    key,blend,aug=curv.split('+')
    model=np.load('models/'+key+'.npz')
    assert np.array_equal(model['vars'],cols)
    assert np.max(abs(H-model['H']))<1.e-9 and np.max(abs(J[:-12]-model['J'][:-12]))<1.e-9
    assert abs(base-float(model['score']))<1.e-10
    sc=model['scale'];mu=model['mu'];B=J[mu>1.e-10]
    B=B/np.linalg.norm(B[:,:32]*sc,axis=1)[:,None]
    # An exact quadratic on the old tangent. Releasing a contact does
    # change the regularized predictor, so this remains a search heuristic.
    H0=H+float(blend)*model['dH'];rho=float(aug)
    for it in range(16):
        new=H0+rho*(B.T@B)
        W=new[:32,:32]*np.outer(sc,sc)
        eig=np.linalg.eigvalsh(W)
        if min(eig)>-.75*reg:break
        rho*=3.
    if min(eig)<-.75*reg:
        w,U=np.linalg.eigh(W)
        adjust=np.maximum(-.75*reg-w,0.)
        new[:32,:32]+=((U*adjust)@U.T)/np.outer(sc,sc)
    print('augmented',key,blend,rho,min(eig),flush=True)
    return .5*(new+new.T)

if __name__=='__main__':derive(*sys.argv[1:])
