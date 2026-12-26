"""Profiled constrained descent on the *training* lattice.

One author-compatible chief-referenced quadratic and three common-centroid
quadratics compete for the same focal-length-preserving geometry step.
There is no access to the dense independent audit or its field locations.
"""
import numpy as np
from continuous import substep,Parameter,penalty
from base_dg import require
from search_cost import NATIVE

def reserve(g):
    # A full pupil derivative and mechanical aiming consume two Jacobian
    # counters and 39*(2547+15) lanes. Test BOTH caps again before the call.
    return min(64,int(g*.012))

def forms(a,J):
    r=np.column_stack([a,J])
    return r.T@r

def relative(Q,weight=2.5):
    """Drop a common constant from the native error and the worst field."""
    F=Q[0,0,0]
    W=Q[1:,0,0].max()
    require(F>0. and W>0.,'positive anchor errors')
    A=Q.copy()
    A[0,0,0]-=F
    A[1:,0,0]-=W
    A[1:]*=weight*F/W
    return A

def simplex(A,C,v,B,h,mu,rho,meter,limit=14):
    """Search the dual by exchange of weight. Any tested mixture gives
    a lower bound in exact arithmetic. Convergence isn't needed to accept
    a trial. Always retain a feasible primal and its *upper* value.
    """
    d=A.shape[-1]-1
    w=np.zeros(len(A));w[0]=1.
    best=None
    dual=-np.inf
    # Sign brackets survive while only the same two coordinates move.
    pair=None;prev=None
    for k in range(limit):
        meter.algebra('field_qp',1)
        G=np.einsum('i,ijk->jk',w,A)
        H=G[1:,1:].copy()
        H.flat[::d+1]+=mu**2
        try:p=substep(H,G[0,1:],C,v,B,h,rho)
        except ValueError:
            if best is not None:break
            raise
        y=np.r_[1.,p]
        if not np.isfinite(p).all() or np.min(C.T@p-v,initial=0.) < -1.e-7:
            raise ArithmeticError('nonfinite or infeasible response')
        errors=A@y@y
        reg=mu**2*(p@p)+penalty(h+B@p,rho)
        upper=float(np.max(errors)+reg)
        lower=float(w@errors+reg)
        dual=max(lower,dual)
        if best is None or upper<best['upper']:
            best=dict(step=p,upper=upper,mixture=w.copy(),errors=errors)
        if best['upper']-dual<1.e-13+1.e-4*abs(best['upper']):break
        i=np.argmax(errors)
        j=np.argmin(np.where(w>1.e-12,errors,np.inf))
        if i==j:break
        a,b=sorted((int(i),int(j)))
        derivative=errors[a]-errors[b]
        if pair!=(a,b):
            pair=(a,b)
            left,right=0.,float(w[a]+w[b])
            prev=None
        if derivative>0.:left=w[a]
        else:right=w[a]
        target=(left+right)/2.
        if prev is not None:
            arg,dy=prev
            if dy!=derivative:
                root=w[a]-derivative*(w[a]-arg)/(derivative-dy)
                pad=.025*(right-left)
                target=np.clip(root,left+pad,right-pad)
        prev=(w[a],derivative)
        w[b]=max(0.,w[a]+w[b]-target)
        w[a]=target
        w/=w.sum()
    # Simultaneously active fields can make pairwise exchanges oscillate.
    # Warm start a reduced smooth dual on the simplex only when needed.
    n=k+1
    scale=max(abs(dual),np.max(abs(A[:,0,0])),1.e-12)
    if len(w)>1 and best['upper']-dual>scale*1.e-7:
        from scipy.optimize import minimize
        class Done(Exception):pass
        def objective(weights):
            nonlocal dual,best,n
            if n>=48:raise Done()
            weights=np.maximum(0.,weights)
            weights=weights/weights.sum()
            G=np.einsum('i,ijk->jk',weights,A)
            H=G[1:,1:].copy()
            H.flat[::d+1]+=mu**2
            meter.algebra('field_qp',1)
            n+=1
            p=substep(H,G[0,1:],C,v,B,h,rho)
            if not np.isfinite(p).all() or np.min(C.T@p-v,initial=0.) < -1.e-7:raise Done()
            y=np.r_[1.,p]
            errors=A@y@y
            reg=mu**2*(p@p)+penalty(h+B@p,rho)
            upper=float(np.max(errors)+reg)
            lower=float(weights@errors+reg)
            dual=max(lower,dual)
            if upper<best['upper']:
                best=dict(step=p,upper=upper,mixture=weights.copy(),errors=errors)
            if best['upper']-dual<=scale*1.e-9:raise Done()
            # Envelope gradient, projected to the simplex tangent.
            return -lower/scale,-(errors-weights@errors)/scale
        try:
            minimize(objective,best['mixture'].copy(),jac=True,method='SLSQP',
                     constraints=[dict(type='eq',fun=lambda z:z.sum()-1.,jac=lambda z:np.ones_like(z))],
                     bounds=[(0.,1.)]*len(w),options={'ftol':1.e-14,'maxiter':32})
        except (ValueError,Done):pass
    best.update(dual=dual,qp=n)
    return best

def blocks(y,e):
    n=e.main-3
    require(len(y)==12*n and y.shape[1]in (1,38),'complete training residual')
    yield y[:6*n]
    poly=y[6*n:].reshape(3,n,2,-1)
    for f in range(3):
        yield np.sqrt(3.)*poly[:,e.idx==f].reshape(-1,y.shape[1])

def observe(P,x,packet,jac):
    z,D=P.decode(x,jac)
    y,h,G,_=packet.work(z,jac)
    Q=[];block=[]
    for b in blocks(y,packet.e):
        block.append(float(b[:,0]@b[:,0]))
        if jac:Q.append(forms(b[:,0],b[:,1:]@D))
    return dict(z=z,values=np.array(block),h=h,models=np.array(Q),B=G@D if jac else None)

def cost(record):
    return record['values'][0],max(record['values'][1:])

def ready(branch,packet):
    M=branch.M
    J=M.lanes*(M.count['derivative_rays']+packet.e.packet+15)
    return (M.available()[1]>=2 and J<=NATIVE*M.limits['gradients'] and M.available()[0]>10000)

def response(branch,item,steps,protect):
    L=branch.L
    M=branch.M
    P=Parameter(item['z'],L,False,(),pivot=0)
    current=P.start.copy()
    packet=L.packet('k0',9,0,1.)
    mu=.00065;rho=.16
    log=[];winner=None
    first=None
    for t in range(steps):
        if not ready(branch,packet):break
        state=observe(P,current,packet,True)
        f,w=cost(state)
        if first is None:
            first=(f,w)
            require(abs(f-item['estimate'])<1.e-11,'lattice mismatch or penalty')
        a=relative(state['models'])
        if not protect:a=a[:1]
        h=state['h'];B=state['B']
        before=penalty(h,rho)
        trace=dict(start=[f,w],minimum=float(h.min()),trials=[])
        log.append(trace)
        accepted=False
        for k in range(6):
            sol=simplex(a,P.C,P.offset-P.box@current,B,h,mu,rho,M)
            p=sol.pop('step')
            trial=dict(sol,mu=mu)
            trace['trials'].append(trial)
            if sol['upper']>=before-1.e-18 or mu>.9:break
            test=current+p
            try:
                measured=observe(P,test,packet,False)
                f1,w1=cost(measured)
                change=f1-f
                if protect:change=max(change,2.5*f*(w1-w)/w)
                decrease=before-(change+penalty(measured['h'],rho))
                ratio=decrease/max(1.e-24,before-sol['upper']+mu**2*(p@p))
                trial.update(measured=[f1,w1],gain=decrease,ratio=ratio)
                if ratio>.001 and f1<=first[0] and (not protect or w1<=first[1]):
                    current=test;accepted=True
                    winner=measured
                    if ratio>.76:mu=max(.00002,mu*.54)
                    elif ratio<.23:mu*=1.65
                    break
            except ArithmeticError:trial.update(failed=True)
            mu*=3.
        if not accepted:break
    result=dict(parent=item['name'],guard_fields=protect,initial=first,iterations=log)
    if winner is not None:
        f,w=cost(winner)
        if f<first[0] and (not protect or w<=first[1]):
            # Reuse the standard two independent release reservations. Only
            # the actual six-term F participates in the final ranking.
            child=dict(item,z=winner['z'])
            if branch.nominate(child,'field'):
                new=branch.selected[-1]
                require(abs(new['estimate']-f)<1.e-11,'unmodeled native loss')
                result.update(child=new['name'],final=[f,w])
    return result

def run(branch):
    L=branch.L;M=branch.M
    M.soft=branch.G
    M.mark('field')
    prior=L.beta,L.lat,L.real_stop
    L.beta=1.;L.lat=0.;L.real_stop=True
    log=[]
    try:
        ranked=branch.sort_elite('estimate')
        for j,item in enumerate(ranked[:10]):
            if M.available()[1]<2:break
            try:
                note=response(branch,item,min(16 if j<2 else 9,M.available()[1]//2),
                              branch.conf['version']=='v5risk')
            except (ArithmeticError,ValueError,np.linalg.LinAlgError) as error:
                note=dict(parent=item['name'],issue=str(error))
            log.append(note)
    finally:
        L.beta,L.lat,L.real_stop=prior
    return log
