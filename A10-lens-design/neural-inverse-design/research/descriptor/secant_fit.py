"""Optional residual calibration after a discrete glass exchange.

Each material pair gets its own short list of *measured* response differences.
No new optical derivatives or shared glass IDs. A positive-definite metric
preserves directions that the changed prescription did not probe. Fits and
small QPs run on the host. All new rays use the ordinary metered CUDA packet.
"""
from collections import Counter
import numpy as np

def fit(A,M,S,Y,ridge=.035):
    """Minimize ||(B-A) M^(-1/2)||_F² ridge + ||(B S-Y) D^-1||_F².

    S and Y have observations in columns. D_ii = norm_M(s_i). The identity
    is preserved on the M-orthogonal complement of observed directions.
    """
    if not ridge>0.:raise ValueError('positive ridge')
    if not S.size:return A
    # Tiny negative energies from cancellation cannot be used to scale columns.
    U=S.T@M
    w=np.sum(U*S.T,axis=1)
    if not np.isfinite(w).all():raise ValueError('nonfinite secant')
    use=w>1.e-20
    if not use.any():return A
    weights=np.sqrt(w[use])
    S=S[:,use]/weights;Y=Y[:,use]/weights
    U=U[use]/weights[:,None]
    K=U@S
    K=(K+K.T)*.5
    K.flat[::len(K)+1]+=ridge
    T=np.linalg.solve(K,U)
    return A+(Y-A@S)@T

def coordinates(P,z):
    # The anchor uses defocus relative to its own Gaussian image. After a
    # correction the Gaussian image may have moved; use the new one.
    from search_cost import parax
    q=P.P.P
    x=z[q.var].copy()
    x[-1]-=parax(z)[1]
    return x/q.units

def get_step(P,state,history,A0,mode,mu):
    from continuous import substep
    n=len(P.r)
    x=state['x']
    value=state['obs']
    others=[v for v in history if v is not state][-3:]
    A=A0
    if mode=='secant' and others:
        S=np.stack([v['x']-x for v in others],axis=1)
        Y=np.stack([v['obs']-value for v in others],axis=1)
        A=fit(A0,P.Q,S,Y)
    J=A[:n];B=A[n:]
    Q=J.T@J
    Q.flat[::len(Q)+1]+=mu**2
    g=J.T@value[:n]
    lo=P.P.offset-P.P.box@x
    step=substep(Q,g,P.P.C,lo,B,value[n:],P.rho)
    if not np.isfinite(step).all():raise ValueError('nonfinite update')
    return step

def calibrated(P,rows,passes=2,mode='secant'):
    """Keep first three chord trials, then take four measured trust steps.

    'chord' is an equal-trial control using the uncorrected original tangent.
    The slate returned to the optimizer is ranked by measured penalties only.
    """
    from half_starts import evaluated
    if passes!=2 or mode not in ('secant','chord') or not hasattr(P.packet,'work_many'):
        raise ValueError('CUDA response calibration requires two initial passes')
    counter=Counter()
    histories=[[]for q in rows]
    before=[None]*len(rows)
    raw=[q['z'] for q in rows]
    steps=[q['step'] for q in rows]
    damping=[max(P.mu*3.,.00075)]*len(rows)
    A0=np.vstack([P.J,P.C[len(P.P.offset):]])
    def best(i):
        return min(histories[i],key=lambda q:q['value'],default=None)
    failures=(ArithmeticError,ValueError,np.linalg.LinAlgError)
    for it in range(7):
        mapped=[];active=[]
        if it==3:
            for i in range(len(rows)):before[i]=best(i)
        for i in range(len(rows)):
            try:
                if it==0:z=raw[i]
                elif it==1 or it==2:z=P.adjust(raw[i],steps[i])
                else:
                    old=best(i)
                    if old is None:continue
                    P.meter.algebra('calibration_qp',1)
                    counter['proposed']+=1
                    P.nqp+=1
                    step=get_step(P,old,histories[i],A0,mode,damping[i])
                    if float(step@step)<1.e-18:continue
                    z=P.adjust(old['z'],step)
                if not np.isfinite(z).all():raise ValueError('geometry')
                mapped.append(z)
                active.append(i)
            except failures:
                counter['geometry_failed']+=1
                damping[i]*=3.
        if not active:break
        if it>=3:counter['extra_rays_packets']+=len(active)
        seen=set()
        for j,y,h in evaluated(P.packet,mapped,np.arange(len(mapped))):
            i=active[j];z=mapped[j];y=y[:,0]
            try:
                x=coordinates(P,z)
                box=P.P.box@x-P.P.offset
                violation=max(0.,-float(min(h.min(),box.min())))
                v=float(y@y+(P.rho*violation)**2)
                obs=np.r_[y,h]
                if not np.isfinite(v) or not np.isfinite(obs).all():raise ValueError('merit')
                old=best(i)
                if it>=3:
                    win=v<old['value']
                    counter['accepted']+=int(win)
                    damping[i]=max(.4*P.mu,damping[i]*(.60 if win else 3.))
                histories[i].append(dict(z=z,x=x,obs=obs,value=v,depth=it,error=violation))
                seen.add(i)
                if it==1:
                    raw[i]=z
                    steps[i]=P.step(y,P.extended(h,z))['step']
            except failures:counter['correction_failed']+=1
        if it>=3:
            for i in active:
                if i not in seen:
                    damping[i]*=3.
                    counter['ray_failed']+=1
    reduced=[]
    gains=[]
    for i,row in enumerate(rows):
        x=best(i)
        if x is None:continue
        b=before[i]or x
        if x['value']>b['value']:raise ArithmeticError('lost earlier trial')
        gains.append(1.-x['value']/max(b['value'],1.e-100))
        reduced.append(dict(z=x['z'],ids=row['ids'],value=x['value'],depth=x['depth'],
                  initial=histories[i][0]['value'],model=row['score'],rank=row['rank'],error=x['error']))
    cost=[y['value']for y in before if y is not None]
    info=dict(method=mode,inputs=len(rows),survivors=len(reduced),rounds=4,events=counter,
             improved=sum(t>1.e-12 for t in gains),median_gain=float(np.median(gains))if gains else None,
             prior_best=min(cost,default=None),best=min((q['value']for q in reduced),default=None))
    return reduced,info

def test():
    """Deterministic algebraic tests. No lens data or optical path used."""
    np_rng=np.random.default_rng(20260415)
    norms=[]
    for j in range(64):
        m=37;n=18;k=1+j%4
        A=np_rng.normal(size=(m,n))
        G=np_rng.normal(size=(n,n))
        M=G.T@G+.45*np.eye(n)
        S=np_rng.normal(size=(n,k))
        if j%3==2 and k>1:S[:,-1]=S[:,0]
        Y=np_rng.normal(size=(m,k))
        ridge=.035
        B=fit(A,M,S,Y,ridge)
        # Full normal equation oracle in parameter dimension.
        D=np.diag(1./np.diag(S.T@M@S))
        H=ridge*np.linalg.inv(M)
        J=np.linalg.solve(H+S@D@S.T,(A@H+Y@D@S.T).T).T
        d=abs(B-J).max()
        # Coordinates, units, sign, repetition and null observations.
        R=G+10.*np.eye(n)
        C=fit(A@R,R.T@M@R,np.linalg.solve(R,S),Y,ridge)@np.linalg.inv(R)
        factors=np_rng.choice([-.25,.5,-1.,100.],size=k)
        E=fit(A,M,S*factors,Y*factors,ridge)
        Z=fit(A,M,np.c_[S,np.zeros(n)],np.c_[Y,np.ones(m)],ridge)
        u=np_rng.normal(size=n)
        u=u-S@np.linalg.lstsq(S.T@M@S,S.T@M@u,rcond=1.e-13)[0]
        norms.append([d,abs(C-B).max(),abs(E-B).max(),abs(Z-B).max(),abs((B-A)@u).max()])
    v=np.max(norms,axis=0)
    if np.max(v)>1.e-10:raise ArithmeticError('secant fit tests')
    return dict(algebra_only=True,seed=20260415,systems=len(norms),
       errors=dict(zip(('dense_normal_equation','change_of_coordinates','units','null_observation','complement'),v)))
if __name__=='__main__':
    import sys
    from base_dg import save
    v=test()
    print(v)
    if len(sys.argv)>1:save(sys.argv[1],v)

