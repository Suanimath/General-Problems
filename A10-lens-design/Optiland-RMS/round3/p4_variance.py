"""A zero-on-catalogue dispersion penalty via a lifted convex envelope.

For an index coordinate v, minimize the spread of a mixture of real glass
points w.r.t. its barycentre v. This equals the lower envelope of the lifted
catalogue (v_i, ||D v_i||^2) minus ||D v||^2. The nonnegative defect
vanishes precisely at real catalogue points. Majorize the concave term
and solve the polyhedral epigraph Gauss--Newton QP by constraint generation.
Use the exact nonlinear defect to accept or reject the full ray step.
"""
from p4_lock import *
from scipy.linalg import solve_triangular
import clarabel as cb

CENTER=np.array([-12.8,1.,0.])
def metric(m):
    return {'base':np.array([1.,1.,1.]),'colour':np.array([.30,1.,2.]),
            'nd':np.array([1.,.5,.75]),'secondary':np.array([.35,.65,1.6]),
            'power':np.array([.85,1.,.5])}[m]
@lru_cache(32)
def lower_hull(S,weights):
    v=V[np.asarray(S)]-CENTER;W=np.array(weights)
    if W.size==9:
        W=W.reshape(3,3)
        assert np.linalg.eigvalsh(W).min()>0. and np.allclose(W,W.T)
        y=np.sum((v@W)*v,axis=1)
    else:y=(v*v)@(W**2)
    hull=ConvexHull(np.column_stack((v,y)))
    eq=hull.equations
    ok=eq[:,3]<-1.e-8
    slope=-eq[ok,:3]/eq[ok,3:4]
    # Every included support passes exactly through at least one lifted
    # vertex, even if Qhull's fitted offset lost precision.
    offset=np.hstack([(y[:,None]-v@slope[i:i+384].T).min(axis=0)for i in range(0,len(slope),384)])
    return np.ascontiguousarray(slope),offset

class Lift:
    def __init__(self,S,weights):
        self.S=S
        self.active=np.flatnonzero([len(s)>1 for s in S])
        self.weight=np.asarray(weights)
        if self.weight.shape==(3,):self.weight=np.tile(self.weight,(6,1))
        self.full=self.weight.ndim==3
        self.W=self.weight[self.active] if self.full else self.weight[self.active]**2
        self.n=len(self.active)
        self.hull=[lower_hull(S[j],tuple(self.weight[j].ravel()))for j in self.active]
        self.cols,self.A,self.b=constraints(S)
        self.idx=np.stack([np.searchsorted(self.cols,25+3*j+np.arange(3)) for j in self.active])


    def points(self,v):
        return v[25:].reshape(6,3)[self.active]-CENTER
    def dual(self,x):
        return np.einsum('bij,bj->bi',self.W,x)if self.full else self.W*x
    def norm_at(self,j,D):
        if not self.full:return np.linalg.norm(D*self.weight[j],axis=1)
        return np.linalg.norm(D@np.linalg.cholesky(self.weight[j]),axis=1)
    def oracle(self,u):
        m=[];a=[]
        for p,(U,b)in zip(u,self.hull):
            vals=U@p+b
            j=int(np.argmax(vals));m.append(vals[j]);a.append(j)
        return np.array(m),np.array(a)
    def spread(self,v):
        u=self.points(v)
        h,_=self.oracle(u)
        return (h-np.sum(u*self.dual(u),axis=1)).clip(0.)
    def cut(self,x,ids):
        # For each epigraph t_j: -a_j @ d + t_j >= c_j, where this
        # supporting plane is shifted by the tangent of ||D v||^2.
        idx=np.array([j for j,k in ids],int)
        slopes=np.array([self.hull[j][0][k]for j,k in ids])
        offs=np.array([self.hull[j][1][k]for j,k in ids])
        dual=self.dual(x)[idx]
        plane=slopes-2.*dual
        c=offs+np.sum((slopes-dual)*x[idx],axis=1)
        M=np.zeros((len(ids),len(self.cols)))
        M[np.arange(len(ids))[:,None],self.idx[idx]]=plane
        return M,np.eye(self.n)[idx],c
    def quadratic(self,v,H,q,G,s,eta,beta,cuts=None,maxit=26):
        if cuts is None:cuts=set()
        K=len(self.cols);d=K+40+self.n
        u=self.points(v)
        m,a=self.oracle(u)
        cuts.update(enumerate(map(int,a)))
        # Whiten the curvature in the continuous shape and index axes.
        L=np.linalg.cholesky(H)
        Y=solve_triangular(L.T,np.eye(K),lower=False,check_finite=False)
        A=-(self.A[:,self.cols]@Y)
        b=self.b+self.A@v
        gw=-G@Y
        linear=np.r_[q@Y,np.zeros(40),.5*np.broadcast_to(beta,(self.n,))]
        Hess=csc_matrix(np.diag(np.r_[np.ones(K+40),np.zeros(self.n)]))
        # Raw polytope and geometry rows use the sign (-A)dx <= slack.
        maxerr=np.inf
        near=set(np.flatnonzero(b<.018).tolist())
        best=None

        for outer in range(maxit):
            f,C,rhs=self.cut(u,sorted(cuts))
            I=sorted(near)
            N=40+len(I)+len(cuts)+self.n
            M=np.zeros((N,d))
            M[:40,:K]=gw
            M[:40,K:K+40]=-np.eye(40)/eta
            e=40+len(I)
            M[40:e,:K]=A[I]
            M[e:-self.n,:K]=f@Y
            M[e:-self.n,-self.n:]=-C
            M[-self.n:,-self.n:]=-np.eye(self.n)
            btot=np.r_[s,b[I],-rhs,np.zeros(self.n)]
            aux=config()
            aux.max_iter=100
            aux.tol_gap_abs=aux.tol_gap_rel=1.e-10
            sol=cb.DefaultSolver(Hess,linear,csc_matrix(M),btot,[cb.NonnegativeConeT(N)],aux).solve()
            status=str(sol.status)
            zz=np.asarray(sol.x)
            if 'Infeasible' in status or not np.isfinite(zz).all():
                raise ArithmeticError(status)
            t=zz[-self.n:]
            dx=Y@zz[:K]
            candidate=u+dx[self.idx]
            g,h=self.oracle(candidate)
            extra=g-np.sum((2.*candidate-u)*self.dual(u),axis=1)-t
            violation=A@zz[:K]-b
            maxerr=max(max(extra),max(violation),0.)
            mu=np.asarray(sol.z)
            residual=linear+Hess@zz+M.T@mu
            best=(dx,dict(outer=outer+1,cuts=len(cuts),error=float(maxerr),hull_error=float(max(violation)),
                 stationarity=float(abs(residual).max()),comp=float(max(abs((btot-M@zz)*mu))),
                 dual_min=float(min(mu)),slack=float(min(btot-M@zz)),solver=status))
            old=len(cuts)+len(near)
            near.update(np.flatnonzero(violation>3.e-10).tolist())
            cuts.update((j,int(h[j]))for j in range(self.n)if extra[j]>5.e-8)
            if len(cuts)+len(near)==old:break
        if best is None:raise ArithmeticError('empty epigraph')
        return best


def test():
    from scipy.optimize import linprog
    x,I=load_root('p4Long:15')
    l=Lift(product,metric('base'))
    v=raw(x);u=l.points(v)
    e=l.spread(v)
    print('defect',e,'hull',l.hull[0][0].shape)
    W=l.W[0];Z=V[catalogue]-CENTER
    y=(Z*Z)@W
    a,b=l.hull[0]
    val=np.hstack([(a@z.T+b[:,None]).max(0)for z in np.array_split(Z,25)])
    print('max vertex discrepancy',max(abs(val-y)))
    assert max(abs(val-y))<2.e-8
    import warnings
    for p,ee in zip(u,e):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result=linprog(y,A_eq=np.vstack((np.ones(len(y)),Z.T)),b_eq=np.r_[1.,p],
                    bounds=(0.,None),method='highs',options={'threads':1,'primal_feasibility_tolerance':1.e-9})
        assert result.success,result.message
        spread=result.fun-(p*p)@W
        print('vs simplex',ee,spread,ee-spread)
        assert abs(ee-spread)<5.e-8
    R,C=rays(7)(optical(v),44,5)
    J=pullback(R,v)[l.cols]
    A=pullback(C,v)[l.cols].T
    H=J@J.T+np.diag(1.e-4*qc.metric[l.cols]**2)
    q=J@R[0]
    for pen in [.0003,.0015,.035]:
        step,rec=l.quadratic(v,H,q,A,C[0],15.,pen)
        print('test',pen,norm(step),rec)
        assert rec['error']<1.e-6 and rec['slack']> -2.e-6
if __name__=='__main__'and sys.argv[1]=='test':test()


def anneal(x,measure,penalties,tag,level=7,preset='f4c',cycles=20):
    t0=time.monotonic();S=measure.S;c=measure.cols
    penalty_scale=getattr(measure,'scale',np.ones(measure.n))
    F=rays(level,preset)
    v=constrain(raw(x),S)
    hist=[];X=[];I=[];tracker=[];real={}
    w=10.;ridge=.00012
    final=False
    for k,pen in enumerate(penalties):
        cuts=set()
        beta=pen*penalty_scale
        def value(z,R,G):
            return merit(R[0],G[0],w)+measure.spread(z)@beta
        damp=ridge
        previous=np.inf
        accepted=0
        for step in range(cycles):
            o=F(optical(v),44,5)
            if o is None:raise ArithmeticError('lost reference')
            R,U=o
            J=pullback(R,v)[c];C=pullback(U,v)[c].T
            s=U[0].copy()
            H=J@J.T;g=J@R[0]
            old=value(v,R,U);success=False
            assert old<previous+1.e-8
            for j in range(6):
                try:
                    M=H+np.diag(damp*qc.metric[c]**2)
                    dx,rec=measure.quadratic(v,M,g,C,s,w,beta,cuts)
                except ArithmeticError:
                    damp*=6.;continue
                tracker.append(rec)
                z=v.copy();z[c]+=dx
                if rec['hull_error']>1.e-12:z=constrain(z,S)
                for alpha in [1.,.46,.18]:
                    new=v+alpha*(z-v)
                    hit=F(optical(new),1,5)
                    if hit is None:continue
                    score=value(new,*hit)
                    if score<old:
                        success=True;v=new;accepted+=1
                        damp=max(1.e-8,damp*(.45 if alpha>.6 else 1.2))
                        previous=old
                        break
                if success:break
                damp*=6.
            if not success or abs(score-old)<1.e-10:break

        z=optical(v)
        ids=[];dist=[]
        for j,group in enumerate(S):
            D=V[list(group)]-v[25+3*j:28+3*j]
            e=measure.norm_at(j,D);t=int(e.argmin())
            ids.append(group[t]);dist.append(e[t])
        rho=measure.spread(v)
        o=F(z,1,5)
        code=tuple(ids)
        if code not in real or k==len(penalties)-1 or max(dist)<.001:
            answer=refine(z,exact(ids),[(7,8.,43),(13,45.,36)],.00013,preset)
            if answer is not None:
                y,cost=answer[:2]
                if cost<.204:
                    y,cost,_=refine(y,exact(ids),[(14,450.,26),(16,3100.,13)],.00001,preset)
                if code not in real or real[code][0]>cost:real[code]=(float(cost),y)
        valueR=float(real.get(code,(10.,))[0])
        best=min((j[0]for j in real.values()),default=10.)
        record=[float(pen),accepted,float(rho.sum()),float(max(dist)),norm(o[0][0]),float(max(violation(z))),valueR,best]
        print(tag,k,'stage',np.round(record,8),round(time.monotonic()-t0,2),flush=True)
        X.append(z);hist.append(record);I.append(ids)
        if max(dist)<.00001:break
    if tag is None:return real,hist,X,I,tracker
    if real:
        order=sorted(real,key=lambda j:real[j][0])
        print('best',tag,real[order[0]][0],desc(order[0]),flush=True)
        np.savez('models/'+tag+'.npz',x=X,history=hist,I=I,ids=order,real=[real[j][1]for j in order],c=[real[j][0]for j in order])
    save('runs/'+tag+'_epigraph.json',dict(history=hist,qp=tracker))

def go(key,tag,held='0',met='base',level='7',t='21',preset='f4c'):
    x,I=load_root(key)
    S=scopes(I,tuple(int(j)-1 for j in held if int(j)>0))
    l=Lift(S,metric(met))
    seq=np.geomspace(.00018,4.,14)
    anneal(x,l,seq,tag,int(level),preset,int(t))

if __name__=='__main__'and sys.argv[1]=='run':go(*sys.argv[2:])

