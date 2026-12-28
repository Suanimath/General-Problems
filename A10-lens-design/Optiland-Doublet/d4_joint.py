"""Nonlinear achromat recourse with a joint variance lifting of ordered glass pairs.

Geometry, common-focus elimination and the real aiming system are retained
throughout. All mixtures are proposal-only. Discrete candidates are later
exported by d4_check through the ordinary material catalogue.
"""
from d4_price import *
from scipy.linalg import block_diag,solve_triangular
from scipy.sparse import csc_matrix,eye as speye
import clarabel as cb

def settings():
    o=cb.DefaultSettings();o.verbose=False;o.max_iter=90;o.max_threads=1
    o.tol_feas=2.e-9;o.tol_gap_abs=1.e-10;o.tol_gap_rel=1.e-9
    return o

def wpairs(C,M):
    return np.sum((C@M)*C,axis=1)

def program(H,L,r,A,g,pairs,x,M,beta,eta):
    # H is inverse R from QR. L is JH. Positions in H's chart have unit
    # objective Hessian (regularization included). Soft signed slacks are
    # quadratic; adversarial trials still have to pass nonlinear acceptance.
    k=len(H);p=len(pairs);m=len(g)
    V=center(pairs)-x
    n=k+p+m
    G=np.zeros((7+p+m,n));q=np.zeros(n);h=np.zeros(len(G))
    G[:6,:k]=-H[-6:];G[:6,k:k+p]=V.T
    G[6,k:k+p]=1.;h[6]=1.
    G[7:7+p,k:k+p]=-np.eye(p)
    G[7+p:,:k]=-A@H
    G[7+p:,k+p:]=-np.eye(m)/eta
    h[7+p:]=g
    cost=beta*wpairs(V,M);q[k:k+p]=cost
    q[:k]=r@L
    P=np.ones(n);P[k:k+p]=0.
    solver=cb.DefaultSolver(csc_matrix(np.diag(P)),q,csc_matrix(G),h,[cb.ZeroConeT(7),cb.NonnegativeConeT(p+m)],settings())
    sol=solver.solve();status=str(sol.status)
    if status not in ('Solved','AlmostSolved'):raise ArithmeticError(status)
    b=np.asarray(sol.x);mu=np.asarray(sol.z)
    err=max(np.max(abs((G@b-h)[:7])),np.max(G@b-h),np.max(abs(q+b*P+G.T@mu)))
    z=np.maximum(0.,b[k:k+p]);z/=z.sum()
    d=H@b[:k]
    actual=V.T@z
    error=np.max(abs(d[-6:]-actual));d[-6:]=actual

    primal=max(0.,-float(np.min(mu[7:])))
    complementary=np.max(np.abs(mu*(G@b-h)))
    return d,z,mu[:6],float(mu[6]),dict(error=float(err),displacement_error=float(error),
       complementarity=float(complementary),dual_negative=primal,objective=float(sol.obj_val),status=status)

def master(r,J,g,A,pairs,x,prices,M,beta,eta,damp,scale,cut=13):
    # A change of basis regularizes near-null geometry and colour columns.
    R=np.linalg.qr(np.vstack((J,np.diag(np.sqrt(damp)/scale))),mode='r')
    T=solve_triangular(R,np.eye(len(R)))
    L=J@T
    history=[];catalogue=[];known={tuple(k)for k in pairs};seen=set()
    for k in range(cut):
        rows=np.asarray(sorted(known))
        d,z,grad,off,info=program(T,L,r,A,g,rows,x,M,beta,eta)
        cost,p=prices.run(x,grad,M*beta,keep=10)
        gap=cost[0]+off
        info.update(reduced_min=float(gap),support=len(rows))
        history.append(info)
        for v,i in zip(cost,p):
            code=tuple(i)
            if code not in seen:
                catalogue.append((code,float(v+off)))
                seen.add(code)
        if gap>-2.e-8 or k+1==cut:break
        choices={tuple(i) for v,i in zip(cost,p) if v+off<.20*gap}
        if choices.issubset(known):break
        known.update(choices)
    return d,z,rows,history,catalogue

class Optics:
    def __init__(self,src,amin=.42,eps=1.e-5,n=4,m=12):
        x,i,s=load(src)
        self.s=s;self.init=x.copy();self.f=np.array([0,1,2,3,4,5,8]+([7] if s==4 else []))
        self.scale=np.r_[np.array([.5,.62,.62,1.2,.38,1.,.1,.14,.4])[self.f],np.tile([.60,.36,.21],2)]
        self.n=n;self.m=m;self.e=eps;self.amin=amin;self.calls=0
        self.i=i;self.x0=np.r_[x[self.f],center(i).ravel()]
        self.order=np.sign(V[i[1]]-V[i[0]])
        self.slack=np.array([180.,180.,180.,180.,1.,.12,1.,1.,.5,.5,8.,210.,.5,.5,8.,210.,.5,.5,3.,3.,15.,.3,1.,.5,.12])

    def physical(self,x):
        v=self.init.copy();v[self.f]=x[:-6]
        G0=x[-6:].reshape(2,3)@inv.T
        return v,G0
    def trace(self,x,high=False):
        y,H=self.physical(x)
        self.calls+=1
        Vloc=(H[:,1]-1.)/(H[:,0]-H[:,2])
        n,m=(16,64)if high else (self.n,self.m)
        r,g,info=trace(y,H,self.s,n,m,self.e,self.amin,full=True)
        signed=(Vloc[1]-Vloc[0])*self.order
        if signed<=0.:raise ArithmeticError('order')
        s=np.r_[g*self.slack,.08*(signed-.04)]
        return r,s,info
    def value(self,x):return np.concatenate(self.trace(x)[:2])
    def jets(self,x):
        y=self.value(x);D=[]
        for d in np.diag(self.scale)*2.e-6:
            try:
                a,b=self.value(x+d),self.value(x-d)
                D.append((a-b)*.5/(np.max(abs(d))))
            except ArithmeticError:
                try:D.append((self.value(x+d)-y)/np.max(abs(d)))
                except ArithmeticError:D.append((y-self.value(x-d))/np.max(abs(d)))
        J=np.array(D).T
        return y[:-26],J[:-26],y[-26:],J[-26:]
    def metric(self,z,kind='joint'):
        if kind=='scaled':return np.diag(np.tile([.35,.65,1.6],2)**2)
        r,J,s,A=self.jets(z)
        B=np.vstack((J,9.*A[s<4.e-5],np.diag(.001/self.scale)))
        Z=np.linalg.qr(B,mode='r')[-6:,-6:]
        M=Z.T@Z
        a,u=np.linalg.eigh(M)
        Q=(u*np.maximum(a,1.e-12)**.65)@u.T
        Q*=6./np.trace(Q)
        if kind=='split':Q=block_diag(Q[:3,:3],Q[3:,3:])
        return Q+.031*np.diag(np.tile([.3,.60,1.35],2)**2)

def evaluate(y,x,M,w,pairs,r,s,eta,beta):
    if np.max(abs(w@center(pairs)-x[-6:]))>1.e-6:raise ValueError('inconsistent barycentre')
    return float(.5*r@r+.5*eta*eta*np.sum(np.minimum(s,0.)**2)+beta*w@wpairs(center(pairs)-x[-6:],M))


def fit(src,dst,kind='joint',amin='.42',steps='9',gain='1.',side='auto'):
    t0=time.monotonic()
    optics=Optics(src,float(amin),1.e-5)
    x=optics.x0.copy();prices=Price(optics.order,side!='cpu')
    M=optics.metric(x,kind)
    A=np.array([optics.i]);w=np.ones(1)
    eta=4.;lm=.00004
    done=[];alltrials=[];arch=[];recommend={}
    # beta=0 is the real-pair convex hull relaxation. The variance schedule
    # gradually drives the joint distribution to low-spread real pairs.
    path=[0.,0.,0.,.00002,.00006,.0002,.0005,.001,.003,.01,.03,.1,.3,1.]
    for stage,b0 in enumerate(path):
        beta=float(gain)*b0
        accepted=0;history=[]
        for it in range(int(steps)):
            r,J,g,D=optics.jets(x)
            value=evaluate(None,x,M,w,A,r,g,eta,beta)
            good=False
            for retry in range(5):
                try:
                    d,u,S,trials,discovered=master(r,J,g,D,A,x[-6:],prices,M,beta,eta,lm,optics.scale)
                except (ArithmeticError,np.linalg.LinAlgError):
                    lm*=8.;continue
                alltrials.append(dict(stage=stage,it=it,retry=retry,beta=beta,lm=lm,history=trials))
                known={tuple(j):v for j,v in zip(A,w)}
                old=np.array([known.get(tuple(i),0.)for i in S])
                assert abs(old.sum()-1.)<1.e-7
                progress=float(np.linalg.norm(d/optics.scale))
                scale=min(1.,.83/max(progress,1.e-12))
                for trial in range(7):
                    y=x+scale*d
                    weight=(1.-scale)*old+scale*u
                    try:
                        u1,v1,t1=optics.trace(y)
                        actual=evaluate(None,y,M,weight,S,u1,v1,eta,beta)
                    except ArithmeticError:actual=np.inf
                    if actual<value-1.e-13:good=True;break
                    scale*=.5
                for code,cost in discovered[:4]:
                    recommend.setdefault(code,[]).append((cost,stage,it,x.copy()))
                if good:
                    keep=weight>1.e-8
                    A=S[keep];w=weight[keep];w/=w.sum()
                    y[-6:]=w@center(A)
                    x=y
                    lm=np.clip(lm*(.48 if scale>.67 else 1.6),1.e-8,.3)

                    accepted+=1;history.append([value,actual,progress,scale,min(v1),trials[-1]['reduced_min']]);break
                lm*=6.
            if not good or value-actual<2.e-10:break
        r,g,info=optics.trace(x,True)
        shape,L=optics.physical(x);shape[6]=10.*info[21]
        energy=wpairs(center(A)-x[-6:],M)
        for v,k in zip(w,A):
            if v>1.e-6:arch.append((shape.copy(),k.copy(),v,stage))
        dom=int(w.argmax())
        exact=bool(w[dom]>1.-1.e-12 and np.linalg.norm(L-G[A[dom]])<1.e-12)
        rec=dict(stage=stage,beta=beta,tag=src,score=r@r,min_slack=min(g),height=info[16],spread=w@energy,
             support=len(w),dominant=[names[i]for i in A[dom]],mass=w[dom],weights=w.tolist(),pairs=A.tolist(),
             exact=exact,geometry=shape.tolist(),h=x[-6:].tolist(),accepted=accepted,steps=history,
             trace_count=optics.calls,price_count=prices.calls,elapsed=time.monotonic()-t0)
        done.append(rec)
        print(dst,stage,round(rec['score'],10),round(rec['min_slack'],7),len(w),round(rec['spread'],7),round(w[dom],6),
              rec['dominant'],prices.calls,round(time.monotonic()-t0,2),flush=True)
        if stage>3 and exact:break
    out=dict(source=src,kind=kind,gain=float(gain),amin=float(amin),schedule=path,
         M=M.tolist(),price_calls=prices.calls,trace_calls=optics.calls,records=done,elapsed=time.monotonic()-t0,
         oracle=prices.cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if prices.gpu else 'numpy')
    P.joinpath(dst+'_mixture.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    P.joinpath(dst+'_masters.json').write_text(json.dumps(alltrials,allow_nan=False)+'\n')
    for code,guides in recommend.items():
        item=min(guides,key=lambda z:z[0])
        arch.append((optics.physical(item[3])[0],list(code),0.,item[1]))
    Y,I,T,U=map(np.asarray,zip(*arch))
    np.savez('models/'+dst+'.npz',z=Y,I=I,s=np.full(len(Y),optics.s),weight=T,stage=U,src=src,amin=float(amin))
if __name__=='__main__':fit(*sys.argv[1:])

