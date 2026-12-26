"""DG13. Price the effects of glass choice on both shape and clearance.
Elastic first-order inequalities use one common slack with a quadratic cost.
The dual formula remains separable over the six glass choices.
"""
from continuous import *

class PhysicalChart(LocalChart):
    def __init__(self,L,z,which='6b',rim=5):
        self.z=z=np.asarray(z);self.f=L.f;self.free=L.free;self.pivot=7
        self.e=e=samples(which,rim)
        self.P=P=Parameterization(z,L.f,L.free,pivot=self.pivot)
        d=z[18]-parax(z)[1] if L.free else 0.
        zz,M=focus(z,L.f,d,True,self.pivot)
        require(np.max(abs(z-zz))<1.e-8,'exact focal surface')
        if getattr(L,'engine',None):
            a,h,G,_=L.engine(L,e,self.pivot,P.sign[self.pivot]).work(z,True)
        else:
            Y,clear,_=e.real(z,True)
            a=view(Y,e,L.beta,L)
            h,G=constraints(z,clear,True,L,self.pivot,P.sign[self.pivot],Y[0])
        J=a[:,1:]@M;V=G@M
        T=np.linalg.qr(np.column_stack([J[:,P.var],J[:,19:],a[:,0]]),mode='r')
        self.B=T[:,:len(P.var)];self.D=T[:,len(P.var):-1];self.r=T[:,-1]
        self.g=h;self.G=V[:,P.var]*P.units;self.L=V[:,19:]
        self.forward=0;self.jac=e.packet

def local_model(L,z,which='6b',rim=5):
    p=samples(which,rim).packet
    if not L.available(0,p):return None
    try:C=PhysicalChart(L,z,which,rim)
    except ArithmeticError:C=None
    L.charge(0,p,dict(stage='price_chart',which=which,failed=C is None))
    return C

class Elastic(Supported):
    def __init__(self,C,damp=.0004,trust=.0003,grids=None,order=ORDER,rho=.12):
        super().__init__(C,damp,trust,grids,order)
        self.rho=rho;self.g=C.g;self.G=C.G
        self.T=np.hstack([C.L[:,i::6]@REVERT for i in self.order])
        n=self.n;m=len(self.g)
        A=np.zeros((n+1,n*2+m));A[:n,:2*n]=polytope(n)[0][:n,:2*n]
        A[:n,2*n:]=self.G.T
        A[n,2*n:]=1.
        self.Afixed=A
        H=np.zeros((n+1,n+1));H[:n,:n]=np.linalg.inv(self.Z);H[-1,-1]=1./rho
        self.Hfixed=H
    def relaxation(self):
        n=self.n;C,W,h=polytope(n);m=len(self.g)
        C0=np.zeros((n+19,C.shape[1]+m));C0[:-1,:C.shape[1]]=C
        C0[:n,-m:]=self.G.T;C0[n:-1,-m:]=self.T.T;C0[-1,-m:]=1.
        rhs=np.r_[self.lo,-self.hi,h+W@(self.ref[self.order]@TRANSFORM.T).ravel(),-self.g]
        U=np.zeros((n+19,n+19));U[:n,:n]=self.Z;U[:n,n:-1]=self.J;U[n:-1,n:-1]=self.R;U[-1,-1]=self.rho
        v=np.r_[self.u,self.w,0.]
        self.nqp+=1
        try:
            sol=quadprog.solve_qp(np.linalg.inv(U),-U.T@v,C0,rhs,factorized=True)
            x=sol[0];beta=sol[4]
            b=np.r_[beta[n:2*n]-beta[:n],np.maximum(0.,beta[-m:])]
            ctr=x[n:-1]
            detail=dict(status=1,work=int(sol[3][0]),loss=np.linalg.norm(U@x+v)**2+self.gamma,
                        min_slack=float(np.min(C0.T@x-rhs)),slack=x[-1])
            if not np.isfinite(x).all() or not np.isfinite(b).all():raise ValueError('nonfinite')
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            b=np.zeros(n+m);ctr=np.zeros(18);detail=dict(status=0,work=0)
        return b,ctr,detail
    def dual(self,b):
        beta=b[:self.n];nu=b[self.n:]
        q=np.linalg.solve(self.Z.T,beta-self.G.T@nu)
        t=np.linalg.solve(self.R.T,-self.J.T@q-self.T.T@nu)
        c=self.gamma-2.*(beta@np.where(beta>=0.,self.hi,self.lo)+q@self.u+t@self.w+nu@self.g)
        return self.w+t,float(c-q@q-t@t-(nu.sum()/self.rho)**2)
    def fit(self,ids=None):
        x=np.zeros(18) if ids is None else self.offsets(ids)
        c=self.u+self.J@x
        G=self.g+self.T@x
        rhs=np.r_[self.lo,-self.hi,-G]
        self.nqp+=1
        s=quadprog.solve_qp(self.Hfixed,np.r_[-self.Z.T@c,0.],self.Afixed,rhs,factorized=True)
        y=np.clip(s[0][:-1],self.lo,self.hi)
        beta=s[4];n=self.n
        b=np.r_[beta[n:2*n]-beta[:n],np.maximum(0.,beta[2*n:])]
        v=self.Z@y+c;t=self.R@x+self.w
        raw=float(v@v+t@t+self.gamma)
        slack=max(0.,-np.min(G+self.G@y))
        total=float(raw+(self.rho*slack)**2)
        w0,a0=self.dual(b)
        cost=float(a0+np.linalg.norm(self.R@x+w0)**2)
        return dict(ids=ids,cost=total,delta=y*self.units,b=b,raw=float(raw-self.trust**2*(x@x)-
                    self.damp**2*(y@y)),qp_gap=float(total-cost),slack=slack)
def prices(L,C,seen,ridge,tau,current=None,how='elastic',keep=1,k=6,rounds=2,maxgroups=5000,tag='price'):
    t=process_time()
    if how=='near':
        ids=glass().nearest(C.z)
        rows=[dict(ids=ids,z=apply_material(C.z,ids))]
        rec=dict()
    else:
        m=(Elastic if how in ('elastic','single') else Supported)(C,ridge,tau)
        rr,rec=m.propose(seen=seen,keep=keep,k=k,rounds=rounds,maxgroups=maxgroups,
              current=current if how=='single' else None,mode='recenter')
        rows=[]
        for a in rr:
            try:v=C.warm(a['ids'],a['delta'],'joint')
            except ArithmeticError:continue
            rows.append(dict(ids=a['ids'],z=v,cost=a['cost'],qp_gap=a['qp_gap'],raw=a['raw']))
    L.decisions.append(dict(**L.checkpoint(),tag=tag,method=how,current=current,info=rec,
                ridge=ridge,tau=tau,cpu_price=process_time()-t,
                choices=[{k:v for k,v in row.items() if k!='z'} for row in rows]))
    return rows

def trial():
    root=DATA/'DG13';guard=Guard(root)
    param=[('elastic',.00035,.0002),('free',.00035,.0002),('elastic',.00014,.00012),
           ('elastic',.0006,.00035),('near',0.,0.),('elastic',.00009,.00005)]
    for i,j in enumerate([4,14,22,30,31,38,52,54,60,62]):
        a=read(DATA/f'DG12/trial_{j}.json')
        z=np.asarray(a['stage']['z'])
        for k,(name,damp,tau) in enumerate(param):
            h=len(param)*i+k;p=root/f'trial_{h}.json'
            if p.exists():continue
            L=Ledger(Cap(),guard,beta=.055)
            t=snap(z,L)
            if np.max(abs(t-z))>1.e-7:
                x=run_local(L,t,20,relaxed=True,mu=.001,tag='snap')
                if 'z' in x:t=x['z']
            C=local_model(L,t)
            if C is not None:
                seq=prices(L,C,(),damp,tau,how=name)
                for row in seq:
                    y=run_local(L,row['z'],65,mu=.003)
                    if y and 'z' in y:L.take(L.score(y['z'],row['ids']))
            v=L.finish()
            v.update(method=name,source=j,damp=damp,tau=tau)
            save(p,v);show((h,j,name),v);guard.tick(h+1,10*len(param))
    export(root)
if __name__=='__main__':trial()
