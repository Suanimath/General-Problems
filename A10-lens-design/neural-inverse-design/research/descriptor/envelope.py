"""DG10. Tighten each unfinished catalog search node with supporting prices.

Partially assigned slots are charged their full nonnegative supporting
gaps. Remaining slots are optimistically priced at zero. The scalar
offset uses actual minima on the finite sets, so the supporting point
need not be feasible, stationary, or even a particularly good estimate.
"""
from catalog_search import *
from catalog_search import _f64
from scipy.spatial import ConvexHull
import quadprog
CAT.search_weighted.argtypes=[_f64]+CAT.search_glasses.argtypes
CAT.search_weighted.restype=ct.c_int

@lru_cache(6)
def polytope(n):
    # Exact number of material coordinates per physical slot, sharing one map.
    hull=ConvexHull(catalog()[0][unique()]@TRANSFORM.T)
    normals=hull.equations[:,:3];inter=hull.equations[:,3]
    W=np.kron(np.eye(6),normals)
    I=np.eye(n)
    A=np.zeros((n*2+len(W),n+18))
    A[:n,:n]=I;A[n:2*n,:n]=-I;A[2*n:,n:]=-W
    return A.T,W,np.tile(inter,6)
class Supported(Triangular):
    def relaxation(self):
        n=self.n
        C,W,h=polytope(n)
        rhs=np.r_[self.lo,-self.hi,h+W@(self.ref[self.order]@TRANSFORM.T).ravel()]
        U=np.zeros((n+18,n+18));U[:n,:n]=self.Z;U[:n,n:]=self.J;U[n:,n:]=self.R
        v=np.r_[self.u,self.w]
        self.nqp+=1
        try:
            sol=quadprog.solve_qp(np.linalg.inv(U),-U.T@v,C,rhs,factorized=True)
            y=sol[0];beta=sol[4]
            b=beta[n:2*n]-beta[:n]
            ctr=y[n:]
            detail=dict(status=1,work=int(sol[3][0]),loss=float(np.linalg.norm(U@y+v)**2+self.gamma),
                     min_slack=float(np.min(C.T@y-rhs)))
            if not np.isfinite(y).all() or not np.isfinite(b).all():raise ValueError('nonfinite')
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            # Valid (possibly weaker) support at the catalog chart origin.
            b=np.zeros(n);ctr=np.zeros(18);detail=dict(status=0,work=0)
        return b,ctr,detail

    def translate(self,b,center):
        w,c=self.dual(b)
        v=self.R@center
        linear=2.*(self.R.T@(v+w))
        costs=np.einsum('ijk,ik->ij',self.xyz,linear.reshape(6,3))
        mins=costs.min(axis=1)
        weights=np.ascontiguousarray(costs-mins[:,None])
        bias=float(c+w@w-v@v+mins.sum())
        return weights,-v,bias

    def weighted(self,b,center,k=8,maxgroups=9000):
        weights,w,c=self.translate(b,center)
        vals=np.zeros(k);out=np.zeros((k,6),np.int32);extra=np.zeros(5)
        m=CAT.search_weighted(weights,self.R,np.ascontiguousarray(w),self.xyz,self.size,k,maxgroups,vals,out,extra)
        require(m>0,'catalog query')
        ids=self.grids[np.arange(6),out[:m]][:,self.restore]
        floor=float(min(extra[4],extra[3])+c)
        return ids,vals[:m]+c,dict(nodes=int(extra[0]),tried=int(extra[1]),leaves=int(extra[2]),
               complete=bool(extra[4]<=extra[3]),floor=floor if np.isfinite(floor) else float(vals[m-1]+c),relax_floor=c)

    def query(self,b,k,maxgroups=9000):
        if self.recenter:
            # Best support for this individual price on the continuous glass hull.
            w,c=self.dual(b);_,W,h=polytope(self.n)
            rhs=h+W@(self.ref[self.order]@TRANSFORM.T).ravel()
            self.nqp+=1
            try:
                sol=quadprog.solve_qp(np.linalg.inv(self.R),-self.R.T@w,(-W).T,rhs,factorized=True)
                self.center=sol[0]
            except (ValueError,np.linalg.LinAlgError):pass
        return self.weighted(b,self.center,k,maxgroups)

    def propose(self,seen=(),keep=1,k=5,rounds=2,maxgroups=4000,current=None,mode='hull'):
        logs=[];known={};lower=0.;self.recenter=False
        if mode in ('hull','recenter'):
            b,self.center,rel=self.relaxation()
        else:
            b=self.fit()['b'];self.center=np.zeros(18);rel=dict(status=-1)
        for step in range(rounds):
            if current is not None:ids,cost,rep=self.singles(b,np.asarray(current),k)
            elif mode=='plain':ids,cost,rep=super().query(b,k,maxgroups)
            else:ids,cost,rep=self.query(b,k,maxgroups)
            floor=rep['floor']
            for g,lb in zip(ids,cost):
                code=key(g)
                if code in known or code in seen:continue
                if len(known)>=keep and lb>=best[keep-1]['cost']:
                    floor=min(lb,floor);break
                known[code]=self.fit(g)
                best=sorted(known.values(),key=lambda x:x['cost'])
            lower=max(lower,floor)
            logs.append(dict(rep,low=lower,evaluated=len(known)))
            if len(known)>=keep and lower>=best[keep-1]['cost']-1.e-14:break
            if known:b=.35*b+.65*best[0]['b']
            self.recenter=mode=='recenter'
            k=min(256,2*k)
        sel=best[:keep] if known else []
        # gap to best of all unexcluded, including numerical gaps for solved QPs.
        if known:lower=min(lower,min(t['cost']-t['qp_gap'] for t in known.values()))
        return sel,dict(rounds=logs,qp=self.nqp,support=rel,lower=lower,
                       gap=max(0.,sel[0]['cost']-lower) if sel else None)

def compare():
    from test_catalog import init
    root=DATA/'DG10';guard=Guard(root);out=[]
    for j in (0,6,12,35):
        C,g=init(j);seen={key(g)}
        for damp,tau in [(4.e-4,0.),(4.e-4,.00015),(.00035,.00035),(.00015,.00025),(.0006,.00065)]:
            for how in ['hull','recenter','ref']:
                u=process_time();S=Supported(C,damp,tau)
                rows,x=S.propose(seen,k=8,rounds=2,maxgroups=9000,mode=how)
                tm=process_time()-u
                row=rows[0] if rows else None
                print(j,damp,tau,how,'%6.2f'%(tm*1000),x['qp'],[r['nodes'] for r in x['rounds']],
                    None if not rows else ('%.3g'%(x['gap']/row['cost']),round(row['cost']*1.e6,3),int(sum(row['ids']!=g))),flush=True)
                out.append(dict(source=j,ref=g,damp=damp,tau=tau,cpu=tm,best=row,log=x,mode=how))
                guard.tick(0,1)
        save(root/'compare.json',out)
    guard.tick(1,1)
if __name__=='__main__':compare()
