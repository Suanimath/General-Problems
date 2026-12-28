"""Trust regions in the 18 *raw* indices, restricted to the product hull.

Each search node minorizes the concave eigendirections by secants.
Convex subproblems use an SOCP with the unmodified Euclidean ball.
The branching gap is a numerical diagnostic for the local quadratic,
not a proof for nonlinear imaging. Physical verification is separate.
"""
import math,heapq,itertools,time,json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.linalg import block_diag,null_space
from scipy.spatial import ConvexHull
from scipy.optimize import nnls
from scipy.sparse import csc_matrix
import clarabel as cb
from q4_core import G,desc,names,catalogue,save
from p4_anchor import load_anchor

@lru_cache(4096)
def hull3(group):
    g=G[np.asarray(group)]
    center=g.mean(axis=0)
    _,s,T=np.linalg.svd(g-center,full_matrices=True)
    rank=np.sum(s>2.e-12)
    if rank>=2:
        Q=ConvexHull((g-center)@T[:rank].T)
        U=Q.equations[:,:rank]@T[:rank]
        if rank==2:U=np.r_[U,T[2:],-T[2:]]
    else:U=np.r_[T,-T]
    U=U[np.sort(np.unique(np.round(U,12),axis=0,return_index=True)[1])]
    # Recompute each support at an actual catalogue vertex instead of
    # propagating Qhull's rounded offset. All input dots are admitted.
    return U,(g@U.T).max(axis=0)

allids=tuple(catalogue.tolist())
product=(allids,)*6
def facets(n,sets=product):
    blocks=[hull3(tuple(s))for s in sets]
    A=block_diag(*(b[0]for b in blocks))
    b=np.hstack([q[1]for q in blocks])-A@n.ravel()
    return A,b
def norm(x):return float(np.linalg.norm(x))
def project(u,A):
    # Euclidean projection to {z: A z <= 0} via Moreau decomposition.
    if len(A)==0:return u.copy(),np.empty(0)
    lam,err=nnls(A.T,u,maxiter=10000)
    return u-A.T@lam,lam


def polar_test(A):
    D=np.r_[np.eye(A.shape[1]),-np.eye(A.shape[1])]
    res=[];ev=[];mv=[]
    for d in D:
        p,mu=project(d,A)
        res.append(norm(p));ev.append(float(np.max(A@p)));mv.append(np.max(mu))
    return dict(projection=res,worst=max(res),violation=max(ev),peak_dual=float(max(mv)))

def check_first(name='p4s',tag='p4n'):
    p=load_anchor(name)
    n=p['x'][26:];R=p['R'];r=p['r']
    A,b=facets(n)
    T=A[b<2.e-12]
    lam,V=np.linalg.eigh(R)
    N=V[:,lam<0]
    w=(N*N).T.reshape(-1,6,3).sum(axis=2)
    q,mu=project(-r,T)
    x,mm=project(-N.T@r,T@N)
    bad=np.max(.002*A@np.column_stack((N,-N))-b[:,None],axis=0)
    P=polar_test(T@N)
    print('active',len(T),'spectrum',lam[:N.shape[1]],'violation',bad,flush=True)
    print('tangent',norm(q),float(max(T@q)),float(q@r),'neg',norm(x),'polar',P,flush=True)
    choices=[]
    for j in range(6):
        sl=slice(3*j,3*j+3)
        v=G[catalogue]-n[sl]
        a=v@r[sl]
        H=np.einsum('ij,ij->i',v,v@R[sl,sl])
        sq=np.linalg.norm(v,axis=1)
        step=np.minimum(1.,.002/np.maximum(1.e-12,sq))
        mid=np.divide(-a,H,out=step.copy(),where=H>1.e-22)
        u=np.clip(mid,0.,step)
        f=u*(a+.5*H*u)
        k=f.argmin()
        rec=dict(slot=j+1,negative_slope=int((a< -1.e-14).sum()),
                 full_replacements_negative=int(((a+H*.5)<-1.e-13).sum()),
                 lowest_slope=float(min(a)),steepest=names[catalogue[a.argmin()]],
                 best_partial=names[catalogue[k]],fraction=float(u[k]),increment=float(f[k]))
        choices.append(rec)
        print('partial',j+1,rec['negative_slope'],rec['full_replacements_negative'],rec['best_partial'],u[k],min(f))

    doc=dict(key=name,vertices=len(catalogue),coordinate='raw F,d,C',active=int(len(T)),min_slack=float(b.min()),
         eigenvalues=lam.tolist(),weights=w.tolist(),violations_2e3=bad.tolist(),polar_negative=P,
         tangent_norm=norm(q),negative_tangent_norm=norm(x),tangent_direction=(q/norm(q)).tolist(),
         max_tangent_slack_violation=float((T@q).max()),complementarity=float(np.max(abs((T@q)*mu))),
         neutral_basis_dim=null_space(r[None,:]).shape[1],single_fractional=choices)
    save('runs/'+tag+'_cone.json',doc)
    np.savez('runs/'+tag+'_cone.npz',A=A,b=b,r=r,R=R,T=T,V=V,lam=lam,g=q,tangent_mu=mu,negative=x)
if __name__=='__main__'and sys.argv[1]=='cone':check_first(*sys.argv[2:])


def config():
    opt=cb.DefaultSettings()
    opt.verbose=False
    opt.max_threads=1
    opt.max_iter=150
    opt.tol_gap_abs=opt.tol_gap_rel=1.5e-10
    opt.tol_feas=2.e-11
    opt.tol_infeas_abs=opt.tol_infeas_rel=1.e-10
    return opt
def program(diag,h,A,b):
    """Convex diagonal QP, linear inequalities and unit 2-ball."""
    d=len(h)
    W=1./np.sqrt(np.maximum(diag,.2))
    scales=1./np.maximum(np.linalg.norm(A*W,axis=1),1.e-7)
    t=np.vstack((A*scales[:,None],np.zeros((1,d)),-np.eye(d)))
    solver=cb.DefaultSolver(csc_matrix(np.diag(W*W*diag)),h*W,csc_matrix(t*W),
             np.r_[b*scales,1.,np.zeros(d)],[cb.NonnegativeConeT(len(b)),cb.SecondOrderConeT(d+1)],config())
    sol=solver.solve()
    if 'Infeasible' in str(sol.status):
        return None
    z=W*np.array(sol.x)
    mu=np.maximum(np.array(sol.z[:len(b)])*scales,0.)
    nu=float(sol.z[len(b)])
    # Supporting plane of the convex term, plus any nonnegative linear
    # multipliers and minimization over the unit ball in unscaled axes.
    grad=diag*z+h
    lower=-.5*np.dot(diag*z,z)-b@mu-norm(grad+A.T@mu)
    err=max(np.max(A@z-b,initial=0.),norm(z)-1.)
    if not np.isfinite(lower) or err>2.e-6:
        return None
    return z,lower,mu,nu,str(sol.status),err

class Trust:
    def __init__(self,R,r,A,b,rho,critical=False,basis=None,scale=None):
        if basis is None:basis=np.eye(len(r))
        if critical:
            # First-order neutral directions. Include every hull contact.
            rows=b<2.e-12
            A=A[rows];b=np.zeros(len(A))
            U=null_space((r@basis)[None,:])
            basis=basis@U
            rho=1.;r=0.*r;scale=1.
        self.critical=critical
        self.rho=rho
        self.G=R
        self.r=r
        if scale is None:scale=max(2.e-9,min(1.e-5,.01*rho))
        self.scale=scale
        self.R=R*rho*rho/scale
        self.v=r*rho/scale
        val,U=np.linalg.eigh(basis.T@self.R@basis)
        self.V=basis@U;self.val=val
        self.pos=val.clip(0.)
        self.neg=-val[val<0.]
        self.k=len(self.neg)
        self.h=self.V.T@self.v
        good=b<=rho*(1.+1.e-10)*np.linalg.norm(A,axis=1)
        self.ix=np.flatnonzero(good)
        self.A=A[good]@self.V
        self.b=np.maximum(b[good],0.)/rho
        self.d=len(self.h)
        self.E=np.eye(self.d)[:self.k]
        self.allA=np.vstack((self.A,self.E,-self.E))
        self.count=0;self.rejected=0;self.badgap=0


    def value(self,z):return (self.h+.5*self.val*z)@z
    def candidate(self,z,origin):
        err=max(float(np.max(self.A@z-self.b,initial=-1.)),norm(z)-1.)
        if err>2.e-8:return
        f=self.value(z)
        if f<self.best[0]:self.best=(f,z,origin)
    def box(self,l,u):
        if np.linalg.norm(np.maximum(np.maximum(l,-u),0.))>1.+1.e-10:return None
        v=self.h.copy();v[:self.k]-=.5*self.neg*(l+u)
        c=.5*self.neg@(l*u)
        res=program(self.pos,v,self.allA,np.r_[self.b,u,-l])
        self.count+=1
        if res is None:
            self.rejected+=1
            return None
        z,lb,mu,nu,ss,err=res
        self.candidate(z,'box')
        energy=self.value(z)
        # A multiplier of the trust ball can turn the original Hessian
        # positive semidefinite, giving a tighter support on some boxes.
        v0=max(nu,float(-self.val[0]),0.)
        residue=(self.val+v0)*z+self.h+self.allA.T@mu
        low2=-.5*((self.val+v0)*z)@z-.5*v0-np.r_[self.b,u,-l]@mu-norm(residue)
        lo=max(lb+c,low2)
        if lo>energy+1.e-7:self.badgap+=1
        return lo,self.count,l,u,z
    def dc(self,z,iters=18):
        """Minimize a sequence of convex majorants."""
        res=None
        for it in range(iters):
            h=self.h.copy();h[:self.k]-=self.neg*z[:self.k]
            sol=program(self.pos,h,self.A,self.b)
            self.count+=1
            if sol is None:break
            y,lb,mu,nu,ss,err=sol
            self.candidate(y,'DC')
            step=norm(y-z)
            z=y;res=sol
            if step<1.e-9:break
        return res
    def optimize(self,budget=150,tol=1.e-5):
        self.best=(0.,np.zeros(self.d),'origin')
        # Find the range of each negative coordinate on the tangent cone.
        T=self.A[self.b<2.e-12/self.rho]
        u=np.array([min(1.,norm(project(e,T)[0])+1.e-9)for e in self.E])
        l=-np.array([min(1.,norm(project(-e,T)[0])+1.e-9)for e in self.E])
        p=self.box(l,u)
        if p is None:raise ArithmeticError('root problem')
        Q=[p]
        ub=p[0];pruned=np.inf
        self.dc(p[-1],16)
        if self.k:
            for v in np.vstack((self.E,-self.E)):self.dc(v,8)

        while Q and self.count<budget and self.k:
            if self.best[0]-Q[0][0]<tol:break
            lb,_,l,u,z=heapq.heappop(Q)
            gap=(u-z[:self.k])*(z[:self.k]-l)*self.neg
            j=np.argmax(gap)
            if gap[j]<1.e-12:j=np.argmax((u-l)**2*self.neg)
            pivot=np.clip(z[j],l[j]+.24*(u[j]-l[j]),l[j]+.76*(u[j]-l[j]))
            for mode in (0,1):
                low=l.copy();top=u.copy()
                if mode:low[j]=pivot
                else:top[j]=pivot
                trial=self.box(low,top)
                if trial is None:continue
                if trial[0]<self.best[0]-tol:heapq.heappush(Q,trial)
                else:pruned=min(pruned,trial[0])
        last=self.dc(self.best[1],48)
        score,z,origin=self.best
        lower=min(score,pruned,Q[0][0] if Q else np.inf)
        a=self.V@z*self.rho
        value=(self.r+.5*a@self.G)@a
        info=dict(critical=self.critical,dimension=self.d,k=self.k,rad=self.rho,value=float(value),
                spectral=float(score*self.scale),lower_estimate=float(lower*self.scale),root_bound=float(ub*self.scale),
                search_gap=float((score-lower)*self.scale),calls=self.count,invalid=self.rejected,inconsistent=self.badgap,
                norm=norm(a),linear=float(self.r@a),quadratic=float(a@self.G@a),source=origin,
                dn=a.tolist(),max_violation=float(np.max(self.A@z-self.b,initial=0.)*self.rho))
        if last is not None:
            zz,ll,mu,nu,ss,err=last
            v=self.rho*(self.V@zz)
            grad=self.h+self.val*zz+self.A.T@mu+nu*zz
            ix=np.flatnonzero(mu>2.e-8)
            info.update(last_obj=float(self.value(zz)*self.scale),stationarity=norm(grad)*self.scale/self.rho,
                comp=float(np.max(abs((self.A@zz-self.b)*mu),initial=0.)*self.scale),
                ball_comp=float(abs(nu*(1.-norm(zz)))*self.scale),ball_price=float(nu*self.scale/self.rho),
                active=self.ix[ix].tolist(),dual=(mu[ix]*self.scale/self.rho).tolist(),
                last_distance=norm(zz-z)*self.rho,dc_status=ss)
        return a,info


def run(name,tag,budget='210'):
    p=load_anchor(name)
    n=p['x'][26:];R=p['R'];r=p['r']
    A,b=facets(n)
    V=np.linalg.eigh(R)[1][:,:4]
    t0=time.monotonic()
    result={}
    for rho in (0.,2.e-6,2.e-5,1.e-4,.0005,.002,.008,.025,.060,.145):
        critical=(rho==0.)
        m=Trust(R,r,A,b,rho,critical)
        a,q=m.optimize(int(budget)*(4 if critical else 1),2.e-7 if critical else 5.e-7)
        q['hull_max_violation']=float(max(A@a-b))
        q['neutral_error']=float(r@a) if critical else None
        q['geometry_inf']=float(np.max(abs(p['Z']@a)))
        q['minimum_mu']=float(min(p['mu']+p['L']@a))
        q['negative_coordinates']=(a@V).tolist()
        q['positive_correction_norm']=norm(a-V@(a@V))
        print('case',rho,q['value'],q['norm'],q['hull_max_violation'],q['geometry_inf'],q['search_gap'],q['calls'],q['invalid'],q.get('stationarity'),time.monotonic()-t0,flush=True)
        result[str(rho)]=q
        save('runs/'+tag+'_trust.json',result)

if __name__=='__main__'and sys.argv[1]=='run':run(*sys.argv[2:])

