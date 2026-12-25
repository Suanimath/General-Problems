"""C17. A constrained physical design on the 412 near-optimal level set.

Local dual upper bound for the linearized problem and a nonlinear correction.
Units for inequalities: RMS improvement in percent, flux and distortion in
parts per 10,000, track length in tenths of a millimetre.
"""
import numpy as np
from scipy.optimize import minimize
from time import perf_counter
from flint import arb as A,ctx
from common import BASE,Guard,read,save
from shape import Profile,minimum,lin,Spec,make,check,product,separate,joint
from intervals import RealMerit,grad
from model import Model
from audit import fd

folder=BASE/'data/C17'
FRACTION=.001
BUDGET=.999   # use at most 99.9 percent of the declared tolerance
RADIUS=np.array([10.45,5.80,7.25])

def hessian(x):
    ctx.prec=224
    jet=RealMerit(branch_check=True)([A(str(v)) for v in x])
    return np.array([[float(z) for z in row] for row in jet.hess().tolist()])

def solve_ineq(fun,q,tol=2.e-11):
    e=np.zeros(len(q));e[-1]=-1
    return minimize(lambda z:-z[-1],q,jac=lambda z:e,method='SLSQP',
             constraints=[dict(type='ineq',fun=lambda z:fun(z)[0],jac=lambda z:fun(z)[1])],
             options=dict(ftol=tol,maxiter=120))

def local(B,C):
    # be explicit about feasibility and duality; these are floating-point diagnostics
    def con(z):
        q=z[:-1]
        values=np.r_[B@q-z[-1],C@q,1-q@q]
        jac=np.block([[B,-np.ones((len(B),1))],[C,np.zeros((len(C),1))],
                      [-2*q[None,:],np.zeros((1,1))]])
        return values,jac
    a=solve_ineq(con,np.zeros(B.shape[1]+1),1.e-13)
    q=a.x[:-1]
    m=len(B)
    la=np.maximum(0.,a.multipliers[:m])
    la/=la.sum()
    nu=np.maximum(0.,a.multipliers[m:-1])
    upper=np.linalg.norm(B.T@la+C.T@nu)
    floor=min(B@q)
    violation=min(min(C@q),1-q@q,0.)
    if violation<-1.e-8 or abs(upper-floor)>1.e-6:
        raise RuntimeError(f'bad primal or dual {a.message}, gap={upper-floor}, feasibility={violation}')
    return dict(direction=q,primal=floor,dual=upper,duality_gap=upper-floor,
                violation=violation,weights_R=la,weights_C=nu,B=B,C=C,success=a.success)

def track(p):
    meta=lin(p.x,p.params,p.waves[1].n,0.,np.zeros((1,2)),False)[1]
    return meta[2,0]+sum(p.spec.t),meta[2,1:]

def distortion(v,h,spec=Spec()):return v[1:,2]/(spec.f*np.tan(h[1:]))-1

class Design:
    def __init__(self,x,H,fields,rule,protected=True,spec=Spec(),delta=FRACTION,flow=True):
        self.x=x
        self.m=Model(spec)
        self.J=self.m.phi(x)
        self.opt=make(f=spec.f,fn=spec.fn,field=spec.field,g1=spec.g1,g2=spec.g2,g3=spec.g3,t=spec.t)
        self.T=np.linalg.inv(np.linalg.cholesky(H).T)*np.sqrt(2*delta*self.J)
        self.delta=delta
        self.protected=protected
        self.spec=spec
        self.fields=fields
        self.h=np.deg2rad(spec.field*fields)
        self.rule=rule
        self.flow=flow
        self.last=None
        self.calls=0
        p=Profile(x,spec,self.opt)
        self.v,g=p.sweep(fields,rule,True,flow)
        self.length,dL=track(p)
        self.dist=distortion(self.v,self.h,spec)
        self.peak=max(abs(self.dist))
        self.B,self.C=self.lin_rows(g,dL)
        self.cache=np.zeros(0)

    def lin_rows(self,g,dL):
        B=-100*g[:,0]@self.T/self.v[:,0,None]
        C=1.e4*g[:,1]@self.T/self.v[:,1,None]
        if self.protected:
            k=int(np.argmax(abs(self.dist)))
            d=-np.sign(self.dist[k])*1.e4*g[k+1,2]@self.T/(self.spec.f*np.tan(self.h[k+1]))
            C=np.vstack([C,d,-10*dL@self.T])
        return B,C

    def constraints(self,z):
        if np.array_equal(self.cache,z):return self.last
        self.calls+=1
        q=z[:5];x=self.x+self.T@q
        p=Profile(x,self.spec,self.opt)
        y,dy=p.sweep(self.fields,self.rule,True,self.flow)
        d=dy@self.T
        # safeguards make the finite solve strictly interior to each safety boundary
        R=100*(1-y[:,0]/self.v[:,0])-z[-1]
        F=1.e4*(y[:,1]/self.v[:,1]-1)-.20
        scal=self.J*self.delta
        v=np.r_[R,F,BUDGET-(self.m.phi(x)-self.J)/scal]
        D=np.vstack([-100*d[:,0]/self.v[:,0,None],1.e4*d[:,1]/self.v[:,1,None],
                     -(grad(self.m,x)@self.T)/scal])
        if self.protected:
            L,dL=track(p)
            zeta=distortion(y,self.h,self.spec)
            gdist=1.e4*d[1:,2]/(self.spec.f*np.tan(self.h[1:,None]))
            v=np.r_[v,1.e4*(self.peak-zeta)-.02,1.e4*(self.peak+zeta)-.02,
                      10*(self.length-L)-.01]
            D=np.vstack((D,-gdist,gdist,-10*dL@self.T))
        self.cache=z.copy()
        self.last=(v,np.c_[D,np.r_[-np.ones(len(R)),np.zeros(len(v)-len(R))]])
        return self.last
    def solve(self):
        primal=local(self.B,self.C)
        z=np.r_[primal['direction'],primal['primal']*.8]
        u=solve_ineq(self.constraints,z,1.e-9)
        slack=self.constraints(u.x)[0]
        if min(slack)<-1.e-6:raise RuntimeError(f'infeasible {min(slack)} {u.message}')
        return dict(local=primal,q=u.x[:5],predicted=primal['primal'],floor=u.x[-1],
                    x=self.x+self.T@u.x[:5],slack=slack,success=u.success,reason=u.message,
                    calls=self.calls,iterations=u.nit,J_initial=self.J,J_final=self.m.phi(self.x+self.T@u.x[:5]),
                    fields=self.fields,T=self.T,ray_count=len(self.rule))

def main():
    check()
    x=minimum()
    guard=Guard(folder)
    H=hessian(x)
    m=Model()
    diff=fd(lambda z:grad(m,z),x,1.e-7)
    save(folder/'hessian.json',dict(matrix=H,at=x,eigen=np.linalg.eigvalsh(H),
        comparison=np.linalg.norm(diff-H)/np.linalg.norm(H)))
    cases=[('light',joint(5),True),('joint',joint(7),True),('high',joint(9),True),
           ('protected',separate(9,16,16),True),('flux',separate(9,16,16),False)]
    for i,(name,g,protect) in enumerate(cases):
        t=perf_counter()
        s=Design(x,H,np.linspace(0.,1.,33),g,protect)
        result=s.solve()
        result['seconds']=perf_counter()-t
        save(folder/f'{name}.json',result)
        print(name,result['success'],result['calls'],result['J_final'],result['predicted'],
                 result['local']['duality_gap'],result['floor'],round(result['seconds'],3),flush=True)
        guard.tick(i+1,len(cases),True)
if __name__=='__main__':main()
