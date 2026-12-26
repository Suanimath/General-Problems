"""Synthetic convex checks only. No optical back end required."""
from field_profile import *
from argparse import ArgumentParser
from scipy.optimize import minimize
from base_dg import save
from gpu_runtime import digest
from pathlib import Path
from collections import Counter

class Count:
    def __init__(self):self.c=Counter()
    def algebra(self,label,count):self.c[label]+=count

def run():
    rng=np.random.default_rng(290251)
    rows=[]
    ctr=Count()
    for i in range(96):
        d=i%8+2
        C=np.column_stack([np.eye(d),-np.eye(d)])
        v=-rng.uniform(.1,.9,size=2*d)
        h=rng.uniform(.05,.5,size=7)
        h[1]=0.
        if i%2==0:h[0]=-.01
        B=rng.normal(size=(len(h),d))
        mu=.2;rho=1.
        U=rng.normal(size=(4,6,d+1))/4
        if i%3==0:U[2]=U[1]
        A=relative(U.transpose(0,2,1)@U)
        r=simplex(A,C,v,B,h,mu,rho,ctr)
        p=r['step']
        def change(p):
            y=np.r_[1.,p]
            return A@y@y
        def upper(p):
            return max(change(p))+mu**2*(p@p)+penalty(h+B@p,rho)
        # Epigraph solve with independent scalar slack and all nonlinear
        # quadratic inequalities. The slack is free to attain zero.
        def loss(x):return x[-1]+mu**2*np.dot(x[:d],x[:d])+rho**2*x[d]**2
        def grad(x):return np.r_[2*mu**2*x[:d],2*rho**2*x[d],1.]
        def slack(x):
            p=x[:d]
            return np.r_[x[-1]-change(p),C.T@p-v,h+B@p+x[d]]
        def jac(x):
            out=np.zeros((4+len(v)+len(h),d+2))
            out[:4,:d]=-2*(A@np.r_[1.,x[:d]])[:,1:]
            out[:4,-1]=1.
            out[4:4+len(v),:d]=C.T
            out[-len(h):,:d]=B
            out[-len(h):,d]=1.
            return out
        opt=minimize(loss,np.r_[np.zeros(d),.05,0.],method='SLSQP',jac=grad,
            constraints=[dict(type='ineq',fun=slack,jac=jac)],options={'ftol':1.e-12,'maxiter':400})
        gap=upper(p)-opt.fun
        require(opt.success and np.min(slack(opt.x))>-1.e-8,'reference solve')
        require(abs(sum(r['mixture'])-1)<1.e-12 and np.min(r['mixture'])>=0,'simplex')
        require(np.min(C.T@p-v)>-1.e-8 and r['dual']<=opt.fun+1.e-8 and
                gap>=-1.e-8 and abs(upper(p)-r['upper'])<1.e-11,'duality')
        rows.append(dict(case=i,d=d,lower=r['dual'],upper=r['upper'],reference=opt.fun,
                         primal_gap=gap,weights=r['mixture'],solves=r['qp']))
    return dict(tests=rows,qp=ctr.c['field_qp'],synthetic=True,source=digest(__file__),
        model=digest(Path(__file__).with_name('field_profile.py')))

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    rec=run()
    seq=rec['tests']
    print('qp',rec['qp'],'cases',len(seq),'gap',np.percentile([z['primal_gap']for z in seq],[0,50,90,100]))
    save(args.out/'qp.json',rec)
