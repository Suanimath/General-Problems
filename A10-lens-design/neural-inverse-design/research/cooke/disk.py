"""C06. An eight-node rule for fifth-order centered aberrations on the uniform disk."""
from math import comb
import numpy as np
from time import perf_counter
from flint import fmpq as Q,arb as A,ctx
from cubic_bound import equations,lower,upper,basis,approx,moment,must
from common import Guard,BASE,save,read

def disk(i,j):
    if j%2:return Q(0)
    k=j//2
    return Q(comb(2*k,k),4**k*(i+k+1))
def asfloat(q):
    return float(q.numerator)/float(q.denominator)
def extend():
    x=[A(a) for a in approx()]
    x[7:]=[v/18 for v in x[7:]]
    for step in range(1,13):
        def mu(i,j):return (moment(i,j)*(12-step)/18+disk(i,j)*step)/12
        for _ in range(7):
            F,H=equations(x,mu)
            d=H.solve(F)
            x=[(a-d[i,0]).mid() for i,a in enumerate(x)]
    return [a.str(65,radius=False) for a in x]

def nodes(orbits):
    out=[]
    for s,t,p in orbits:
        x=np.sqrt(s-t);y=np.sqrt(t)
        if t==0:out.append((x,0.,p))
        else:out.extend([(x,y,p/2),(x,-y,p/2)])
    return np.array(out)

def product(nr=3,na=3):
    x,w=np.polynomial.legendre.leggauss(nr)
    theta=(np.arange(na)+.5)*np.pi/na
    return np.array([(r*np.sin(a),r*np.cos(a),q/na)
                     for r,q in zip(np.sqrt((x+1)/2),w/2) for a in theta])

def quad_form(mu):
    """For [A,B] coefficients of (x A, y A+B), remove the y centroid."""
    def mat(a,b):
        return np.array([[mu(i+k+a,j+l+b) for i,j in basis] for k,l in basis])
    means=np.array([mu(i,j+1) for i,j in basis]+[mu(i,j) for i,j in basis])
    return np.block([[mat(1,0),mat(0,1)],[mat(0,1),mat(0,0)]])-np.outer(means,means)
def compare(grid,mu):
    x,y,p=grid.T
    s=x*x+y*y
    exact=lambda i,j:asfloat(mu(i,j)/mu(0,0))
    pn=p/p.sum()
    err=max(abs(pn@(s**i*y**j)-exact(i,j)) for i in range(6) for j in range(6-i))
    v=np.array([s**i*y**j for i,j in basis]).T
    xx=np.column_stack([x[:,None]*v,np.zeros_like(v)])
    yy=np.column_stack([y[:,None]*v,v])
    yy-=pn@yy
    var=xx.T@(pn[:,None]*xx)+yy.T@(pn[:,None]*yy)
    norm=np.linalg.norm(var-quad_form(exact),ord=2)
    return dict(rays=len(p),max_moment_err=err,covariance_op_norm_err=norm)
def main():
    ctx.prec=288
    folder=BASE/'data/C06'
    guard=Guard(folder)
    t=perf_counter()
    lo=lower(disk);hi=upper(extend(),mu=disk)
    ours=nodes(hi['orbits'])
    ref=product()
    discrete=nodes(read(BASE/'data/C05/minimum.json')['upper']['orbits'])
    checks=dict(disk8=compare(ours,disk),disk9=compare(ref,disk),benchmark8=compare(discrete,moment))
    print(lo['Schur'],hi['ratio'],checks)
    must(lo['Schur']['rational']=='-2/15','uniform disk obstruction')
    must(max(v['covariance_op_norm_err'] for v in checks.values())<1.e-13,'covariance')
    save(folder/'uniform.json',dict(lower=lo,upper=hi,xyw=ours,reference=ref,checks=checks,seconds=perf_counter()-t))
    guard.tick(1,1,True)
if __name__=='__main__':main()
