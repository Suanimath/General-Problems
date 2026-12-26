"""Independent finite tridiagonal solution for the eliminated layers and their storage."""

import math
from scipy.linalg import solveh_banded
import numpy as np

from protocol40 import c, rows, check


def solve(start, stop, D, c2, nu):
    """Dirichlet unit inlet at start-1, insulated end at stop, loads at start..stop."""
    n = np.arange(start,stop+1,dtype=float)
    g = D*(n-1.)**2*n**2/(n-.5)
    diss = n*(.1+nu*c2*n*n)
    H = np.stack((diss+g+np.r_[g[1:],0.],-np.r_[g[1:],0.]))
    drive = np.zeros_like(n)
    drive[0] = g[0]
    v = solveh_banded(H,drive,lower=True)
    # B = diag(n/2) is dH/ds. No derivative of the continued fraction is used.
    b = n*v/2.
    w = solveh_banded(H,b,lower=True)
    flux = diss*v
    y = flux.sum()
    theta = (flux/(c2*n*n)).sum()/y
    return v, np.array([y,v@b,b@w,theta])


def admittance(K, D, c2, nu):
    """Check truncation by doubling the exterior length and estimating the tail."""
    previous = None
    for i in range(12):
        stop = K*2**(i+1)
        v, sol = solve(K,stop,D,c2,nu)
        if (previous is not None and np.allclose(previous,sol,rtol=1.e-11,atol=0.)
                and abs(v[-1])<1.e-11):
            check(np.all(np.isfinite(sol)) and np.all(sol>0), "passivity")
            return sol,stop
        previous = sol
    raise ValueError("no converged exterior")


def rebuild(p, action, nu):
    """Recover profiles using independent angular histograms and a driven linear system."""
    K = len(p)
    j = np.arange(1,K-1)
    cut = (j+.5)/K
    active = (cut>.5)&(cut<13./16)
    psi = np.sin((cut[active]-.5)*np.pi*3.2)**2
    u = p.sum(axis=1)[1:]/np.arange(1,K)
    unscaled = -np.diff(u)*(j*(j+1))**2/(j+.5)
    D = -(np.cumsum(action)[j[active]]@psi)/(unscaled[active]@psi)
    a,b = np.indices((K,K))
    high = a>=3*K//4
    c2 = 1.+np.average((b[high]/a[high])**2,weights=p[high])
    (Y,C,M,theta),end = admittance(K,D,c2,nu)
    q = a*a+b*b
    iq = np.divide(1.,q,out=np.zeros_like(p),where=q>0.)
    hist = np.zeros(K)
    for i,s in ((a,b),(b,a)):
        part = (p*iq*iq)*(s*s+(c2-1.)*i*i)
        hist += np.bincount(i.ravel(),weights=part.ravel(),minlength=K)
    dist = hist[::-1].cumsum()[::-1][1:K//4+1]
    dist /= dist.sum()
    lower = 3*K//4
    v,_ = solve(lower,end,D,c2,nu)
    v = v[:K-lower]
    d = np.zeros(K)
    d[lower:] = Y*dist[::-1]*v[-1]/v/np.arange(lower,K)
    m = p.sum(axis=1)
    e = (p*iq).sum(axis=1)
    low = (np.arange(K)>0)&(np.arange(K)<=K//2)
    # Solve the two constraints directly to obtain the paired profile.
    W = np.column_stack((d,-low.astype(float)))
    loss = m@d
    factor = np.linalg.solve(np.stack((m,e))@W, np.array([loss,theta*loss]))
    paired = W@factor
    avg = m/(8*np.maximum(1,np.arange(K)))
    cap = 2*C/Y*d
    check(Y>0 and C>0 and M>0 and (cap[lower:]>0).all() and min(paired)>=-.05
          and (avg[cap>0]>0).all() and not np.any(cap[:lower]), "domain of response")
    return dict(Y=Y,C=C,M=M,D=D,c=c2,theta=theta,stop=end),d,paired,avg,cap


def response(p, avg, cap, interval):
    """Independent storage law and positive mode-clock weights on the half-plane."""
    k = len(cap)
    j = np.minimum(np.arange(2*k),2*k-np.arange(2*k))
    u = np.arange(k+1)
    shell = np.maximum(j[:,None],u[None,:])
    q = np.add.outer(j*j,u*u)
    keep = (shell>0)&(shell<k)
    rate = (1.+(q*(interval/(p["cap"]*p["k"]))**2)**8)**(-1./16.)
    mu = np.zeros_like(rate)
    mu[keep] = cap[shell[keep]]*p["magnitude"]
    eps = np.ones_like(rate)
    eps[mu>0.] = avg[shell[mu>0.]]*p["fraction"]
    if p["mode"]=="remainder":
        mu = np.maximum(0.,rate*(1.+mu)-1.)
    elif p["mode"] in ("mass","merged"):
        # Express both as lower bounds on the inverse clock.
        rate = (rate/(1.+mu) if p["mode"]=="mass" else 1./np.maximum(1./rate,1.+mu))
        mu = np.zeros_like(rate)
    return q, shell, keep, rate, mu, eps


def solve_storage(w,rhs,mu,eps):
    """Resolve the radial and tangential vectors as orthogonal real components."""
    m = w.real*w.real+w.imag*w.imag
    d = (m+eps)**2
    speed = d/(d+mu*m*(m+2*eps))
    unit = np.divide(w,np.sqrt(m),out=np.zeros_like(w),where=m>0.)
    radial = (unit.conj()*rhs).real*unit
    flow = rhs-radial+speed*radial
    # Twice z(m), disjoint from the derivative calculation above.
    stored = m + mu*m*m/(m+eps)
    return flow, stored


def inspect_profiles(jobs):
    """Formal mode only. Rebuild both archived fits and diagnose the registered schedules."""
    cost = rows(c.ROOT/"fit/cost.csv")
    table = rows(c.ROOT/"fit/coarse.csv")
    final = {}
    with np.load(c.ROOT/"fit/moments.npz",allow_pickle=False) as z:
        for src,nu in (("kf",.001),("case1",1./20000.)):
            got,d,paired,avg,mass = rebuild(z[src+"_power"],z[src+"_action"],nu)
            [prior] = [r for r in cost if r["src"]==src]
            for key in ("c","D","theta"):
                check(math.isclose(got[key],float(prior[key]),rel_tol=2.e-10),("response",src,key))
            recorded = np.array([[float(r[name]) for r in table if r["src"]==src]
                                 for name in ("outward","paired")])
            check(np.allclose([d,paired],recorded,rtol=1.e-10,atol=1.e-12),
                  ("exterior profile differs",src))
            got.update(max_abs_layer_difference=float(np.max(np.abs([d,paired]-recorded))),
                       max_storage=float(mass.max()), min_outer_average=float(avg[mass>0].min()))
            if src=="kf":
                schedules = {}
                for name,job in jobs.items():
                    if "mode" not in (job["main"] or {}):
                        continue
                    schedules[name] = {}
                    for phase in ("early","main"):
                        q,j,keep,r,mu,eps = response(job[phase],avg,mass,c.CASE.interval)
                        bound = r[keep]*(.1+nu*q[keep]+paired[j[keep]])/(1+mu[keep])
                        check(np.isfinite(bound).all() and bound.min()>0 and np.all(eps>0)
                              and not np.any(mu[q==16]),("storage envelope",name,phase))
                        many = 1+(np.arange(mu.shape[1])[None,:]>0)
                        schedules[name][phase] = dict(floor=float(bound.min()),
                            min_clock=float(r[keep].min()),max_mu=float(mu.max()),
                            affected=int(np.sum((mu>0)*many)))
                got["schedules"] = schedules
            final[src] = got
    return final
