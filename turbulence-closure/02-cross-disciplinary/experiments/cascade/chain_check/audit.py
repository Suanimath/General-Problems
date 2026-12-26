"""Recompute the development summary without importing the fitted model.

Read exactly the two permitted sufficient-statistics files. Compute all
visible-only estimates before opening target.npz. Outputs stay local.
"""
from __future__ import annotations
from dataclasses import dataclass
import csv
from hashlib import sha256
from math import ceil, fsum, acosh, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import brentq
from scipy.special import kv

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"development"
EXPECTED = {
    "visible": "d7ac58dfa7fbb631c5002ef8f1953788b9caf70c4fe175f63e1c64639fef22d0",
    "target": "370a55563c9d58e35dd8357e1f5fcb0a18585b5e07a59e525ed43ae154587a4f",
}
NU = {"kf": .001, "case1": .00005}
F, ALPHA = 16, .1
SIZES = (32, 64, 128)


def archive(name):
    f = SOURCE/f"{name}.npz"
    if sha256(f.read_bytes()).hexdigest() != EXPECTED[name]:
        raise ValueError(f"Not the development {name} archive at 41b4bdb")
    return np.load(f, allow_pickle=False)


def write_csv(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def qgrid(K):
    i = np.arange(K)
    q = i[:, None]**2+i[None, :]**2
    q[0, 0] = 1  # unused, ensures a finite reciprocal for the excluded origin
    return q


def windowed(a):
    return {"all": (a[0]+a[1])*.5, "early":a[0], "late":a[1]}


def calibrate(power, action):
    K = len(power)
    assert np.isfinite(power).all() and np.min(power) >= 0 and power[0,0] == 0
    assert np.all(np.triu(power, 1) == 0) and abs(fsum(action)) < 1.e-10
    # Sum from the exterior towards each face instead of using an inner cumsum.
    num, den = [], []
    U = np.zeros(K)
    for j in range(1, K):
        U[j] = fsum(power[j])/j
    for j in range(1, K-1):
        s = (16*(j+.5)/K-8)/5
        if 0 < s < 1:
            test = sin(pi*s)**2
            num.append(test*fsum(action[j+1:]))
            den.append(test*2*(U[j]-U[j+1])/(1/j**2-1/(j+1)**2))
    D = fsum(num)/fsum(den)
    assert D > 0 and fsum(den)>0
    # Average q/j^2 by direct summation.
    support = range(3*K//4, K)
    m = [power[a,b] for a in support for b in range(a+1)]
    ratios = [(a*a+b*b)/(a*a) for a in support for b in range(a+1)]
    c = fsum(x*y for x,y in zip(m,ratios))/fsum(m)
    c_harmonic = fsum(m)/fsum(x/y for x,y in zip(m,ratios))
    # Explicit orbit average across a single positive normal. Degeneracies
    # a=b and b=0 have four representatives instead of eight.
    kick = np.zeros(K)
    for a in range(1,K):
        for b in range(a+1):
            orbit = {(sx*x,sy*y) for x,y in ((a,b),(b,a))
                     for sx in (-1,1) for sy in (-1,1)}
            for x,y in sorted(orbit):
                if x > 0:
                    v = (sqrt(c-1.)*x-y)/(x*x+y*y)
                    kick[x] += v*v*power[a,b]/len(orbit)
    weights = np.zeros(K)
    for r in range(1, K//4+1):
        weights[K-r] = fsum(kick[r:])
    weights /= fsum(weights)
    return D, c, c_harmonic, weights


@dataclass(frozen=True)
class Impedance:
    y: float
    theta: float
    velocity: np.ndarray  # u_h/u_j on the supported observable layers
    terminal: int


def network(K, D, c, nu, *, scale=52., drag=ALPHA):
    """Solve all u_j, with fixed u_{3K/4}=1 and grounded terminal+1.

    Recover both port fluxes independently by summing all positive shunts.
    No admittance recursion or energy telescope is used in the solution.
    """
    edge = 3*K//4
    last = K+ceil(scale/acosh(1+nu*c/(2*D)))
    axis = np.arange(edge, last+2, dtype=float)
    cond = -2*D/np.diff(1/axis**2)
    js = axis[1:-1]
    load = (drag+nu*c*js**2)*js
    bands = np.zeros((2,len(js)))
    bands[0] = cond[:-1]+load+cond[1:]
    bands[1,:-1] = -cond[1:-1]
    right = np.zeros(len(js))
    right[0] = cond[0]
    u = np.r_[1., solveh_banded(bands, right, lower=True)]
    assert (np.diff(u)<0).all() and u[-1] > 0
    # All quantities below are normalized on the last retained layer h.
    h = K-1
    uh = u[h-edge]
    drains = u[K-edge:]*load[K-edge-1:]/uh
    shunt_j = np.arange(K,last+1)
    leak = u[-1]*cond[-1]/uh
    Y = drains.sum()+leak
    Y_E = np.sum(drains/(c*shunt_j**2))+leak/(c*(last+1)**2)
    v = np.zeros(K)
    v[edge:] = uh/u[:K-edge]
    return Impedance(Y, Y_E/Y, v, last)


def shape(power, weights, c, nu, D):
    K = len(power)
    net = network(K, D, c, nu)
    base = net.y*net.velocity*weights/np.maximum(np.arange(K),1)
    b = fsum(np.sum(power,axis=1)*base)
    return net, base, b


def distributed(power, weights, c, nu, D):
    net, base, b = shape(power, weights, c, nu, D)
    return b*(1-F*net.theta)


def return_gain(power, base, theta):
    K = len(base)
    low = np.zeros(K)
    low[1:K//2+1] = 1
    masses = np.array([power.sum(axis=1), (power/qgrid(K)).sum(axis=1)])
    matrix = masses@np.stack([base, -low], axis=1)
    lam, gain = np.linalg.solve(matrix, matrix[0,0]*np.array([1., theta]))
    assert lam >= 1 and 0 <= gain <= ALPHA/2
    return lam*base-gain*low, lam, gain


def fit(power, action, nu):
    K = len(power)
    D, c, harmonic, weights = calibrate(power, action)
    net, base, b = shape(power, weights, c, nu, D)
    paired, lam, gain = return_gain(power, base, net.theta)
    wider = network(K,D,c,nu,scale=74.)
    assert abs(wider.y/net.y-1)<5.e-12 and abs(wider.theta/net.theta-1)<5.e-12
    assert abs(net.theta-(1/(K-1)**2-2*D/net.y)/c)<5.e-14
    np.testing.assert_allclose((power.T@paired).sum(), b, rtol=1.e-13)
    np.testing.assert_allclose(((power/qgrid(K)).T@paired).sum(), b*net.theta,
                               atol=1.e-15, rtol=3.e-13)
    # Independent derivative expression K'_{rho} = -(K_{rho+1}+K_{rho-1})/2.
    r = sqrt(1+ALPHA/D)
    z = sqrt(c*nu/D)
    half = K-.5
    k = z*half
    A = D*(1+.5*k*(kv(r-1,k)+kv(r+1,k))/kv(r,k))
    js = np.arange(1,K)
    limit = np.r_[0., weights[1:]*A*half*kv(r,k)/kv(r,z*js)]
    # Compare the common c approximation to the exact mean square-band energy.
    x = js >= 3*K//4
    mj = power.sum(axis=1)[1:]
    e_exact = (power/qgrid(K)).sum(axis=1)[1:]
    e_bias = (mj[x]/(c*js[x]**2)).sum()/e_exact[x].sum()-1
    # Component-wise upper bound on the denominator condition number before
    # cancellation of terms sharing an identical U_j.
    u = mj/js
    s = (16*(js[:-1]+.5)/K-8)/5
    factors = ((s>0)&(s<1))*np.sin(np.pi*s)**2/np.diff(-1./js**2)
    condition = (factors@(u[:-1]+u[1:]))/(factors@(-np.diff(u)))
    meta = dict(D=D, c=c, harmonic=harmonic, Y=net.y, theta_K2=net.theta*K**2,
                terminal=net.terminal, scale=lam, gain=gain, paired_Z=b,
                sharp_Z=net.y*power[-1].sum()/(K-1), energy_proxy_bias=e_bias,
                denominator_condition_bound=condition)
    return meta, dict(paired=paired, outward=base, limit=limit), weights


def assess(pred, target):
    q = qgrid(len(pred))
    z = target.sum()
    e = (target/q).sum()
    shape_z = np.linalg.norm(np.sum(pred-target,axis=1))/np.linalg.norm(target.sum(axis=1))
    shape_e = np.linalg.norm(np.sum((pred-target)/q,axis=1))/np.linalg.norm((target/q).sum(axis=1))
    return dict(true_Z=z, true_E=e, pred_Z=pred.sum(), pred_E=(pred/q).sum(),
                bias_Z=pred.sum()/z-1, bias_E=(pred/q).sum()/e-1,
                shape_Z=shape_z, shape_E=shape_e)


def budget(power, target, nu, meta, weights):
    K = len(power)
    q = qgrid(K)
    B = -np.sum((1-F/q)*(ALPHA+nu*q)*power)
    z, e = target.sum(), (target/q).sum()
    truth = z-F*e
    theta = meta["theta_K2"]/K**2
    ratio_bias = (1-F*e/z)/(1-F*theta)-1
    # Independent sensitivity calculations, diagnostic use only.
    def identify(target_flux):
        def f(D):
            return distributed(power,weights,meta["c"],nu,D)-target_flux
        return brentq(f, .005, .65, xtol=1.e-13)
    ds, do = identify(B), identify(truth)
    return dict(Bstat=B, target_ZfE=truth, residual=B-truth,
                Bstat_bias=B/truth-1., theta_truth_K2=e/z*K**2,
                stat_scaled_Z_bias=B/z/(1-F*theta)-1.,
                stat_scaled_E_bias=B/e*theta/(1-F*theta)-1.,
                target_scaled_Z_bias=ratio_bias,
                target_scaled_E_bias=(1+ratio_bias)*theta*z/e-1.,
                switched_D_stat=ds, switched_D_target=do)


def run():
    params, summary, balances = [], [], []
    fitted = {}
    with archive("visible") as visible:
        for src,nu in NU.items():
            for n in SIZES:
                name = f"{src}_{n}_"
                powers = windowed(visible[name+"power"])
                actions = windowed(visible[name+"action"])
                for key,p in powers.items():
                    meta, models, w = fit(p, actions[key], nu)
                    params.append(dict(src=src, n=n, calibration=key, **meta))
                    fitted[src,n,key] = (meta, models, w, p, actions[key])
    # No target arrays are open until every fit is complete.
    nested = []
    with archive("target") as target:
        for src,nu in NU.items():
            for n in SIZES:
                name = f"{src}_{n}_"
                leakage = windowed(target[name+"missing"])
                jh = windowed(target[name+"jh"])
                for key,other in [("early","late"), ("late","early"), ("all","all")]:
                    meta, models, w, p, act = fitted[src,n,key]
                    actual = leakage[key]
                    if n < max(SIZES):
                        high = windowed(target[f"{src}_{2*n}_missing"])[key]
                        _, _, _, hp, ha = fitted[src,2*n,key]
                        K = n//2
                        e0 = abs(p-hp[:K,:K]).max()
                        e1 = abs((act-actual.sum(axis=1))-(ha-high.sum(axis=1))[:K]).max()
                        assert e0 == 0 and e1 < 1.e-13
                        nested.append(e1)
                    balances.append(dict(src=src,n=n,window=key,
                                         **budget(p,actual,nu,meta,w)))
                    test = fitted[src,n,other][3]
                    # Same regression benchmark as the source, with explicit oracle label.
                    den = p.sum(axis=1)
                    num = actual.sum(axis=1)
                    oracle = np.maximum(-.05, np.divide(num,den,out=np.zeros_like(num),where=den>0))
                    pred = {method: test*diag[:,None] for method,diag in models.items()}
                    pred.update(flux=test*oracle[:,None], jh=jh[other],
                                jh163=(2/1.63)**1.5*jh[other])
                    for method,a in pred.items():
                        summary.append(dict(src=src,n=n,calibration=key,scoring=other,
                                            model=method,**assess(a,leakage[other])))
    print(f"{len(params)} fits, {len(summary)} comparisons, nested error {max(nested):.4g}")
    write_csv("parameters.csv",params)
    write_csv("comparisons.csv",summary)
    write_csv("budgets.csv",balances)
    for s in summary:
        if s["model"] == "paired":
            print(s["src"],s["n"],s["calibration"],
                  f"{s['bias_Z']:+.4%} {s['bias_E']:+.4%} {s['shape_Z']:.4%}")
    return params, summary, balances


if __name__=="__main__":
    run()
