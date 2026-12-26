"""Deterministic, data-free tests of the sharp JH transfer, split and recursion."""

from collections import defaultdict
import csv
import math
import sys
import numpy as np
from clock import Clock
from strain import (Closure, bracket, grid, moments, project, spectrum, validate,
                    mean_split, match_enstrophy)

err = defaultdict(float)


def compare(tag, value, expected, floor=1.e-30, tol=1.e-11):
    diff = np.max(np.abs(np.asarray(value) - expected))
    scale = max(floor, np.max(np.abs(expected)))
    residual = float(diff/scale)
    if not residual <= tol:
        raise AssertionError((tag, residual, diff, scale))
    err[tag] = max(err[tag], residual)


def physical(w, model):
    """Use full complex derivatives and physical contractions, including Eq. (3)."""
    n = len(w)
    a = np.fft.irfft2(w, norm="forward")
    h = np.fft.fft2(a, norm="forward")
    k = np.rint(np.fft.fftfreq(n)*n)
    x, y = np.meshgrid(k, k)
    q = x*x+y*y
    h[(q == 0) | (np.maximum(abs(x),abs(y)) >= n/2)] = 0.
    psi = np.divide(h, q, out=h*0., where=q>0)

    def real(z):
        return np.fft.ifft2(z, norm="forward").real

    u, v = 1j*y*psi, -1j*x*psi
    sxx = real(1j*x*u)
    syy = real(1j*y*v)
    sxy = real(.5j*(x*v+y*u))
    strain2 = np.mean(2.*(sxx**2+syy**2+2.*sxy**2))
    grad2 = np.mean(real(1j*x*h)**2+real(1j*y*h)**2)
    laplacian = real(-q*h)
    lap2 = np.mean(laplacian**2)
    d = model.C*math.pi*2./n
    nu_e = d**4*math.sqrt(strain2) if model.name=="JHS" else d**6*math.sqrt(lap2)
    # Build Laplacian(nu_e*Laplacian(w)) as a second physical-space operation.
    hyper = real(-q*np.fft.fft2(nu_e*laplacian, norm="forward"))
    den = np.mean(real(psi)*laplacian)
    nu_b = -model.B*np.mean(real(psi)*hyper)/den if den else 0.
    pi = hyper + nu_b*laplacian
    transfer = np.array([np.mean(real(psi)*pi), np.mean(a*pi)])
    return (np.array([strain2, grad2, lap2]), nu_e, nu_b, transfer, project(-pi))


def triads(w):
    """Ordered convolution for -u.grad(omega), keeping signed partners."""
    n = len(w)
    k = n//2
    pairs = [(x,y) for x in range(1-k,k) for y in range(1-k,k) if x or y]
    val = {(x,y): w[y,x] if x>=0 else w[-y,-x].conjugate() for x,y in pairs}
    ans = np.zeros_like(w)
    for (x,y), a in val.items():
        for (s,t), b in val.items():
            if 0 <= x+s < k and abs(y+t) < k:
                ans[y+t,x+s] += (y*s-x*t)*a*b/(x*x+y*y)
    return ans


def transfer(w, rhs, weight=1.):
    _, _, _, iq, mult, _ = grid(len(w))
    v = (w.conj()*rhs).real*mult*weight
    return np.array([(v*iq).sum(), v.sum()])


def test_independent():
    rng = np.random.default_rng(20261227)
    for n in (10, 12, 16, 32, 64, 128):
        _, _, q, _, mult, g = grid(n)
        w = project(rng.normal(size=(n,n))) / np.sqrt(1.+q/10.)
        w[0,1] += .12j
        w[n//2-1,n//2-1] += .075-.018j
        validate(w)
        j = bracket(w)
        if n <= 16:
            compare("bracket_vs_triads", j, triads(w))
        compare("bracket_E_Z_absolute", transfer(w,j), np.zeros(2), floor=1.)
        compare("observation_round_trip", (w*g)/g, w)
        m0,m1,m2 = moments(w)
        ell = np.log(n/2)
        for B in (0., .95, 1.):
            for kind in ("JHS", "JHL"):
                model = Closure(kind, .22 if kind=="JHS" else .32, B)
                lam, gamma = model.coefficients(w)
                ext = model.rhs(w)
                m, ne, nb, f, rhs = physical(w,model)
                for i, expected in enumerate(m):
                    compare("moment_%d"%i, moments(w)[i], expected)
                compare("lambda", lam, ne)
                compare("nu_b", lam*gamma, nb, floor=lam)
                compare("RHS", ext, rhs)
                pred = lam*np.array([(1.-B)*m1, m2-B*m1**2/m0])
                for i, tag in enumerate(("E","Z")):
                    scale = lam*(m1 if i==0 else m2)
                    compare("physical_"+tag, f[i], pred[i], floor=scale)
                    compare("spectral_"+tag, -transfer(w,ext)[i], pred[i], floor=scale)
                assert pred[0] >= 0. and pred[1] >= (1.-B)*lam*m2-1.e-14
                assert not np.any(ext[mult==0])
                assert model.coefficients(0.*w)==(0.,0.)
                assert not np.any(model.rhs(0.*w))
                for amp in (1.63, 1.87, 2.):
                    v = Closure.from_A(n,kind,amp,B)
                    l = v.coefficients(w)[0]
                    fac = (2./amp)**1.5/(1.-B/ell)
                    expected = (fac*np.sqrt(m0)/(2.*(n/2)**4*np.sqrt(ell))
                                if kind=="JHS" else fac*np.sqrt(m2)/(n/2)**6)
                    compare("continuum_"+kind, l, expected)
                    compare("equivalent_A", v.equivalent_A(n), amp)


def test_spectra():
    for n in (32,64,128):
        for amp in (1.63,1.87,2.):
            d = math.log(n/8.)
            rho = 1.-2*.95/(3*d)
            for kind in ("JHS", "JHL"):
                m = Closure.from_A(n, kind, amp, kind="log")
                expected = ((math.sqrt(3)/2.*amp**1.5*rho)**(-.25) if kind=="JHS"
                              else (amp/2.)**(-.25)*d**(1./12.)*rho**(-1./6.))
                compare("log_"+kind, m.C, expected/np.pi)
                for shape in ("square", "square_tail"):
                    # Populate the trial lattice as a real, phase-coherent field.
                    q, iq = grid(n)[2:4]
                    z = np.sqrt((amp/np.pi)*iq*(q >= (1 if shape=="square" else 25)))
                    w = z.astype(np.complex128)
                    compare("square_lattice", moments(w), spectrum(n,amp,shape))
                    v = Closure.from_A(n,kind,amp,kind=shape)
                    compare("square_enstrophy_loss", -transfer(w,v.rhs(w))[1], 1.)


def test_split():
    rng = np.random.default_rng(20261228)
    n = 64
    q, mult, g = grid(n)[2], grid(n)[4], grid(n)[5]
    w = project(rng.normal(size=(n,n)))/np.sqrt(1.+q/18.)
    w[1,0] = w[-1,0] = .2
    d = np.maximum(-.05, 1.e-6*q*(q-500.))*(mult>0)
    fields = [0.*w, w, w/(1.+q/20.), 2.*w]
    seq = [moments(u) for u in fields]
    for model in (Closure("JHS",.22), Closure("JHL",.32)):
        avg_l, avg_g, avg_e, avg_z = mean_split(model,n,seq)
        loss = -np.mean([transfer(u,model.rhs(u)) for u in fields], axis=0)
        compare("fixed_state_E_Z", [avg_e,avg_z], loss)
        ls, gs = np.array([model.coefficients(u) for u in fields]).T
        compare("fixed_split", avg_l*q*(q-avg_g),
                np.mean([l*q*(q-g) for l,g in zip(ls,gs)],axis=0))
        for kind in ("JHS","JHL"):
            fitted = match_enstrophy(n,seq,avg_z,kind)
            actual = -np.mean([transfer(u,fitted.rhs(u))[1] for u in fields])
            compare("fixed_state_match", actual, avg_z)
        for axis, nu in (("y",.001), ("x",1./20000.)):
            for cap in (0., .14):
                cl = Clock(n,model,.01,d,cap,nu,axis)
                full = cl.explicit(w) - cl.rate*w + cl.r*cl.force
                target = cl.r*(cl.force + bracket(w) + model.rhs(w) - (.1+nu*q)*w)
                compare("split_cancellation", full, target)
                adv_jh = full - cl.r*(cl.force-(.1+nu*q)*w)
                compare("clock_budget", transfer(w,adv_jh,1./cl.r),
                        transfer(w,model.rhs(w)), floor=1.e-8)
                compare("force_norm", cl.norms2(cl.r*cl.force),
                        np.array([.5,8.])*cl.r[0,4])
                for limit in (None, .97):
                    old, c = cl.run(w*g, 12, projection_ceiling=limit)
                    tr, d2 = cl.run(w*g, 12, True, projection_ceiling=limit)
                    compare("transposed_vs_direct", tr, old)
                    compare("guard_factors", c, d2)
                    if limit:
                        assert np.all(c<=limit)
                    for a,b in zip(old[:-1], old[1:]):
                        lhs = np.sqrt(cl.norms2(b/g))
                        bound = cl.fade*np.sqrt(cl.norms2(a/g))+cl.load
                        assert np.all(lhs <= bound+1.e-13)


def counterexamples():
    w = np.zeros((64,33), np.complex128)
    model = Closure("JHS",.22)
    w[0,1] = .5
    assert not np.any(Closure("JHS",.22,1.).rhs(w))
    w[0,31] = .5
    lam, gamma = model.coefficients(w)
    r, g = Clock(64,model,.01).r, grid(64)[5]
    extra = model.rhs(w)/lam
    de, dz = transfer(w,extra)
    out = transfer(w*g,extra*g)[0]
    clock = transfer(w,extra*r)[0]
    assert de<0 and dz<0 and out>0 and clock>0
    print("two_ring_gamma", gamma)
    print("two_ring_dE_over_lambda", de)
    print("two_ring_dZ_over_lambda", dz)
    print("two_ring_dE_observation_over_lambda", out)
    print("two_ring_dE_clock_unweighted_over_lambda", clock)
    ratios = []
    for k in (1,31):
        w.fill(0.)
        w[0,k] = .5
        ratios.append(model.coefficients(w)[0]/Closure("JHL",.32).coefficients(w)[0])
    compare("monochromatic_ratio", ratios[0]/ratios[1], 961.)
    print("monochromatic_lambda_S_over_L", *ratios)


def test_riccati():
    """A forced monochromatic solution with instantaneous nonlinear amplitude."""
    n, q, s0, horizon = 16, 16., 4., 2.
    g = grid(n)[5]
    w = np.zeros(g.shape, dtype=np.complex128)
    w[4,0] = w[-4,0] = -s0
    for model in (Closure("JHS",.22), Closure("JHL",.32)):
        c = model.C * 2.*np.pi/n
        a = .1 + .001*q
        b = (1.-model.B)*np.sqrt(2.)*q*q*(c**4 if model.name=="JHS" else q*c**6)
        gap = np.sqrt(a*a + 8.*b)
        plus, minus = 4./(gap+a), -.5*(gap+a)/b
        f = (s0-plus)/(s0-minus)*np.exp(-horizon*gap)
        exact = (plus-minus*f)/(1.-f)
        errors = []
        for steps in (20,40,80,160):
            # The static shift is deliberately unrelated to the exact solution.
            cl = Clock(n, model, horizon/steps, shift=.13, cap=0.)
            states, factors = cl.run(w*g, steps, transposed=True)
            assert np.all(factors==1.)
            errors.append(abs(states[-1,4,0]/g[4,0] + exact))
        rates = np.log2(np.array(errors[:-1])/errors[1:])
        assert np.max(abs(rates-4.)) < .1
        print("riccati_abs_errors",model.name,*["%.7g"%x for x in errors])
        print("riccati_orders",model.name,*["%.5f"%x for x in rates])


def choices():
    dest = csv.writer(sys.stdout, lineterminator="\n")
    dest.writerow(["N","K","spectrum","A_or_Aprime","B","C_JHS","C_JHL"])
    for n in (32,64,128):
        for kind in ("continuum","log","square","square_tail"):
            for a in (1.63,1.87,2.,2.1,2.2):
                v = [Closure.from_A(n,m,a,kind=kind).C for m in ("JHS","JHL")]
                dest.writerow([n,n//2,kind,a,.95,*v])


if __name__=="__main__":
    if sys.argv[1:]==["--table"]:
        choices()
    elif sys.argv[1:]:
        raise SystemExit("usage: python -B verify.py [--table]")
    else:
        if not __debug__:
            raise SystemExit("assertions must be enabled")
        print("numpy", np.__version__)
        test_independent()
        test_spectra()
        test_split()
        test_riccati()
        counterexamples()
        for p in (Closure("JHS",.215),Closure("JHS",.22),Closure("JHL",.32)):
            print("continuum_A", p.name, p.C, p.equivalent_A(64))
        for key,value in sorted(err.items()):
            print("max_scaled_residual", key, "%.7g"%value)
        print("PASS")
