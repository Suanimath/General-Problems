"""Independent integer support and a padded synthetic advection check at identical states."""
import numpy as np
from registry import mask, METHODS, SHAPES, nominal
from contract import require


def parameters(m, n):
    size = nominal(m, n)[1]
    k = np.arange(n)
    k = (k+n//2) % n - n//2
    x, y = np.broadcast_arrays(k[:, None], k[None, :])
    q = x*x+y*y
    keep = mask(m, n, x, y) & (q > 0)
    one = (abs(x)+abs(y))[keep].max()
    margin = int(2*size-3*one)
    slots = (x[keep] % size)*size+(y[keep] % size)
    require(margin > 0 and len(np.unique(slots)) == keep.sum() and keep[0, 4],
            ("even alias or mode collision", m, n))
    # For q such that p+r-q = M a, |p|_1+|r|_1+|q|_1 < 2M.
    # The only possible aliases are the four first axial translations.
    p, h = METHODS[m], .32/n
    norm = (np.maximum(2*np.maximum(abs(x), abs(y)), 1.5*(abs(x)+abs(y)))/size
            if p["support"] == "octagon" else np.sqrt(4.5*q)/size)
    screen = (1+(np.sqrt(q)*h/p["cap"])**16)**(-1/16) if p["cap"] else np.ones_like(q)
    symmetric = p["mapping"] == "symmetric"
    left = np.sqrt(screen) if symmetric else np.ones_like(q)
    right = np.sqrt(screen) if symmetric else screen
    clock = np.ones_like(q) if symmetric else screen
    decay = clock*(.1+.002*q+p["loss"]*norm**16)
    phase = np.exp(.5j*np.pi*(x+y)/size)
    force = -2*np.exp(4j*np.pi/n)*clock[0, 4]
    return (x, y, q, keep, left, right, decay, phase, force, margin)


def certificate(m, n, p):
    """One random real field per grid. Compare paired curl-div against -u.grad(w) at 2N."""
    import stress
    size = nominal(m, n)[1]
    h = .32/n
    x, y, q, keep, left, right, decay, phase, force, margin = parameters(m, n)
    tab = stress.geometry(n, p, h)
    require(np.array_equal(tab[2], keep) and abs(tab[7][0, 4]-force) < 2.e-14,
            ("active modes or drive", n, m))
    for want, idx in ((left, 4), (right, 5), (decay, 6), (phase, 8)):
        require(np.allclose(tab[idx][keep], want[keep], rtol=1.e-13, atol=2.e-14),
                ("propagator constants", n, m, idx))
    w = np.fft.fft2(np.random.default_rng(4860+n).standard_normal((n, n)), norm="forward")*keep
    w[0, 0] = .013-.009j
    a, b = x[keep], y[keep]
    g = 1j*left[keep]*w[keep]
    big = np.zeros((4, 2*n, 2*n), dtype=complex)
    big[:, a, b] = (g*b/q[keep], -g*a/q[keep], g*a, g*b)
    big[:2, 0, 0] = (w[0, 0].real, w[0, 0].imag)
    u, v, dx, dy = np.fft.ifft2(big, norm="forward").real
    target = -np.fft.fft2(u*dx+v*dy, norm="forward")[a, b]*right[keep]
    plus, minus = (stress.curl_div(w, size, tab, s)[keep] for s in (+1, -1))
    gap = lambda z: float(np.linalg.norm(z-target)/np.linalg.norm(target))
    error = gap((plus+minus)/2)
    require(error < 5.e-13, ("paired projection differs from direct advection", m, n, error))
    return dict(alias_margin=margin, active_nonzero=int(keep.sum()), paired_relative=error,
                single_relative=gap(plus))


def arrays(m, n, engine):
    """Validate the actual uploaded tables, including M-by-M index layout and units."""
    x, y, q, keep, left, right, decay, phase, force, _ = parameters(m, n)
    size = nominal(m, n)[1]
    h = .32/n
    half = keep[:, :1+n//2]
    x, y, q, left, right, decay, phase = [v[:, :1+n//2][half]
                                         for v in (x, y, q, left, right, decay, phase)]
    slots = (x % size)*(size//2+1)+y
    target = np.full(half.shape, -1)
    target[half] = slots
    inv = np.full(size*(size//2+1), -1)
    inv[slots] = np.flatnonzero(half)
    require(engine.dt == 2*h and engine.h == h and engine.m == size and
            np.array_equal(target, engine.index) and np.array_equal(inv, engine.src),
            ("clock or frequency slots", n, m))
    require(abs(complex(engine.fx, engine.fy)-force) < 1.3e-7, ("drive", m, n))
    delta = np.expm1(-h*decay)
    weights = np.column_stack((delta, np.exp(-.5*h*decay), -delta/decay, np.zeros_like(decay)))
    features = np.column_stack((left*y/q, -left*x/q))
    project = right[:, None]*np.column_stack((x*y, x*x-y*y))/size**2
    for a, b in ((features, engine.features[slots]), (project, engine.screen[half]),
                 (phase, engine.phase[half]), (weights, engine.weight[half])):
        require(np.allclose(a, b, rtol=8.e-8, atol=1.e-12), ("uploaded table", n, m))
    if METHODS[m]["scheme"] == "cancel":
        taps = np.r_[np.array([4622, -921, -1087, 4293, -163])/2048.,
                     np.array([-212, 21, -191, -205])/256.]
    else:
        taps = np.r_[np.array([37303, -45603, 35925, -1057, 0])/16384.,
                     np.array([288, 150, -1711, 0])/2048.]
    require(np.array_equal(taps, engine.tap), ("history", n, m))
    return dict(internal_h=h, active_half_nonzero=int(half.sum()))
