"""Independent NumPy reconstruction for one manufactured 64x64 LI step."""
import numpy as np

DT = 2*np.pi/64/14
N = 64
DH = 2*np.pi/N


def convection(uv, params):
    # Independent periodic cross-correlations on [x,y,component].
    activation = np.moveaxis(uv, 0, -1) * .2
    for i, layer in enumerate(params.values()):
        w = layer["w"].astype(np.float64)
        out = np.broadcast_to(layer["b"], (N, N, w.shape[-1])).astype(np.float64)
        for k, row in enumerate(w):
            for l, matrix in enumerate(row):
                neighbor = np.roll(activation, (1-k, 1-l), axis=(0, 1))
                out += neighbor @ matrix
        activation = np.maximum(out, 0.) if i < 6 else out
    logits = activation.reshape((N, N, 2, 2, 2, 15))

    # Right singular nullspace rows for [1, ..., 1] from its Householder
    # reflector. Its basis (not only its span) matters to the trained weights.
    basis = np.column_stack((-np.ones(15)/4, np.eye(15)-1/20))
    assert np.max(np.abs(basis.sum(axis=1))) < 1e-14
    assert np.max(np.abs(basis @ basis.T - np.eye(15))) < 1e-14
    interpolated = {}
    for c, field in enumerate(uv):
        neighbors = np.stack([np.roll(field, (-i, -j), axis=(0, 1))
                              for i in range(-1, 3) for j in range(-1, 3)], axis=-1)
        for direction in (0, 1):
            bias = .5*(field + np.roll(field, -1, axis=direction))
            for tag in (0, 1):
                coefs = logits[:, :, c, direction, tag] @ basis
                interpolated[c, direction, tag] = bias + (neighbors * coefs).sum(-1)
    rhs = np.zeros_like(uv)
    for c in (0, 1):
        for d in (0, 1):
            # The advecting velocity has component d at a shift in c, and
            # the advected field has component c at a shift in d.
            flux = interpolated[d, c, 0] * interpolated[c, d, 1]
            rhs[c] -= (flux - np.roll(flux, 1, axis=d))/DH
    return rhs


def divergence(uv):
    return sum((field - np.roll(field, 1, axis=i))/DH for i, field in enumerate(uv))


def step(uv, params):
    uv = np.asarray(uv, dtype=np.float64)
    rhs = convection(uv, params) - .1*uv
    rhs[0] += np.sin(4*DH*(np.arange(N) + .5))
    stage = uv + DT*rhs
    l = 4*np.sin(np.pi*np.arange(N)/N)**2/DH**2
    q = l[:, None] + l[None, :]
    inverse = np.divide(-1., q, out=np.zeros_like(q), where=q > 0)
    pressure = np.fft.ifft2(inverse*np.fft.fft2(divergence(stage))).real
    for i in (0, 1):
        stage[i] -= (np.roll(pressure, -1, axis=i)-pressure)/DH
    return np.fft.ifft2(np.fft.fft2(stage)/(1. + .001*DT*q)).real


# psi = sum a*cos(kx*x+ky*y+phase). Includes near-Nyquist, negative kx,
# force-aligned and mixed modes for a sensitive axis/offset test.
MODES = ((1, 4, .1, .13), (7, -5, .05, -.37), (-11, 2, .036, -.7),
         (0, 4, .25, .19), (31, -30, .003, .23), (3, 0, .07, -.45))


def sample(n=64, modes=MODES):
    x, y = np.indices((n, n))*(2*np.pi/n)
    w = sum(a*(k*k+l*l)*np.cos(k*x+l*y+phase) for k, l, a, phase in modes)
    # Exact fluxes via line integrals of the stream function along a face.
    psi = sum(a*np.cos(k*x+l*y+phase) for k, l, a, phase in modes)
    corner = np.roll(psi, (-1, -1), axis=(0, 1))
    faces = np.stack((corner-np.roll(corner, 1, 1),
                      np.roll(corner, 1, 0)-corner))/(2*np.pi/n)
    q = np.fft.fftfreq(n, 1/n)[:, None]**2 + np.fft.rfftfreq(n, 1/n)[None, :]**2
    z = np.fft.rfft2(w.T, norm="forward")*np.exp(-((4*np.pi/n)**2/24)*q)
    z[n//2, :] = z[:, -1] = z[0, 0] = 0.
    return w, faces, z
