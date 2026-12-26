"""CPU audit of two checkerboard cosets of 96^2. Centered inputs, axes (y,x).

No imported solver code. Inputs may be dense through both signs of 32.
"""
import json
import numpy as np

L = 48
K = 32
p = np.arange(-K, K+1)
px, py = np.meshgrid(p, p)
k = np.arange(-K+1, K)
kx, ky = np.meshgrid(k, k)
groups = (((0, 0), (1, 1)), ((1, 0), (0, 1)))


def check(a, b, threshold=2e-12):
    scale = float(np.max(np.abs(b)))
    err = float(np.max(np.abs(a-b)) / (scale if scale else 1))
    if not err < threshold:
        raise ArithmeticError((err, np.shape(a), np.shape(b)))
    return err


def fold(fields, a, b):
    # Compute one real-FFT half-plane by adding all signed preimages.
    # In particular x=24 receives BOTH signs, even if y != 0.
    phase = np.exp((1j*np.pi/L)*(a*px+b*py))
    keep = (px % L <= L//2)
    half = np.zeros((len(fields), L, L//2+1), np.complex128)
    for field, dst in zip(fields, half):
        np.add.at(dst, (py[keep] % L, px[keep] % L), field[keep]*phase[keep])
    lines = half[:, :, [0, L//2]]
    check(lines, lines[:, (-np.arange(L)) % L].conj())
    points = lines[:, [0, L//2]]
    residual = float(np.max(abs(points.imag)))
    if residual > 2e-13 * max(1., float(np.max(abs(half)))):
        raise ArithmeticError("nonreal self-conjugate slot")
    # Only these four 2D frequencies must be real.
    for y in (0, L//2):
        for x in (0, L//2):
            half[:, y, x] = half[:, y, x].real
    return np.fft.irfft2(half, s=(L, L), norm="forward"), residual


def readout(products, a, b):
    half = np.fft.rfft2(products, norm="forward")
    reflected = kx % L > L//2
    sign = np.where(reflected, -1, 1)
    values = half[:, (sign*ky) % L, (sign*kx) % L]
    phase = np.exp((-1j*np.pi/L)*(a*kx+b*ky))
    return np.where(reflected, values.conj(), values) * phase


def products(u, v):
    # A mixed product and a difference of squares, sufficient for the stress.
    return np.stack(((v-u)*(v+u), u*v))


def project(b):
    return kx*ky*b[0] + (kx*kx-ky*ky)*b[1]


def direct(a, b):
    """Linear convolution on [-64,64]^2 without FFT or modulo indexing."""
    out = np.zeros((4*K+1,)*2, complex)
    for y, x in zip(*np.nonzero(a)):
        out[y:y+len(b), x:x+len(b)] += a[y, x]*b
    return out


def reference(fields):
    u, v = fields
    whole = np.stack((direct(v, v)-direct(u, u), direct(u, v)))
    offset = 2*K
    truth = whole[:, offset+ky, offset+kx]
    diag = np.zeros_like(truth)
    for sx in (-L, L):
        for sy in (-L, L):
            x, y = kx+sx, ky+sy
            mask = (abs(x) <= offset) & (abs(y) <= offset)
            diag[:, mask] += whole[:, offset+y[mask], offset+x[mask]]
    return truth, diag


def case(fields):
    check(fields, fields[:, ::-1, ::-1].conj())
    truth, diag = reference(fields)
    padded = np.zeros((2, 2*L, 2*L), complex)
    padded[:, py, px] = fields
    plane = np.fft.ifft2(padded, norm="forward")
    check(plane, plane.real)
    full = np.fft.fft2(products(*plane.real), norm="forward")[:, ky, kx]
    colors = []
    residue = point_error = one_color_error = 0.
    for g, offsets in enumerate(groups):
        color = np.zeros_like(truth)
        for a, b in offsets:
            grid, imag = fold(fields, a, b)
            point_error = max(point_error, check(grid, plane.real[:, b::2, a::2]))
            residue = max(residue, imag)
            color += readout(products(*grid), a, b)/2
        colors.append(color)
        one_color_error = max(one_color_error, check(color, truth+(-1)**g*diag))
    avg = (colors[0]+colors[1])/2
    return dict(self_imag_abs=residue, grid=point_error,
                single_vs_exact_plus_signed_alias=one_color_error,
                avg_vs_direct=check(avg, truth), avg_vs_96=check(avg, full),
                projected_vs_direct=check(project(avg), project(truth)),
                alias_over_truth=float(np.max(abs(diag))/np.max(abs(truth))))


def synthetic():
    rng = np.random.default_rng(8362)
    def real_field():
        z = rng.normal(size=px.shape) + 1j*rng.normal(size=px.shape)
        return (z + z[::-1, ::-1].conj())/2
    yield "generic", (real_field(), real_field())
    # Solenoidal velocity with mean, from the true derivatives before folding.
    w = real_field()
    psi = w / np.maximum(px*px+py*py, 1)
    u, v = 1j*py*psi, -1j*px*psi
    u[K, K], v[K, K] = .73, -.41
    yield "velocity", (u, v)
    # Exercise all four self slots, complex x=0/24 lines, both 32 signs,
    # and collisions between 16 and -32 or between 24 and -24.
    u, v = np.zeros((2, *px.shape), complex)
    for x, y, z in [(0, 0, 1), (24, 0, 1j), (0, 24, 2j), (24, -24, 1-2j),
                    (24, 24, -3j), (24, 7, 2+1j), (0, 7, -1+3j),
                    (16, 16, 2-1j), (32, 32, 1j), (32, -32, 1+1j)]:
        u[K+y, K+x], u[K-y, K-x] = z, np.conj(z)
    for x, y, z in [(1, 0, 1j), (24, 24, 1), (32, -16, -1j),
                    (32, 32, 2), (16, 32, 3j), (0, 24, 1-1j)]:
        v[K+y, K+x], v[K-y, K-x] = z, np.conj(z)
    yield "boundaries", (u, v)


def failure_at_32():
    # p=(-32,2), q=(-32,-1) fold into k=(32,1) on BOTH colors.
    u, v = np.zeros((2, *px.shape), complex)
    u[K+2, 0] = u[K-2, -1] = 1
    v[K-1, 0] = v[K+1, -1] = 1
    words = []
    for offsets in groups:
        value = 0j
        for a, b in offsets:
            (x, y), _ = fold((u, v), a, b)
            value += np.fft.fft2(x*y, norm="forward")[1, 32] * np.exp(
                (-1j*np.pi/L)*(32*a+b))/2
        check(value, 1.)
        words.append(float(value.real))
    exact = direct(u, v)[2*K+1, 2*K+32]
    if exact != 0:
        raise ArithmeticError("expected zero")
    return dict(k=[32, 1], exact=0, colors=words)


if __name__ == "__main__":
    results = {name: case(np.stack(fields)) for name, fields in synthetic()}
    results["outside_contract"] = failure_at_32()
    print(json.dumps(results, indent=2))
