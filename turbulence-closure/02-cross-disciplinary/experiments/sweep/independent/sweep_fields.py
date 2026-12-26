"""Source slices, full signed harmonics, archived reductions, and failure masks."""
from io import BytesIO
from hashlib import sha256
import math

import numpy as np
from scipy import fft
from scipy.sparse import csr_matrix

from sweep_contract import PROJECT, array_id, check_monitor, ensure, load, sha, until

TEST_ID = "2461fa5a2ea817c0332f53c17bdb43edeb173602b81a6c5e21418e3967da6441"
SCALARS = ("energy", "enstrophy", "palinstrophy", "hi_Z", "flatness", "peak")
METRICS = ("log_E","d_E","d_Z")


class Harmonics:
    """Only the (N-1)^2 admissible signed modes, both signs explicit, centered."""
    def __init__(self, n, cells=2):
        self.n, self.k = n, n//2
        self.signed = np.arange(1-self.k, self.k)
        self.q = np.add.outer(self.signed**2, self.signed**2).astype(float)
        self.iq = np.divide(1., self.q, out=np.zeros_like(self.q), where=self.q > 0)
        self.attenuation = np.exp(-self.q*((cells*math.pi/n)**2/6))
        self.attenuation[self.k-1, self.k-1] = 0
        self.count = 1+round(math.hypot(self.k, self.k))
        group = np.floor(np.sqrt(self.q)+.5).astype(int).ravel()
        self.sum_bins = csr_matrix((np.ones(group.size), (group, np.arange(group.size))),
                                   shape=(self.count, group.size))
        self.lo = np.full(self.count, np.inf)
        self.hi = np.zeros(self.count)
        np.minimum.at(self.lo, group, self.q.ravel())
        np.maximum.at(self.hi, group, self.q.ravel())
        self.lo[np.isinf(self.lo)] = 0.

    def project(self, v):
        """Do not transpose the raw observations before the first transform."""
        side = v.shape[-1]
        ensure(v.ndim == 3 and v.shape[-2] == side and side > self.n, "Wrong public grid")
        ensure(np.isfinite(v).all(), "Nonfinite source slice")
        fy = np.fft.fft(v.astype(np.float64), axis=2)[:, :, self.signed]
        fxy = np.fft.fft(fy, axis=1)[:, self.signed, :]
        return fxy.swapaxes(1, 2)*self.attenuation/(side*side)

    def fingerprint_input(self, v):
        """Only for a bitwise input check. The scoring path uses project()."""
        f = fft.rfft2(np.ascontiguousarray(v.T, dtype=float), norm="forward", workers=1)
        f[0, 0] = 0.
        q = np.add.outer(self.signed**2, np.arange(self.k)**2)
        result = np.zeros((self.n, self.k+1), complex)
        result[self.signed, :self.k] = f[self.signed, :self.k]*np.exp(-((4*np.pi/self.n)**2/24)*q)
        return result

    def complete(self, x):
        ensure(x.shape[1:] == (self.n, self.k+1) and x.dtype == np.complex128,
               "Bad projected state format")
        ensure(not np.any(x[:, self.k]) and not np.any(x[:, :, self.k])
               and not np.any(x[:, 0, 0]), "Forbidden Fourier mode")
        half = x[:, self.signed, :self.k]
        return np.concatenate([half[:, ::-1, :0:-1].conj(), half], axis=2)

    def sample(self, x):
        z = .5*(x.real*x.real+x.imag*x.imag)
        e = z*self.iq
        def bins(a):
            return (self.sum_bins @ a.reshape(len(a), -1).T).T
        sz, se = bins(z), bins(e)
        native = np.zeros((len(x), self.n, self.n), complex)
        native[:, self.signed[:, None], self.signed] = x
        real = np.fft.ifft2(native, norm="forward").real
        variance = np.mean(real**2, axis=(1, 2))
        ensure(np.min(variance) > 0., "Zero active vorticity")
        moments = np.column_stack((e.sum((1, 2)), z.sum((1, 2)), (z*self.q).sum((1, 2)),
            sz[:, 1+self.n//4:].sum(1)/sz.sum(1), (real**4).mean((1, 2))/variance**2,
            np.max(abs(real), axis=(1, 2))))
        return np.stack([se, sz], axis=1), moments

    def check_bins(self, s, data):
        if not len(s):
            return
        ensure(np.isfinite(s).all() and np.isfinite(data).all() and np.min(s) >= 0.
               and not s[:, :, 0].any(), "Invalid active spectrum")
        e, z = s[:, 0], s[:, 1]
        t, u, p, high, flat, peak = data.T
        ensure((u > 0).all() and (t > 0).all(), "Zero active spectrum")
        tol = 3e-11
        ensure(np.allclose(s.sum(2), data[:, :2], rtol=tol, atol=1e-14)
               and np.allclose(z[:, 1+self.n//4:].sum(1), u*high, rtol=tol, atol=1e-14),
               "Shell sums disagree with total energy or enstrophy")
        ensure((e*self.lo <= (1+tol)*z).all() and (z <= (1+tol)*e*self.hi).all()
               and not e[:, self.hi == 0].any(), "Infeasible per-shell wavenumber")
        ensure(((z @ self.lo) <= (1+tol)*p).all() and (p <= (1+tol)*(z @ self.hi)).all()
               and (u*u <= (1+tol)*t*p).all(), "Infeasible palinstrophy")
        ensure((flat >= 1-tol).all() and (2*u*flat <= (1+tol)*peak**2).all(),
               "Infeasible peak or flatness")


def members(root, w, source):
    """Read only the approved segment. No whole-file digest of the public test."""
    if w.name == "late":
        ensure(source == TEST_ID, "Unexpected test source ID")
        x = np.load(root/"v_vort_test.npy", allow_pickle=False, mmap_mode="r")
        ensure(x.shape == (30,500,256,256) and x.dtype == np.float32, "Bad test header")
        for i in w.members():
            yield i, x[i, 300:500]
        return
    ensure(w.name == "pressure", "Not a registered group")
    folder = root/"held"
    ensure(source == sha(PROJECT/"validation_ranges.json") == sha(folder/"index.json"),
           "Validation range index mismatch")
    meta = load(folder/"index.json")
    step = 256*256*4
    ensure(meta["split"] == "validate" and meta["bytes"] == 128+40*500*step and
           meta["ranges"]["validation.header"] == [0,128,sha(folder/"validation.header")],
           "Unexpected validation header")
    for i in w.members():
        path = folder/f"initial-{i:02}.raw"
        ensure(path.stat().st_size == 61*step and meta["ranges"][path.name] ==
               [128+i*500*step, 61*step, sha(path)], f"Bad validation range {i}")
        yield i, np.memmap(path, dtype="<f4", mode="r", shape=(61,256,256))


def raw_stats(w, grid, stream, run):
    n = w.horizon+1
    s = np.empty((n, w.count, 2, grid.count))
    m = np.empty((n, w.count, 6))
    initial, first, fingerprints = [], [], []
    for j, (i, raw) in enumerate(stream):
        ensure(i == w.first+j and len(raw) == n, "Raw slice ID or length changed")
        initial.append(grid.fingerprint_input(raw[0]))
        expected = run["ids"][j]
        ensure(array_id(raw[0]) == expected["raw"] and array_id(initial[-1]) == expected["input"],
               f"Wrong initial state on trajectory {i}")
        fingerprints.append(dict(trajectory=i, sha=array_id(raw)))
        for t in range(0, n, 8):
            x = grid.project(raw[t:t+8])
            s[t:t+8,j], m[t:t+8,j] = grid.sample(x)
            if not t:
                ensure(np.allclose(grid.complete(initial[-1][None])[0], x[0], rtol=5e-11, atol=1e-13),
                       "Disagreement between input fingerprint and complex projection")
                first.append(x[1].copy())
    ensure(len(initial) == w.count and array_id(np.stack(initial)) == run["input"],
           "Wrong submitted batch")
    return s, m, np.stack(first), fingerprints


def recover(w, grid, cache, job, records, times, s0, m0):
    """Reconstruct observable history from block reductions; no future fields required."""
    n = w.horizon+1
    sp = np.empty((n, *s0.shape))
    ms = np.empty((n, *m0.shape))
    sp[0], ms[0] = s0, m0
    tag = job["tag"]
    steps = until(w, job)
    failed = np.array([int(r["failed_step"]) for r in records])
    first = None
    discrepancy = np.zeros(2)
    invalid = 0
    for b, ((t, nf), row) in enumerate(zip(w.chunks(), times, strict=True)):
        path = cache/f"{tag}-{b:03d}.npz"
        payload = path.read_bytes()
        ensure(sha256(payload).hexdigest() == row["reduced"], "Changed after checksum: "+path.name)
        with np.load(BytesIO(payload), allow_pickle=False) as blob:
            a, m, u = blob["shells"], blob["moments"], blob["alive"]
            check_monitor(w, job, records, blob["monitor"], t+nf, row)
            checks = blob["checks"]
            expected = [float(row[k]) for k in ("spectrum_check","moments_check",
                                                "peak_sample","hermitian")]
            ensure(checks.shape == (nf,4) and np.isfinite(checks).all()
                   and np.array_equal(checks.max(axis=0), expected)
                   and expected[2] <= 1e4 and expected[3] <= 1e-10, "Invalid block checks")
            interval = slice(t+1, t+nf+1)
            valid = (failed == 0) | (steps[interval, None] < failed)
            ensure(u.dtype == np.bool_ and np.array_equal(u, valid), "Failure censoring mismatch")
            ensure(a.shape == (nf,w.count,2,grid.count) and m.shape == (nf,w.count,6)
                   and a.dtype == m.dtype == np.float64,
                   "Unexpected observable axes or precision")
            ensure(np.isnan(a[~valid]).all() and np.isnan(m[~valid]).all(),
                   "Failed track retained numerical samples")
            invalid += int(np.sum(~valid))
            grid.check_bins(a[valid], m[valid])
            ensure((m[:, :, :2][valid] <= 100*np.broadcast_to(m0[:, :2], (nf,w.count,2))[valid]).all(),
                   "Energy cap exceeded on active track")
            sp[interval], ms[interval] = a, m
            if b == 0:
                initial = blob["one"]
                ok = valid[0]
                ensure(initial.shape[0] == w.count and not initial[~ok].any(),
                       "Incorrect first sample mask")
                first = grid.complete(initial)
                if np.any(ok):
                    direct = grid.sample(first[ok])
                    for k, (measured, sealed) in enumerate(zip(direct, (a[0,ok],m[0,ok]))):
                        discrepancy[k] = np.max(abs(measured-sealed))
                        ensure(np.allclose(measured,sealed,rtol=5e-11,atol=1e-13),
                               "First field reduction mismatch")
    return sp, ms, first, failed > 0, discrepancy, invalid


def summarize(w, g, s, m, one, truth, failed):
    """Trapezoidal quadrature using an explicit weight vector on calendar samples."""
    keep = ~failed
    count = int(keep.sum())
    mid = (w.horizon+w.burn)//2
    ensure(mid-w.burn == w.horizon-mid and mid > w.burn, "Unequal halves")
    def integrate(v):
        result = np.full((w.count,3,*v.shape[2:]), np.nan)
        if count:
            for j,(a,b) in enumerate(((w.burn,w.horizon),(w.burn,mid),(mid,w.horizon))):
                weights = np.ones(b+1-a)
                weights[[0,-1]] = .5
                # Reduce contiguous time vectors. A GEMV on the whole batch can
                # change summation order when other trajectories are censored.
                series = np.ascontiguousarray(np.moveaxis(v[a:b+1,keep], 0, -1))
                result[keep,j] = np.sum(series * weights, axis=-1)/(b-a)
        return result
    first = np.full((w.count, 3), np.nan)
    if count:
        x,y = one[keep], truth[keep]
        diff = abs(x-y)**2
        def inner(a):
            return a.sum(axis=(1,2))
        nx,ny = inner(abs(x)**2), inner(abs(y)**2)
        first[keep,0] = np.sqrt(inner(diff)/ny)
        first[keep,1] = np.sqrt(inner(diff*g.iq)/inner(abs(y)**2*g.iq))
        first[keep,2] = inner((x*y.conj()).real)/np.sqrt(nx*ny)
    trace = m[:,keep].mean(axis=1) if count else np.full((w.horizon+1,6), np.nan)
    return dict(spectrum=integrate(s), moments=integrate(m), first=first, history=trace)


def distance(a, b, k):
    e, z = a[..., 0, 1:k+1], a[..., 1, 1:k+1]
    u, v = b[..., 0, 1:k+1], b[..., 1, 1:k+1]
    def rel(i,j):
        return np.sqrt(np.sum((i-j)**2, axis=-1)/np.sum(j*j, axis=-1))
    logs = np.log(np.maximum(e, 1e-30))-np.log(np.maximum(u, 1e-30))
    return dict(log_E=np.sqrt(np.mean(logs**2,axis=-1)), d_E=rel(e,u), d_Z=rel(z,v))


def errors(raw, ref, k):
    levels = distance(raw["spectrum"], ref["spectrum"], k)
    out = {name: x[:,0] for name,x in levels.items()}
    out.update(early_log_E=levels["log_E"][:,1], late_log_E=levels["log_E"][:,2])
    out.update(zip(("omega1", "velocity1", "cc1"), raw["first"].T))
    for i, name in enumerate(SCALARS):
        a,b = raw["moments"][:,:,i], ref["moments"][:,:,i]
        diff = a-b
        out[name], out[name+"_ref"] = a[:,0], b[:,0]
        def normalized(delta):
            # A band with zero reference content has no defined relative bias.
            return np.divide(delta, b[:,0], out=np.full(len(delta),np.nan), where=b[:,0]>0)
        out[name+"_bias"] = normalized(diff[:,0])
        out[name+"_abs"] = abs(out[name+"_bias"])
        out[name+"_drift"] = normalized(diff[:,2]-diff[:,1])
        out[name+"_drift_abs"] = abs(out[name+"_drift"])
    return out
