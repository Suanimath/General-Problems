"""Independent full-plane and physical-space reconstruction of the reserve observations."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO

from reserve_checks import array_id, check, clock, monitor, np
from sweep_fields import Harmonics, raw_stats, summarize


class Physical(Harmonics):
    """Native real-space moments from six complex transforms on explicit signed modes."""
    def __init__(self, n, cells=2):
        super().__init__(n, cells)
        y, x = self.signed[:, None], self.signed[None, :]
        high = np.floor(np.sqrt(self.q)+.5) > n//4
        self.symbols = np.stack(np.broadcast_arrays(1., 1j*y*self.iq, -1j*x*self.iq,
                                                     1j*x, 1j*y, high))
        self.worst = np.zeros(6)
        self.cross = np.zeros(3)
        self.reality = 0.

    def physical(self, x):
        batch = np.zeros((len(x), 6, self.n, self.n), complex)
        batch[:, :, self.signed[:, None], self.signed] = x[:, None]*self.symbols
        u = np.fft.ifft2(batch, axes=(-2, -1), norm="forward")
        imag = abs(u.imag).max()
        check(imag <= 2.e-10*(1.+abs(u.real).max()), "non-Hermitian physical field")
        self.reality = max(self.reality, float(imag))
        return u.real

    def sample(self, x):
        spectrum, spectral = super().sample(x)
        w, u, v, dx, dy, high = self.physical(x).transpose(1, 0, 2, 3)
        avg = lambda a: a.mean(axis=(-2, -1))
        variance = avg(w*w)
        direct = np.column_stack((avg(u*u+v*v)/2, variance/2, avg(dx*dx+dy*dy)/2,
                                  avg(high*high)/variance, avg(w**4)/variance**2,
                                  abs(w).max(axis=(-2, -1))))
        self.worst = np.maximum(self.worst, np.max(abs(spectral-direct), axis=0))
        check(np.allclose(direct, spectral, rtol=5.e-11, atol=1.e-13),
              "real-space/Fourier disagreement")
        self.check_bins(spectrum, direct)
        return spectrum, direct

    def first_errors(self, predicted, truth):
        p, q = self.physical(predicted)[:, :3], self.physical(truth)[:, :3]
        total = lambda x: np.sum(x, axis=tuple(range(1, x.ndim)))
        err = np.sqrt(total((p[:, 0]-q[:, 0])**2)/total(q[:, 0]**2))
        vel = np.sqrt(total((p[:, 1:]-q[:, 1:])**2)/total(q[:, 1:]**2))
        corr = total(p[:, 0]*q[:, 0])/np.sqrt(total(p[:, 0]**2)*total(q[:, 0]**2))
        return np.column_stack((err, vel, corr))


def source(case, grid, stream, run, seal, side):
    check(seal["npy_sha256"] == run["source"] and len(seal["trajectory_sha256"]) == case.count
          and len(seal["initial_sha256"]) == case.count, "source seal mismatch")
    initial = seal["initial_sha256"]
    pairs = [[i, j] for i in range(len(initial)) for j in range(i+1, len(initial))
             if initial[i] == initial[j]]
    check(pairs == seal["repeated_initial_pairs"], "initial duplicate record")
    check([row["raw"] for row in run["ids"]] == initial, "initial digest mismatch")

    def permitted():
        for j, (i, trajectory) in enumerate(stream):
            check(j == i and 0 <= i < case.count, "unexpected trajectory index")
            check(trajectory.shape == (case.horizon+1, side, side)
                  and trajectory.dtype.str == "<f4" and trajectory.flags.c_contiguous,
                  ("source array shape or order", i))
            yield i, trajectory

    sp, st, first, refs = raw_stats(case, grid, permitted(), run)
    check([r["sha"] for r in refs] == seal["trajectory_sha256"], "trajectory digest mismatch")
    return sp, st, first, refs, pairs


def recovered(case, grid, cache, job, tracks, times, s0, m0):
    tag = job["tag"]
    k, pulse = clock(job)
    steps = np.arange(case.horizon+1)
    steps = k*(steps+np.minimum(steps, pulse))
    failed = np.array([int(v["failed_step"]) for v in tracks])
    previous = first = None
    lost = 0
    maximum = np.zeros(2)
    sp = np.empty((len(steps), *s0.shape), dtype=float)
    st = np.empty((len(steps), *m0.shape), dtype=float)
    sp[0], st[0] = s0, m0
    for b, ((left, length), row) in enumerate(zip(case.blocks(), times, strict=True)):
        right = left+length
        path = cache/f"{tag}-{b:03}.npz"
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == row["reduced"], ("prediction hash mismatch", path.name))
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            required = {"shells", "moments", "checks", "alive", "monitor"}
            if b == 0:
                required.add("one")
            check(set(z.files) == required, ("missing or extra block field", path.name))
            shell, physical, controls = z["shells"], z["moments"], z["checks"]
            alive, o = z["alive"], z["monitor"]
            columns = monitor(case, job, o, failed, right, row, previous)
            if right == case.horizon:
                for index, key in columns.items():
                    expected = np.array([float(v[key]) for v in tracks])
                    check(np.array_equal(o[:, index], expected), ("final monitor", tag, key))
            previous = o
            checks = np.array([float(row[k]) for k in
                               ("spectrum_check", "moments_check", "peak_sample", "hermitian")])
            check(controls.shape == (length, 4) and np.isfinite(controls).all()
                  and np.all(controls >= 0) and np.array_equal(controls.max(axis=0), checks)
                  and checks[2] <= 1.e4 and checks[3] <= 1.e-10, "block diagnostics")
            period = slice(left+1, right+1)
            expected = (failed == 0) | (steps[period, None] < failed)
            check(alive.dtype == np.bool_ and np.array_equal(alive, expected), "failure censoring")
            check(shell.shape == (length, case.count, 2, grid.count)
                  and physical.shape == (length, case.count, 6)
                  and shell.dtype == physical.dtype == np.float64, "observable shape")
            check(np.isnan(shell[~alive]).all() and np.isnan(physical[~alive]).all(),
                  "post-failure numerical sample")
            check(np.all(controls[~alive.any(axis=1)] == 0.), "empty block diagnostics")
            active = physical[alive]
            grid.check_bins(shell[alive], active)
            limits = np.broadcast_to(m0, physical.shape)[alive, :2]
            check(np.all(active[:, :2] <= 100*limits*(1+5.e-11)), "uncensored 100x violation")
            sp[period], st[period] = shell, physical
            lost += int((~alive).sum())
            if b == 0:
                half, ok = z["one"], alive[0]
                check(half.shape == (case.count, case.n, case.n//2+1)
                      and np.isfinite(half).all() and not np.any(half[~ok]), "first-field mask")
                first = grid.complete(half)
                if np.any(ok):
                    herm = abs(half[ok, :, 0]-half[ok, :, 0][:, (-np.arange(case.n)) % case.n].conj())
                    check(np.max(herm) <= 1.e-10 and abs(half[ok]).max() <= 1.e4, "first-field health")
                    paired = zip(grid.sample(first[ok]), (shell[0, ok], physical[0, ok]), strict=True)
                    for j, (ours, sealed) in enumerate(paired):
                        maximum[j] = abs(ours-sealed).max()
                        check(np.allclose(ours, sealed, rtol=5.e-11, atol=1.e-13),
                              ("first-field mismatch", tag, j))
    return sp, st, first, maximum, lost


def reduce(case, grid, shells, moments, one, actual, failed):
    # sweep_fields.summarize puts each trajectory's entire window on a contiguous
    # final axis and sums that axis only. Different masks cannot alter tie counts.
    out = summarize(case, grid, shells, moments, one, actual, failed)
    keep = ~failed
    if keep.any():
        first = grid.first_errors(one[keep], actual[keep])
        grid.cross = np.maximum(grid.cross, abs(first-out["first"][keep]).max(axis=0))
        check(np.allclose(first, out["first"][keep], rtol=5.e-11, atol=1.e-13),
              "first-sample Parseval mismatch")
        out["first"][keep] = first
    return out
