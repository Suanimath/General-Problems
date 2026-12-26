"""Independent complex Fourier representation and per-trajectory statistics."""
from dataclasses import dataclass
import math

import numpy as np

from ledger import check

NAMES = ("energy", "enstrophy", "palinstrophy", "high_Z_fraction", "flatness", "abs_peak")
FLOOR = 1.e-30


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def relative(a, b):
    norm = np.linalg.norm(b)
    if norm == 0:
        raise ValueError("Missing or zero reference norm")
    return float(np.linalg.norm(a-b)/norm)


def mean_window(x):
    """Trapezoidal mean on equally spaced samples including both end points."""
    if len(x) < 2:
        raise ValueError("Need both endpoints")
    return (.5*(x[0]+x[-1])+x[1:-1].sum(axis=0))/(len(x)-1)


@dataclass
class Stats:
    spectrum: np.ndarray    # [energy/enstrophy, shell 1 ... N/2]
    scalar: np.ndarray      # mean of per-snapshot global statistics
    halves: np.ndarray      # [first/second, energy/enstrophy, shell]
    scalar_halves: np.ndarray
    max_vort: float
    first: np.ndarray       # first future full Fourier field
    initial: np.ndarray


class Grid:
    def __init__(self, n, cells):
        self.n, self.half = n, n//2
        self.k = np.concatenate((np.arange(n//2), np.arange(-n//2, 0)))
        self.q = (self.k[:, None]**2+self.k[None, :]**2).astype(float)
        self.iq = np.divide(1., self.q, out=np.zeros_like(self.q), where=self.q > 0)
        self.g = np.exp(-self.q*(2*math.pi*cells/n)**2/24)
        self.g[0, 0] = 0
        self.g[n//2] = self.g[:, n//2] = 0
        # Consecutive sums of sorted full-grid radii. No half-plane multiplicity.
        self.rad = np.floor(.5+np.sqrt(self.q)).astype(int)
        bins = self.rad.ravel()
        self.order = np.argsort(bins, kind="stable")
        self.radii, self.starts = np.unique(bins[self.order], return_index=True)
        self.bands = int(bins.max()+1)

    def reference(self, raw):
        """Raw observations are [time,x,y], unlike archived wavenumbers [time,y,x]."""
        t, n, m = raw.shape
        check(n == m and n > self.n, "Expected a finer square grid")
        modes = np.empty((t, self.n, self.n), dtype=np.complex128)
        ix, iy = self.k[None, :] % n, self.k[:, None] % n
        for low in range(0, t, 8):
            v = np.asarray(raw[low:low+8], dtype=np.float64)
            check(np.isfinite(v).all(), "Invalid reference field")
            ft = np.fft.fft2(v)
            modes[low:low+8] = ft[:, ix, iy]*(self.g/(n*n))
        return modes

    def unpack(self, stored):
        check(stored.ndim == 3 and stored.shape[1:] == (self.n, self.half+1),
              "Wrong Fourier axes")
        tail = stored[:, (-self.k) % self.n, self.half-1:0:-1].conj()
        return np.concatenate((stored, tail), axis=-1)

    def totals(self, x):
        z = .5*(x.real**2+x.imag**2)
        z[:, 0, 0] = 0.
        return np.stack([(z*self.iq).sum((1, 2)), z.sum((1, 2))], axis=-1)

    def snapshots(self, x):
        check(np.isfinite(x).all(), "Invalid successful forecast")
        z = .5*(x.real**2+x.imag**2)
        z[:, 0, 0] = 0.
        e = z*self.iq
        bands = np.zeros((len(x), 2, self.bands))
        for i, quantity in enumerate((e, z)):
            ordered = quantity.reshape(len(x), -1)[:, self.order]
            bands[:, i, self.radii] = np.add.reduceat(ordered, self.starts, axis=1)
        energy, enstrophy = e.sum((1, 2)), z.sum((1, 2))
        check(np.min(enstrophy) > 0, "Unexpected zero field")
        pal = (z*self.q).sum((1, 2))
        high = bands[:, 1, 1+self.n//4:].sum(axis=1)/enstrophy
        spatial = np.fft.ifft2(x, norm="forward").real
        squared = spatial*spatial
        flat = (squared*squared).mean((1, 2))/squared.mean((1, 2))**2
        peak = np.max(np.abs(spatial), axis=(1, 2))
        scalar = np.stack((energy, enstrophy, pal, high, flat, peak), axis=1)
        return bands[:, :, 1:1+self.half], scalar

    def summarize(self, x, burn):
        spec, glob = self.snapshots(x[burn:])
        check(len(spec) % 2 == 1 and len(spec) >= 3, "Unequal half windows")
        split = len(spec)//2
        def halves(values):
            return np.stack([mean_window(values[:split+1]), mean_window(values[split:])])
        return Stats(mean_window(spec), mean_window(glob), halves(spec), halves(glob),
                     float(np.max(glob[:, -1])), x[1].copy(), x[0].copy())

    def inspect(self, stored, ref, rec, k):
        """Inspect only scheduled outputs. A step-level failure invalidates its whole suffix."""
        failed = int(rec["failed_step"])
        cut = (failed+k-1)//k if failed else len(stored)
        valid = stored[:cut]
        check(len(valid) > 0 and np.isfinite(valid).all(), "Non-finite pre-failure sample")
        check(np.max(np.abs(valid)) <= 1.e4, "Peak exceeds limit on a valid sample")
        h = self.half
        forbidden = float(max(np.abs(valid[:, 0, 0]).max(), np.abs(valid[:, h]).max(),
                              np.abs(valid[:, :, h]).max()))
        hermitian = float(np.max(abs(valid[:, :, 0]-valid[:, (-self.k) % self.n, 0].conj())))
        check(forbidden < 1e-10, "Mean or Nyquist contamination")
        x = self.unpack(valid)
        init_err = relative(x[0], ref.initial)
        check(init_err < 1e-12, "Wrong projection or starting field")
        total = self.totals(x)
        ratios = total/total[0]
        check((ratios <= 100).all() and (ratios > 0).all(), "Invalid good sample budget")
        suffix = stored[cut:]
        suffix_zero = int(not np.any(suffix)) if len(suffix) else ""
        # Only a censored archive remains for a failed member. A zero witness
        # supports the censoring time, but cannot recover the instability itself.
        witness = ""
        if failed:
            frame = suffix[0]
            if not np.isfinite(frame).all():
                witness = "nonfinite"
            elif not np.any(frame):
                witness = "zero"
            elif np.max(abs(frame)) > 1.e4:
                witness = "peak"
            elif (self.totals(self.unpack(suffix[:1]))[0] > 100*total[0]).any():
                witness = "energy_or_enstrophy"
            else:
                witness = "monitor_only"
        diagnostics = dict(first_bad_H=cut if failed else "", sampled_witness=witness,
                           suffix_zero=suffix_zero,
                           init_rel=init_err, forbidden=forbidden, hermitian=hermitian,
                           valid_peak=float(np.max(abs(valid))), max_E_ratio=ratios[:, 0].max(),
                           max_Z_ratio=ratios[:, 1].max())
        return (None if failed else x), diagnostics

    def errors(self, a, b):
        res = spectrum_error(a.spectrum, b.spectrum)
        diff = a.first-b.first
        norms = self.totals(np.stack((diff, b.first)))
        res["velocity_H"], res["vorticity_H"] = np.sqrt(norms[0]/norms[1])
        res["cc_H"] = np.vdot(a.first, b.first).real/(np.linalg.norm(a.first)*np.linalg.norm(b.first))
        d1, d2 = (spectrum_error(a.halves[i], b.halves[i])["log_E"] for i in range(2))
        res.update(early_log_E=d1, late_log_E=d2, change_log_E=d2-d1)
        for i, key in enumerate(NAMES):
            res[key] = a.scalar[i]
            res[key+"_bias"] = a.scalar[i]/b.scalar[i]-1 if b.scalar[i] else ""
            early, late = b.scalar_halves[:, i]
            if early and late:
                res[key+"_bias_change"] = a.scalar_halves[1, i]/late-a.scalar_halves[0, i]/early
            else:
                res[key+"_bias_change"] = ""
        res["max_vorticity"] = a.max_vort
        return res


def spectrum_error(a, b):
    score = rms(np.log(np.maximum(a[0], FLOOR))-np.log(np.maximum(b[0], FLOOR)))
    return dict(log_E=float(score), rel_E=relative(a[0], b[0]), rel_Z=relative(a[1], b[1]))


def spectrum_row(tag, i, stats):
    return dict(tag=tag, trajectory=i, **{kind+str(k): v for kind, values in
                zip(("E", "Z"), stats.spectrum) for k, v in enumerate(values, start=1)})
