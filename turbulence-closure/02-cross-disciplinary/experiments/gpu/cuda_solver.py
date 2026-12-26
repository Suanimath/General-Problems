"""FP64 CUDA version of the fixed Case 1 E1 solver. No CPU fallback."""
from pathlib import Path
import sys

import torch

ROLLOUT = Path(__file__).resolve().parents[1] / "rollout"
sys.path.insert(0, str(ROLLOUT))
from solver import Operator


def device(array):
    return torch.as_tensor(array, device="cuda")


def truncate(v, n):
    """Keep both signs of ky, excluding both Nyquist lines, also when padding."""
    m = min(n, v.shape[-2]) // 2
    out = v.new_zeros((*v.shape[:-2], n, n // 2 + 1))
    out[..., :m, :m] = v[..., :m, :m]
    out[..., 1-m:, :m] = v[..., 1-m:, :m]
    return out


def positive_denominator(x):
    return torch.where(x > 0, x, 1.)


class Products:
    def __init__(self, source):
        self.mult = device(source.mult)
        self.n, self.pad = source.grid.n, source.grid.pad
        self.ops = source.ops

    def __call__(self, w):
        padded = truncate(self.mult * w, self.pad)
        d = torch.fft.irfft2(padded, norm="forward")
        extra = None
        for r, (sa, sb, reuse, weights) in enumerate(self.ops):
            a, b = d[sa], d[sb]
            if reuse:
                b = -(b[:-2] + b[2:])
            if r == 0:
                adv = a[0] * b[1] - a[1] * b[0]
            else:
                for j, coef in enumerate(weights):
                    term = coef * (a[j] * b[j+1] - a[j+1] * b[j])
                    extra = term if extra is None else extra + term
        v = adv if extra is None else torch.stack((adv, extra))
        z = truncate(torch.fft.rfft2(v, norm="forward"), self.n)
        z[..., 0, 0].zero_()
        return (z, None) if extra is None else (z[0], z[1])


class Band:
    def __init__(self, source):
        self.n, self.ext, self.pad = source.g.n, source.ext.n, source.ext.pad
        self.pe = Products(source.pe)
        self.limit, self.lam = source.limit, source.lam
        self.weights, self.iq = device(source.g.sqweights), device(source.g.iq)
        for key in ("vfactor", "riesz", "back", "b6", "b7", "mweight", "rho", "rate"):
            setattr(self, key, device(getattr(source, key)))
        self.stats = self.iq.new_zeros(3)  # triggers, caps, worst violation

    def extension(self, raw):
        a = torch.fft.irfft2(truncate(self.riesz * raw, self.pad), norm="forward")
        norm2 = a[0].square() + a[1].square()
        scale = self.lam * norm2.mean()
        mask = scale / positive_denominator(norm2 + scale)
        fb = truncate(torch.fft.rfft2(a * mask, norm="forward"), self.ext)
        return (self.back * fb).sum(0) / positive_denominator(mask.square().mean())

    def __call__(self, raw):
        mag = self.weights * raw.abs().square()
        e = mag * self.iq
        b6, b7 = (e * self.b6).sum(), (e * self.b7).sum()
        m = (e * self.mweight).sum()
        den = positive_denominator(m)
        mu = (1.75 * (b7/den).square() / ((b6-b7)/den).clamp_min(1/64)).clamp_max(.75)
        mu = torch.where((m > 0) & (b7 > 0), mu, 0.)
        first, _ = self.pe(truncate(raw, self.ext) + 1.5 * self.extension(raw))
        other, _ = self.pe(truncate(raw * self.vfactor, self.ext))
        total = truncate(first + mu * other, self.n)
        a = (self.rho * mag).sum()
        b = (self.rate * mag).sum()

        def moments(rhs):
            cross = self.weights * (raw.real * rhs.real + raw.imag * rhs.imag)
            return (cross * self.iq).sum(), cross.sum()

        energy, z = moments(total)
        nu = torch.maximum(z / positive_denominator(b),
                           (self.limit*energy-z) / positive_denominator(self.limit*a-b))
        nu = torch.where(b > 0, nu.clamp_min(0.), 0.)
        corrected = total - nu * self.rate * raw
        ep, zp = moments(corrected)
        self.last = torch.stack((mu, nu, energy, z, ep, zp, zp-self.limit*ep))
        self.stats[0].add_(nu > 0)
        self.stats[1].add_(mu == .75)
        self.stats[2].copy_(torch.maximum(self.stats[2], torch.maximum(zp, ep-zp/self.limit)))
        return corrected

    def diagnostics(self):
        keys = ("mu", "nu", "input_E", "input_Z", "output_E", "output_Z", "slack")
        return dict(zip(keys, self.last.tolist()))


class CudaStepper:
    """Replay one step with stable input/history addresses on a non-default stream."""
    def __init__(self, grid, method, dt, initial, graph=True):
        if method not in ("dns", "ngm4", "ngm6", "visible", "band"):
            raise ValueError(method)
        self.dt, self.method = dt, method
        source = Operator(grid, method)
        self.products = Products(source.products)
        self.band = Band(source.ring) if method == "band" else None
        self.gauss, self.force = device(grid.g), device(grid.force)
        self.lhs = device(1 + dt*(grid.drag + .5*grid.nu*grid.q))
        self.rhs = device(1 - .5*dt*grid.nu*grid.q)
        self.w = device(initial)
        if self.w.dtype != torch.complex128 or self.w.shape != grid.shape:
            raise ValueError("expected a complex128 Fourier field of the requested size")
        self.prev = torch.zeros_like(self.w)
        self.count = torch.zeros((), device="cuda", dtype=torch.int64)
        self.failed = torch.zeros_like(self.count)
        self.peak = self.w.abs().amax()
        self.graph = None
        if graph:
            stream = torch.cuda.current_stream()
            if stream == torch.cuda.default_stream():
                raise RuntimeError("call CudaStepper inside a non-default CUDA stream")
            for _ in range(3):
                self._advance(False)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._advance(False)
            # Keep graph outputs alive even while the first step runs eagerly.
            self.captured = self.result
            self.w.copy_(device(initial))
            self.prev.zero_()
            self.count.zero_()
            self.failed.zero_()
            self.peak.copy_(self.w.abs().amax())
            if self.band:
                self.captured_last = self.band.last
                self.band.stats.zero_()

    def _advance(self, first):
        adv, sgs = self.products(self.w)
        if self.method == "visible":
            sgs = self.gauss * self.products(self.w / self.gauss)[0] - adv
        elif self.band:
            sgs = self.gauss * self.band(self.w / self.gauss) - adv
        nonlinear = adv if first else 1.5*adv - .5*self.prev
        if sgs is not None:
            nonlinear = nonlinear + sgs
        new = (self.rhs*self.w + self.dt*(nonlinear + self.force)) / self.lhs
        self.prev.copy_(adv)
        self.w.copy_(new)
        self.result = (new, nonlinear, adv, sgs)
        self.count.add_(1)
        peak = new.abs().amax()
        self.peak.copy_(torch.maximum(self.peak, peak))
        failed = (~torch.isfinite(peak)) | (peak > 1e4)
        self.failed.copy_(torch.where(failed & (self.failed == 0), self.count, self.failed))

    def advance(self, first=False):
        if first or self.graph is None:
            self._advance(first)
        else:
            self.graph.replay()
            self.result = self.captured
            if self.band:
                self.band.last = self.captured_last
        return self.w
