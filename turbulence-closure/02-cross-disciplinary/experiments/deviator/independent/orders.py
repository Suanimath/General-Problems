"""Check roundoff-sensitive ranks in both physical and prescribed summation orders."""
from scipy import fft

from recount import bind, reserve
import reserve_audit as prior
from sweep_fields import errors, SCALARS
from audit_sweep import ATOL, RTOL

np, check = reserve.np, reserve.check


def half_plane(grid, raw):
    """One trajectory at a time. Use the declared real FFT layout for the second path."""
    n, k = grid.n, grid.k
    x = np.stack([grid.fingerprint_input(sample) for sample in raw])
    q = np.add.outer(np.minimum(np.arange(n), n-np.arange(n))**2, np.arange(k+1)**2)
    index = np.floor(np.sqrt(q)+.5).astype(int)
    group = (index+grid.count*np.arange(len(x))[:, None, None]).ravel()
    inv = np.reciprocal(np.where(q == 0, np.inf, q))
    z = np.square(abs(x))
    z[..., 0] /= 2
    e, v = [np.bincount(group, weights=u.ravel()).reshape(len(x), grid.count) for u in (z*inv, z)]
    energy, enstrophy = e.sum(-1), v.sum(-1)
    high = v[:, 1+n//4:].sum(-1)/enstrophy
    pal = (q*z).sum(axis=(-2, -1))
    square = fft.irfft2(x, norm="forward", workers=1)**2
    flat = (square*square).mean(axis=(-2, -1))/(4*enstrophy*enstrophy)
    maximum = np.sqrt(square.max(axis=(-2, -1)))
    return np.stack((e, v), axis=1), np.column_stack((energy, enstrophy, pal, high, flat, maximum)), x[1].copy()


def trapezoids(x, case, active):
    """The published pass adds endpoints outside the sum of the interior."""
    a, b = case.burn, case.horizon
    m = (a+b)//2
    out = np.full((case.count, 3, *x.shape[2:]), np.nan)
    for t, (left, right) in enumerate(((a, b), (a, m), (m, b))):
        part = x[left:right+1, active]
        out[active, t] = (.5*part[0]+np.add.reduce(part[1:-1], 0)+.5*part[-1])/(right-left)
    return out


def magnitude(x):
    """Squared norm with the zero column counted once, all other columns twice."""
    zero = x[:, 0]
    return (zero.real**2+zero.imag**2).sum()+2*np.vdot(x[:, 1:], x[:, 1:]).real


def ordered_errors(source, reference, k):
    # Leave the signed bias and correlation checks to the physical-space path.
    vals = errors(source, reference, k)
    a, b = [u["spectrum"][:, 0, :, 1:1+k] for u in (source, reference)]
    for key, row in zip(("d_E", "d_Z"),
                        (np.linalg.norm(a-b, axis=-1)/np.linalg.norm(b, axis=-1)).T):
        vals[key] = row
    for i, key in enumerate(SCALARS):
        x, y = source["moments"][:, :, i], reference["moments"][:, :, i]
        vals[key+"_abs"] = abs(x[:, 0]/y[:, 0]-1.)
        vals[key+"_drift_abs"] = abs((x[:, 2]-x[:, 1])-(y[:, 2]-y[:, 1]))/y[:, 0]
    return vals


class Orders:
    """A full-plane check of all floats, and deterministic half-plane ranking before seeing any scores."""
    def __init__(self, labels):
        self.labels = ("public", *labels)
        self.data = {}
        self.worst = {}

    def source(self, case, grid, stream, *args):
        public = []

        def capture():
            for i, raw in stream:
                public.append(half_plane(grid, raw))
                yield i, raw

        result = prior.source(case, grid, capture(), *args)
        self.shells, self.moments, self.first = [np.stack(items, axis=axis)
            for items, axis in zip(zip(*public, strict=True), (1, 1, 0), strict=True)]
        return result

    def verify(self, key, x, y):
        check(np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True), ("reduction orders disagree", key))
        diff = abs(x-y)
        self.worst[key] = max(self.worst.get(key, 0.), float(np.max(diff[np.isfinite(diff)], initial=0.)))

    def reduce(self, case, grid, s, m, one, actual, failed):
        raw = prior.reduce(case, grid, s, m, one, actual, failed)
        label = self.labels[len(self.data)]
        if label == "public":
            s, m, first = self.shells, self.moments, self.first
        else:
            first = np.zeros_like(self.first)
            first[:, grid.signed, :grid.k] = one[:, :, grid.k-1:]
        active = ~failed
        short = raw["first"].copy()
        for i in np.flatnonzero(active):
            short[i, 0] = np.sqrt(magnitude(first[i]-self.first[i])/magnitude(self.first[i]))
        two = dict(spectrum=trapezoids(s, case, active), moments=trapezoids(m, case, active), first=short)
        for name, a in two.items():
            self.verify(name, raw[name], a)
        self.data[label] = two
        return raw

    def marginal(self, case, raw, *args):
        self.physical, tables = prior.marginal(case, raw, *args)
        check(list(raw) == list(self.data), "reordered trajectories")
        self.native = {tag: ordered_errors(item, self.data["public"], case.n//2)
                       for tag, item in self.data.items()}
        for tag, values in self.physical.items():
            for key, a in values.items():
                self.verify("scores", a, self.native[tag][key])
        # Independent full-plane floats still checked in statistics.npz, scores,
        # bands, pooled and means. All paired reductions use prescribed arithmetic.
        return self.native, tables

    def compute(self, args, stream, seal, side):
        call = bind(prior.recompute, source=self.source, reduce=self.reduce, marginal=self.marginal)
        result, tables, data = call(*args, stream, seal, side)
        changes = []
        for row in tables["pairs"]:
            a, b, metric = (row[name] for name in ("tag", "base", "metric"))
            x, y = [values[b][metric]-values[a][metric] for values in (self.physical, self.native)]
            different = np.isfinite(x) & (np.sign(x) != np.sign(y))
            if different.any():
                changes.append(dict(pair=[a, b], metric=metric, tracks=np.flatnonzero(different).tolist(),
                    full=x[different].tolist(), half=y[different].tolist()))
        case, _, _, _, cfg, jobs, cost, failed = args[:8]
        scores = {tag: self.physical[tag] for tag in jobs}
        vs = prior.contrasts(case, cfg["primary"], scores, failed, cost, np.ones(case.count, bool))
        raw_pass = prior.registration(vs)
        primary_changed = any(vs[tag]["meets_joint"] != result["primary_vs"][tag]["meets_joint"]
                              for tag in reserve.CONTROLS)
        result["reduction_order"] = dict(max_abs=self.worst, changed_pairs=len(changes), changes=changes,
            full_controls={tag: vs[tag] for tag in reserve.CONTROLS}, full_both_pass=raw_pass,
            primary_changed=primary_changed)
        return result, tables, data
