"""Independent ordered-pair physical-variable RK4 and second-precision comparisons."""
import argparse
from pathlib import Path

from mpmath import mp

from check import read
from run import OUT, write_data
from solver import condition, diff1, disk, q, solve


def ordered_rhs(grid, m, s, f, nu, alpha):
    coefficients = []
    for i, j in grid:
        for l, n in grid:
            k = i + l, j + n
            if k not in grid or i*n == j*l:
                continue
            c = mp.mpf(j*l - i*n) / (i*i+j*j)
            if m:
                x = -2*s*(i*l+j*n)
                c *= mp.exp(-x)*mp.fsum(x**r/mp.factorial(r) for r in range(m+1))
            coefficients.append((k, (i, j), (l, n), c))

    def rhs(w):
        result = {k: f.get(k, 0) - (alpha + nu*q(k))*w[k] for k in grid}
        for k, p, r, c in coefficients:
            result[k] += c*w[p]*w[r]
        return result
    return rhs


def rk4(w, rhs, h, steps):
    dt = h / steps
    for _ in range(steps):
        a = rhs(w)
        b = rhs({k: v + dt*a[k]/2 for k, v in w.items()})
        c = rhs({k: v + dt*b[k]/2 for k, v in w.items()})
        d = rhs({k: v + dt*c[k] for k, v in w.items()})
        w = {k: v + dt*(a[k]+2*b[k]+2*c[k]+d[k])/6 for k, v in w.items()}
    return w


def temporal():
    st = condition("phase")
    h = mp.mpf(".001")
    rows = []
    for K, m, s in [(4, 2, mp.one/8), (4, 3, mp.one/8), (8, 0, mp.zero)]:
        grid = set(disk(K))
        approx = solve(*st, K, m, s)
        target = approx.decode(approx.value(h))
        u = {k: st[0].get(k, 0) for k in grid}
        rhs = ordered_rhs(grid, m, s, *st[1:])
        last = None
        for count in (1, 2, 4):
            y = rk4(u, rhs, h, count)
            err = diff1(y, target)
            order = mp.log(last/err, 2) if last is not None else ""
            rows.append(dict(K=K, ngm=2*m, h=h, steps=count, gap=err, order=order))
            if last:
                assert abs(order - 4) < mp.mpf(".05")
            last = err
    return rows


def compare_precision(path):
    rows = []
    for table, cols in [("spectrum", ["trigger", "signed_gap", "gain", "strict_gain", "true_slack"]),
                        ("phase", ["trigger", "signed_raw", "after", "center_after", "center_trigger",
                                   "angle", "certificate", "margin", "spectrum_error"]),
                        ("radius", ["rho_L", "rho_H", "center_error", "hidden_power"]),
                        ("predictor", ["gradient", "state_error"])]:
        base, fine = read(table), read(table, path)
        for key in cols:
            errors = []
            for a, b in zip(base, fine, strict=True):
                assert all(a.get(k) == b.get(k) for k in
                           ("case", "inv_s", "ngm", "n", "mean", "method", "degree"))
                error = abs(a[key] - b[key])
                errors.append(error / abs(b[key]) if b[key] else error)
            rows.append(dict(table=table, key=key, count=len(base), max_relative=max(errors)))
            assert max(errors) < mp.mpf("1e-19")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("other", type=Path, help="Use run.py --dps 110 --out OTHER first")
    args = parser.parse_args()
    mp.dps = 55
    write_data({"precision": compare_precision(args.other), "rk4": temporal()}, OUT)
