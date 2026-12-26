"""Self-contained numerical and exact checks, including archived data."""
import csv
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest
from mpmath import mp

from identify import four
from trajectory import System, d_ngm, physical_rhs, cartesian
from waves import (CERT, P, FOUR, LOW, add, abssq, certificate, conj, det, disk,
                   frequencies, gamma, neg, q, solve, xy)
from weak import BETA, CASES, PRIMARY, tail, theory

DATA = Path(__file__).resolve().parent/"data"


def read(name):
    with (DATA/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def states(name):
    result = defaultdict(dict)
    weak = name == "weak"
    for row in read(name+"_states"):
        loc = (row["j"], int(row["b"]) if weak else float(row["eps"]), row["model"])
        key = (int(row["m"]), int(row["n"]))
        assert key not in result[loc]
        result[loc][key] = ((int(row["re60"]), int(row["im60"])) if weak
                            else complex(float(row["re"]), float(row["im"])))
    return result


def test_lattice_and_ngm():
    assert [len(disk(i)) for i in (10, 13, 17, 80, 160, 320, 640)] == [2, 3, 4, 17, 36, 71, 145]
    assert set(disk(17)) == set(FOUR)
    # Enumerate all possible output vectors in the full physical low disk.
    signed = [xy(i) for i in LOW+tuple(map(neg, LOW))]
    low = [(i, j) for i in range(-3, 4) for j in range(-3, 4) if 0 < i*i+j*j <= 10]
    for m in (2, 3):
        for k in low:
            for p in signed:
                r = add(k, neg(p))
                if r in signed:
                    coeff = -det(p, r)/(p[0]**2+p[1]**2)
                    assert coeff*d_ngm(-2*np.dot(p, r)/25, m) == 0
    assert d_ngm(1., 2) == pytest.approx(2.5/np.e)
    assert d_ngm(1., 3) == pytest.approx((2.5+1/6)/np.e)


@pytest.mark.parametrize("name", ["A1", "Q80", "Q320", "Q640"])
def test_fft_invariants_and_jacobian(name):
    s = System(name)
    rng = np.random.default_rng(5505)
    u = (rng.normal(size=s.size)+1j*rng.normal(size=s.size))/np.sqrt(s.size)
    v = u[::-1]*1j
    rhs = s.nonlinear(u)
    expected = physical_rhs(s.keys, u, 96)
    assert np.max(abs(rhs-expected)) < 2e-14
    assert abs(np.vdot(u, rhs).real) < 2e-14
    assert abs(np.vdot(u/[q(k) for k in s.keys], rhs).real) < 2e-14
    fd = (s.nonlinear(u+v)-s.nonlinear(u-v))/2
    assert np.max(abs(s.jac(u)@cartesian(v)-fd)) < 1e-14


def test_retained_and_missing_forcing():
    e = F(1, 256)
    w = frequencies()["1"]
    for model in ("a1", "static", "midpoint"):
        u, _ = solve(FOUR, e, w, model)
        assert certificate(u, e, w, model, False)["inside"] < F(1, 10**56)
        if model == "a1":
            assert certificate(u, e, w, model, True)["outside"] > 0
        u[P] = (0, 0)
        assert certificate(u, e, w, model, False)["inside"] > e


def test_archived_weak_and_certificates():
    u = states("weak")
    bounds = read("bounds")
    assert len(bounds) == len(u) == len(CASES)*len(BETA)*len(frequencies())
    certs = {}
    for row in bounds:
        j, b, name = row["j"], int(row["b"]), row["model"]
        key = (j, b, name)
        v = u[key]
        assert set(v) == set(CASES[name])
        cert = certificate(v, F(1, 2**b), frequencies()[j], name.lower(), name.startswith("Q"))
        assert cert["inside"] < F(1, 10**55)
        for label, bound in cert.items():
            assert int(row[label+"76"]) == -((-bound*CERT)//1)
        certs[key] = cert
    for b in BETA:
        e = F(1, 2**b)
        for name in CASES:
            z = u["1", b, name]
            assert {k: conj(v) for k, v in z.items()} == u["negative", b, name]
        for j, w in frequencies().items():
            assert u[j, b, "G17"] == u[j, b, "A1"]
            if j == "0":
                assert u[j, b, "A1"] == u[j, b, "static"]
            p = {k: abssq(u[j, b, k][P]) for k in CASES}
            rad = {k: certs[j, b, k]["p_bound"] for k in CASES}
            assert p["low"] == e*e
            signal = theory(w)[0]*e**4/gamma(5)
            for name in ("Q320", "A1"):
                assert abs(p[name]-e*e-signal)+rad[name] < tail(e)
            assert (3*tail(e) < signal) == (b == 18)
            for name in ("Q80", "Q160"):
                assert abs(p[name]-p["Q320"]) <= rad[name]+rad["Q320"]
            fine_gap = abs(p["Q320"]-p["A1"])
            assert (rad["Q320"]+rad["A1"])*10**9 < fine_gap
            # Exact margins against the infinite-lattice solution.
            for name in ("low", "plus", "minus", "midpoint", "static"):
                if j == "0" and name == "static":
                    continue
                assert fine_gap+rad["A1"]+2*rad["Q320"] < abs(p[name]-p["Q320"])-rad[name]


def test_orders_coefficients_and_two_frequency():
    weak = read("weak")
    assert len(weak) == len(BETA)*len(frequencies())*(len(CASES)+2)
    for r in weak:
        if r["j"] not in PRIMARY or r["model"].startswith("Q") or not r["order5"]:
            continue
        sixth = r["model"] in ("G17", "A1") or (r["j"]=="0" and r["model"]=="static")
        for key in ("order5", "order_pair"):
            assert abs(float(r[key])-(6 if sixth else 4)) < 1e-4
    for r in read("coefficients"):
        assert float(r["xp"]) > 0 > float(r["xr"])
        assert float(r["zero_condition"]) < 1
        if r["b"] == "18":
            for key in ("plus_gap", "minus_gap", "xp_gap", "xr_gap", "yhat_gap"):
                assert float(r[key]) < 1.2e-11
        if r["j"] == "equal":
            assert float(r["tau_gap"]) < 1e-36
    final = read("two")[-1]
    assert abs(float(final["midpoint"])-float(final["A5"])) < 1e-12
    assert float(final["A1"]) < 2e-13


def test_four_frequency_and_alternation():
    x = [frequencies()[j]**2 for j in PRIMARY]
    y = [theory(frequencies()[j])[0] for j in PRIMARY]
    with mp.workdps(90):
        result = four(x, y)
    a, b = gamma(13), gamma(17)
    det_formula = F(49, 50)**2*F(3, 13)*F(7, 17)*a*b*(b*b-a*a)**2*x[1]*(x[3]-x[2])
    for v in x:
        det_formula /= (v+a*a)*(v+b*b)
    assert result["determinant"] == det_formula
    assert 0 < result["lower48"] < result["upper48"] == result["lower48"]+1
    assert float(result["minimax"]) > 5*float(result["I2"])
    for row in read("four"):
        assert int(row["lower48"]) > 0
        assert float(row["bias"])+float(row["uncertainty"]) < float(row["I2"])


def test_extrapolation_trajectory_and_better_single_wave():
    samples = states("large")
    systems = {name: System(name) for _, _, name in samples}
    for (j, eps, name), spec in samples.items():
        s = systems[name]
        u = np.array([spec[k] for k in s.keys])
        d = s.linear(float(frequencies()[j]))
        residual = d*u-s.nonlinear(u)
        residual[:2] -= eps*d[:2]
        assert np.max(abs(residual)) < 5e-12
        if eps == 2 and name in ("Q320", "Q640", "A1", "minus"):
            assert np.max(abs(s.nonlinear(u)-physical_rhs(s.keys, u, 96))) < 5e-14
    for row in read("time"):
        assert float(row["pair_gap"]) < (2e-10 if float(row["end"]) == 84 else 5e-13)
    large = {(r["j"], r["model"]): r for r in read("large") if float(r["eps"]) == 2.}
    assert float(large["0", "minus"]["err_pair"]) < float(large["0", "A1"]["err_pair"])/8
    assert float(large["3", "minus"]["err_pair"]) > float(large["3", "A1"]["err_pair"])


def test_followup_series_sign_and_enclosure():
    from series import differences, enclosure
    rows = {r["j"]: r for r in read("series")}
    for row in rows.values():
        assert differences(F(row["w_exact"])) == (F(row["p6_exact"]), F(row["r6_exact"]))
    assert F(rows["left"]["p6_exact"]) > 0 > F(rows["right"]["p6_exact"])
    lo, hi = F(rows["left"]["w_exact"]), F(rows["right"]["w_exact"])
    assert lo < hi and hi-lo < F(1, 10**16)
    for ref, row in zip(enclosure(lo, hi), read("enclosure"), strict=True):
        assert ref["center_exact"] == row["center_exact"]
        assert ref["radius_exact"] == row["radius_exact"]
        assert F(row["center_exact"])+F(row["radius_exact"]) < F(-1, 1000)
    for row in read("cancellation"):
        if row["order5"]:
            assert abs(float(row["order5"])-8) < .002
            assert abs(float(row["order_pair"])-6) < .0001
        assert float(row["radius_ratio"]) < .0002


def test_rebuild_exact_tables():
    from tempfile import TemporaryDirectory
    import weak
    import series
    with TemporaryDirectory(dir=DATA.parent) as temp, mp.workdps(90):
        target = Path(temp)
        weak.run(target)
        series.run(target)
        tables = list(target.glob("*.csv"))
        assert len(tables) == 10
        for file in tables:
            assert file.read_bytes() == (DATA/file.name).read_bytes(), file.name


def test_archive_time_means():
    series = defaultdict(list)
    def loc(row):
        return tuple(row[k] for k in ("j", "eps", "model", "end", "rtol"))
    for row in read("time_states"):
        sample = series[loc(row)]
        assert int(row["sample"]) == len(sample)
        sample.append([complex(float(row["pre"]), float(row["pim"])),
                       complex(float(row["rre"]), float(row["rim"]))])
    records = read("time")
    assert len(series) == len(records) == 42
    weights = np.exp(-2*np.array([5, 10])/25)/[5, 10]
    for row in records:
        u = np.array(series[loc(row)])
        assert u.shape == (129, 2)
        values = [float(row["y5"]), float(row["y10"])]
        # Same contiguous sample axis as the solver and a second, compensated sum.
        avg = weights*np.trapezoid(abs(u.T.copy())**2, dx=1/128, axis=1)
        sums = [math.fsum([abs(x[0])**2/2, abs(x[-1])**2/2]+list(abs(x[1:-1])**2))
                for x in u.T]
        assert np.allclose(avg, values, atol=0, rtol=2e-15)
        assert np.allclose(weights*sums/128, values, atol=0, rtol=2e-15)
