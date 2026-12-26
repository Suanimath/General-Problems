"""Cold restart, paired statistics, full-space scores and released-archive checks."""
import ctypes.util
import io
import json
import shutil

import numpy as np
import pytest

import audit_holdout as audit
import holdout
from solver import Grid, ft, inv, truncate
from native import Native


def field(n, seed=307):
    v = truncate(ft(np.random.default_rng(seed).normal(size=(n, n))), n)
    v[0, 0] = 0
    return v


@pytest.mark.skipif(not shutil.which("cc") or not ctypes.util.find_library("fftw3"),
                    reason="requires C compiler and FFTW3")
def test_native_restart_ab2():
    for n in (32, 64, 128):
        g = Grid(n, filtered=False)
        direct = Native(g, .000125)
        state = field(n)
        for _ in range(6):
            old, state = state, direct.advance(state)[0]
        scratch = io.BytesIO()
        np.savez(scratch, previous=old, current=state)
        expected = []
        for _ in range(10):
            state = direct.advance(state)[0]
            expected.append(state.copy())
        scratch.seek(0)
        restarted = Native(g, .000125)
        with np.load(scratch, allow_pickle=False) as saved:
            restarted.advance(saved["previous"])
            state = saved["current"]
        for check in expected:
            state = restarted.advance(state)[0]
            np.testing.assert_array_equal(check, state)


def test_score_physical_space():
    g = Grid(128)
    p = g.project(field(128))
    v = g.project(field(128, 110))
    actual = holdout.score(g, p, v)
    def uv(x):
        return inv(1j*x*g.iq*np.stack(np.broadcast_arrays(g.y,-g.x)))
    for measured, a, b in (("velocity", uv(p), uv(v)), ("vorticity", inv(p), inv(v))):
        np.testing.assert_allclose(np.linalg.norm(a-b)/np.linalg.norm(b), actual[measured],
                                   atol=1e-15, rtol=1e-13)
    np.testing.assert_allclose(np.corrcoef(inv(p).ravel(), inv(v).ravel())[0, 1], actual["cc"],
                               atol=2e-15)


def test_spectral_mean_before_norm():
    """Cancellation across times is real, and differs from averaging distances."""
    g = Grid(128)
    w = g.project(field(128))
    raw = [w*np.sqrt(a) for a in [1., 1.75, .25, 1., 1., 1.]]
    d = holdout.average_error(g, raw, [w]*6)
    assert max(d.values()) < 1e-14
    assert holdout.score(g, raw[1], w)["relative_spectrum_E"] > .74


def test_common_subset_and_directions():
    fake = []
    for budget in ("main","work"):
        for j in range(4):
            for m in audit.METHODS:
                ok = int(m != "visible" or j != 1)
                value = 1+j+int(m != "band")
                fake.append(dict(frame=j, method=m, regime=budget, ok=ok, reference="complete",
                                 status="complete" if ok else "failed", attempted=1, nominal=1,
                                 steps=1, cpu=1, wall=1, total_wall=1, reused_ngm6=0,
                                 max_filtered_cfl=0, **{k:value for k in audit.METRICS}))
    summary, pair, dx, costs, common = audit.summarize([dict(frame=j) for j in range(4)], fake)
    assert common == dict(main=[0, 2, 3], work=[0, 2, 3])
    assert all(s["n"] == 3 for s in summary)
    assert all(x["wins"] == (0 if x["metric"] == "cc" else 3) for x in pair)
    assert all(x["worst_diff"] == x["leave_one_out_max"] == -1 for x in pair)
    assert all(x["frame"] != 1 for x in dx)
    assert all(x["failed"] == int(x["method"] == "visible") for x in costs)


def test_nominal_work_and_steps():
    assert holdout.WORK == audit.WORK
    for m, n in audit.WORK.items():
        unit = audit.COUNTS[m]
        assert (n+5)*unit > 12500 >= n*unit
        assert n%5 == 0


def test_archive():
    if not all((audit.OUT/f"frame_{i:02d}"/"complete.json").exists() for i in range(20)):
        pytest.skip("twenty frame archive not yet available")
    ref, data, samples = audit.collect()
    totals = audit.runtime(ref, data, audit.summarize(ref, data)[-1])
    assert totals["n_distinct_predictions"] == 140
    assert totals["n_paired_entries"] == 160
    if not (totals["failed_references"] or totals["failed_predictions"]):
        assert len(samples) == 800
        assert totals["attempted_dns"] == 40000
        assert totals["attempted_les"] == 91100
        assert max(d["max_excess"] for d in totals["band"].values()) < 1e-11
        assert max(totals["sampled_budget"]["les"].values()) < 1e-9
        assert max(totals["sampled_budget"]["dns"].values()) < 1e-9
    path = audit.REPORT/"runtime.json"
    if path.exists():
        assert json.loads(path.read_text()) == totals


def test_derived_tables():
    import csv
    from stress import build
    if not (audit.REPORT/"runtime.json").exists():
        pytest.skip("derived holdout tables unavailable")
    ref, data, samples = audit.collect()
    summary, pairs, deltas, costs, common = audit.summarize(ref, data)
    tables = dict(reference=ref, frames=data, errors_over_time=samples, summary=summary,
                  pair_summary=pairs, paired=deltas, costs=costs)
    if (audit.REPORT/"robust_summary.csv").exists():
        tables.update(dict(zip(("robust_frames","robust_summary","time_means"), build(), strict=True)))
    for name, values in tables.items():
        if not values:
            continue
        with (audit.REPORT/(name+".csv")).open(newline="") as stream:
            actual = list(csv.DictReader(stream))
        expected = [{k:str(v) for k,v in row.items()} for row in values]
        assert actual == expected, name
    if all(len(s)==20 for s in common.values()):
        assert len(summary) == 56 and len(deltas) == 120 and len(pairs) == 42
        for r in pairs:
            assert r["wins"]+r["ties"]+r["losses"] == 20
