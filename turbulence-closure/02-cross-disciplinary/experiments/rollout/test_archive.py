"""Archive checks require only the logged CSV/JSON and no flow snapshots."""
import json
from pathlib import Path

import numpy as np

from budget_run import cost, schedule
from compare import rows

DATA = Path(__file__).resolve().parent/"data"
METHODS = ("bare", "visible", "ngm4", "ngm6", "ring0", "ring1", "band")


def test_same_les_input_and_stable_history():
    main = [r for r in rows("summary.csv") if r["label"].endswith("_main")]
    assert {r["label"] for r in main} == {name+"_main" for name in METHODS}
    initial = []
    for r in main:
        label = r["label"]
        meta = json.loads((DATA/(label+".json")).read_text())
        assert meta["attempted"] == meta["steps"] == 10000
        assert meta["status"] == "complete"
        history = rows(label+"_history.csv")
        assert len(history) == 101
        initial.append((history[0]["energy"], history[0]["enstrophy"]))
        assert float(r["max_cfl"]) < .1
        assert float(r["absmax_E_resolved"]) < 1e-11
        assert float(r["absmax_Z_resolved"]) < 1e-11
        for t in history[1:]:
            for name in ("E", "Z"):
                component = lambda k: float(t[name+"_"+k])
                rhs = (component("nl_step")+component("injection")
                       -component("drag")-component("visc"))
                assert abs(component("dt")-rhs) < 1e-9
                assert abs(component("dt")-rhs-component("defect")) < 1e-12
    assert len(set(initial)) == 1


def test_spectral_sums_and_comparisons():
    archive = {m["label"]: rows(m["label"]+"_spectra.csv") for m in rows("summary.csv")}
    records = rows("comparison.csv")
    def spec(label):
        return {round(float(r["t"]), 9): np.array([[float(r[p+str(k)]) for k in range(1, 65)]
                                                   for p in ("E", "Z")]) for r in archive[label]}
    fields = {label: spec(label) for label in archive}
    for row in records:
        time = round(float(row["t"]), 9)
        a, b = fields[row["reference"]][time], fields[row["model"]][time]
        expected = np.linalg.norm(a-b, axis=1)/np.linalg.norm(a, axis=1)
        assert np.allclose(expected, [float(row["E_spectrum"]), float(row["Z_spectrum"])],
                           atol=1e-15, rtol=1e-11)
        assert -1-1e-13 < float(row["cc"]) < 1+1e-13
    assert any(r["reference"]=="dns_ref1024long" and float(r["t"]) == .25 for r in records)
    for row in rows("windows.csv"):
        a, b = fields[row["reference"]], fields[row["model"]]
        ts = sorted(t for t in a.keys() & b.keys() if t <= float(row["end"]))
        assert len(ts) == int(row["samples"])
        ref, trial = (np.trapezoid([v[t] for t in ts], x=ts, axis=0) for v in (a, b))
        expected = np.linalg.norm(ref-trial, axis=1)/np.linalg.norm(ref, axis=1)
        assert np.allclose(expected, [float(row["E_mean"]), float(row["Z_mean"])],
                           atol=1e-15, rtol=1e-11)


def test_work_and_constraints():
    for row in rows("work_cost.csv"):
        name = row["method"]
        assert 24800 <= float(row["work"]) <= 25000
        assert int(row["steps"]) == schedule(name)
        assert np.isclose(float(row["work"]), schedule(name)*cost(name))
    for name in ("ring1", "band"):
        for tag in ("main", "half", "ab2", "work"):
            meta = json.loads((DATA/(name+"_"+tag+".json")).read_text())
            assert meta["checked"] == meta["steps"]
            assert meta["max_moment_excess"] < 1e-12
            for r in rows(name+"_"+tag+"_constraints.csv"):
                assert 0 <= float(r["mu"]) <= .75
                assert float(r["nu"]) >= 0
                assert float(r["output_Z"]) <= 1e-12
                assert float(r["slack"]) > -1e-9


def test_reference_and_les_precision():
    records = {(row["reference"], row["model"], round(float(row["t"]), 7)): row
               for row in rows("comparison.csv")}
    same = records["dns_ref1024", "dns_ref1024long", .05]
    assert float(same["vorticity"]) < 1e-11
    smaller = records["dns_ref1024", "dns_ref1024half", .05]
    assert float(smaller["vorticity"]) < 1e-4
    for kind in METHODS:
        ref = records["dns_ref1024long", kind+"_main", .25]
        assert float(ref["cc"]) > .9


def test_logged_shift_diagnostics():
    values = rows("shift_operators.csv")
    assert {int(r["j"]) for r in values} == set(range(1,17))
    for r in values:
        if r["method"]!="band" or r["j"]=="16":
            assert max(float(r[k]) for k in ("total","closure")) < 1e-11
    responses = rows("shift_rollout.csv")
    assert len({r["train_reference_id"] for r in responses}) == 1
    for r in responses:
        if r["method"]!="band" or r["j"]=="16":
            assert float(r["defect_vorticity"]) < 1e-11
        if r["j"]=="0":
            original = next(x for x in rows("windows.csv") if
                         x["model"]==r["method"]+"_main" and x["reference"]=="dns_ref1024long")
            for key in ("E","Z"):
                assert abs(float(original[key+"_mean"])-float(r["mean_"+key])) < 1e-14
