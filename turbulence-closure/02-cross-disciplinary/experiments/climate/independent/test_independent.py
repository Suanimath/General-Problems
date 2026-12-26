"""No measured data: trigonometric fields, random arrays and generated ledgers."""
from dataclasses import asdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from audit import (binomial, contrasts, forecast, references, weights)
from ledger import (FROZEN, HERE, WINDOWS, Window, H, array_sha, extract_tracks, roster,
                    sha, verify_costs, verify_seal, work_per_interval)
from spectra import Grid, mean_window, spectrum_error


def test_modes_and_axes():
    n, m = 16, 64
    x, y = np.meshgrid(np.arange(m)*2*np.pi/m, np.arange(m)*2*np.pi/m, indexing="ij")
    # DC, both Nyquists and the highest frequency must be discarded.
    raw = (7+2*np.cos(3*x-2*y)+np.sin(3*y)+.4*np.cos(7*x+7*y)
           +np.cos(8*x)+np.sin(8*y)+np.cos(10*x+y))
    grid = Grid(n, 2)
    w = grid.reference(raw[None])[0]
    expected = np.zeros_like(w)
    expected[-2, 3] = expected[2, -3] = np.exp(-13*(4*np.pi/n)**2/24)
    expected[3, 0] = -.5j*np.exp(-9*(4*np.pi/n)**2/24)
    expected[-3, 0] = expected[3, 0].conjugate()
    expected[-7, -7] = expected[7, 7] = .2*np.exp(-98*(4*np.pi/n)**2/24)
    np.testing.assert_allclose(w, expected, atol=1.e-15)
    np.testing.assert_allclose(grid.unpack(expected[None, :, :9])[0], expected, atol=1.e-15)
    shells, stats = grid.snapshots(w[None])
    z3, z4, corner = (abs(expected[k])**2 for k in ((3, 0), (2, -3), (7, 7)))
    np.testing.assert_allclose(shells[0, :, 2:4], [[z3/9, z4/13], [z3, z4]])
    np.testing.assert_allclose(shells[0, 1].sum(), z3+z4)
    np.testing.assert_allclose(stats[0, :3], [z3/9+z4/13+corner/98,
                                             z3+z4+corner, z3*9+z4*13+corner*98])
    np.testing.assert_allclose(stats[0, 3], corner/(corner+z3+z4), rtol=2.e-12)


def test_single_sinusoid_and_trapezoids():
    grid = Grid(16, 3)
    v = np.zeros((7, 16, 16), complex)
    v[:, 0, 5] = v[:, 0, -5] = np.arange(1, 8)
    s = grid.summarize(v, 2)
    expected = (3**2+2*(4**2+5**2+6**2)+7**2)/8
    np.testing.assert_allclose(s.spectrum[:, 4], [expected/25, expected])
    np.testing.assert_allclose(s.scalar[:5], [expected/25, expected, expected*25, 1., 1.5])
    np.testing.assert_allclose(s.halves[:, 1, 4], [16.5, 36.5])
    np.testing.assert_allclose(s.max_vort, 14.)
    np.testing.assert_allclose(mean_window(np.array([1., 2., 9.])), 3.5)
    # Isolate the log floor independently of a spatial transform.
    a = np.array([[0., 1.], [2., 3.]])
    b = np.array([[1e-28, 1.], [2., 3.]])
    np.testing.assert_allclose(spectrum_error(a, b)["log_E"], np.log(100)/np.sqrt(2))


def toy_case():
    w = Window("stress64", 16, 2, 0, 6, 2, 3, 4)
    g = Grid(w.n, w.cells)
    raw = np.random.default_rng(13).normal(size=(3, 7, 32, 32))
    # Independently use real transforms on transposed observations for the forecast.
    full = np.fft.rfft2(raw.swapaxes(-1, -2), norm="forward")
    broad = np.zeros((7, 3, 16, 9), complex)
    broad[:, :, :8, :8] = full[:, :, :8, :8].swapaxes(0, 1)
    broad[:, :, -7:, :8] = full[:, :, -7:, :8].swapaxes(0, 1)
    broad[:, :, 0, 0] = 0.
    square = np.arange(9)**2+(np.fft.fftfreq(16)*16)[:, None]**2
    broad *= np.exp(-square*(np.pi/4)**2/24)
    logs = [dict(steps_done=24, failed_step=0, peak=2., rescales=0, min_factor=1.,
                 capped_stages=0, gap=0., input=array_sha(broad[0, i]),
                 raw=array_sha(raw[i, 0])) for i in range(3)]
    refs, _, _ = references(w, g, raw, logs)
    return w, g, broad, logs, refs


def test_failed_suffix_and_conditional_accuracy():
    w, g, y, logs, refs = toy_case()
    y[1:, :2] *= 1.2
    y[2:, 2] = 0.
    logs[2].update(failed_step=5, steps_done=5)
    outcomes, data, means, result = forecast(w, g, roster(w)["ngm6"], y, logs, refs)
    assert outcomes[-1] is None and len(means) == 2 and result["alive"] == 2
    assert data[-1]["first_bad_H"] == 2 and data[-1]["failure_H"] == 1.25
    assert data[-1]["suffix_zero"] == 1 and "log_E" not in data[-1]
    assert data[-1]["sampled_witness"] == "zero" and result["masked_at_failure"] == 1
    np.testing.assert_allclose(result["vorticity_H"], .2)
    np.testing.assert_allclose(result["velocity_H"], .2)
    np.testing.assert_allclose(result["log_E"], 2*np.log(1.2))
    np.testing.assert_allclose(result["ensemble_rel_Z"], .44)
    y[2:, 2] = np.nan
    result2 = forecast(w, g, roster(w)["ngm6"], y, logs, refs)[-1]
    assert result2["log_E"] == result["log_E"] and result2["suffix_nonzero"] == 1
    y[1, 2] = np.nan
    with pytest.raises(ValueError, match="pre-failure"):
        forecast(w, g, roster(w)["ngm6"], y, logs, refs)


def test_corrupt_success_and_aggregate_order():
    w, g, y, logs, refs = toy_case()
    y[1:, 0] *= .5
    y[1:, 1] *= 1.5
    _, _, _, result = forecast(w, g, roster(w)["ngm6"], y, logs, refs)
    assert not math.isclose(result["ensemble_log_E"], result["log_E"])
    y[3, 1] *= 100
    with pytest.raises(ValueError, match="sample budget"):
        forecast(w, g, roster(w)["ngm6"], y, logs, refs)
    y[3, 1, 2, 2] = 1.e5
    with pytest.raises(ValueError, match="exceeds"):
        forecast(w, g, roster(w)["ngm6"], y, logs, refs)


def test_paired_costs_and_mixed_survival():
    def values(xs):
        return [None if x is None else dict(log_E=x, rel_E=x/2, rel_Z=x/3) for x in xs]
    outcomes = {"fast": values([2, 0, None, 1, None]), "ngm6": values([1, 2, 1, None, None])}
    keys = ("wall_s", "device_s", "fft_units", "planned_s", "inclusive_s")
    costs = {tag: dict(native=64, **dict.fromkeys(keys, 1.)) for tag in outcomes}
    costs["fast"]["device_s"] = 1.01
    v = contrasts(WINDOWS["steady64"], outcomes, costs)[0]
    assert v["primary"] == 1 and v["common"] == 2 and v["complete_pair"] == 0
    assert v["wins"] == v["losses"] == 1 and v["ties"] == 0
    assert v["only_candidate_failed"] == v["only_comparator_failed"] == v["both_failed"] == 1
    assert v["within_budget"] == 0 and v["log_E_gain"] == .5 and v["exact_p"] == 1
    assert v["low_log_E"] == -1 and v["high_log_E"] == 2
    assert binomial(0, 6) == 1/32 and binomial(0, 0) == 1
    outcomes["fast"] = [None]*5
    v = contrasts(WINDOWS["steady64"], outcomes, costs)[0]
    assert v["common"] == 0 and "low_log_E" not in v


def test_bootstrap_replay():
    delta = np.array([.3, .5, 1.9, -1.2, .13])
    expected = np.random.default_rng(251226).choice(delta, size=(50000, len(delta))).mean(axis=1)
    np.testing.assert_allclose(weights(len(delta)) @ delta, expected, atol=5.e-16)


def synthetic_ledger(w, count):
    jobs = roster(w)
    setups, times, ledger = [], [], []
    for tag, job in jobs.items():
        setups.append(dict(**asdict(job), native=w.n+job.extra, setup_s=.1,
                           fft_units=work_per_interval(w, job), buffer_bytes=42))
        for i in range(count):
            step = job.k*5 if i == 0 else 0
            ledger.append(dict(tag=tag, trajectory=i, failed_step=step,
                               steps_done=step or job.k*w.horizon, input=str(i), raw=str(i),
                               peak=.5, rescales=0, min_factor=1., capped_stages=1, gap=0.))
    for b in range(w.horizon//w.block):
        seed = 26001226+1000*list(WINDOWS).index(w.name)+b
        for slot, tag in enumerate(np.random.default_rng(seed).permutation(list(jobs))):
            job = jobs[tag]
            times.append(dict(tag=tag, block=b, slot=slot, batch=count, k=job.k,
                              dt=.9992789132512176/job.k, wall_s=1., device_s=.99,
                              conversion_s=.001 if job.extra else 0., projects=0,
                              fft_units=work_per_interval(w, job)*count*w.block,
                              failed=int((b+1)*w.block >= 5)))
    return setups, times, ledger


@pytest.mark.parametrize("w,number", list(zip(WINDOWS.values(), (22, 20, 13, 13, 21, 18, 18))))
def test_schedules_and_costs(w, number):
    jobs = roster(w)
    assert len(jobs) == number
    np.testing.assert_allclose(work_per_interval(w, jobs["ngm6"]), 95*w.steps)
    area_ratio = (25/24)**2*math.log(25*w.n/16)/math.log(3*w.n/2)
    np.testing.assert_allclose(work_per_interval(w, jobs["fast"]), 29*area_ratio*w.steps)
    if "wave_ngm6" in jobs:
        assert work_per_interval(w, jobs["wave_ngm6"]) == work_per_interval(w, jobs["ngm6"])
    if "larger" in jobs:
        np.testing.assert_allclose(work_per_interval(w, jobs["larger"]),
                                   128*25*(1.5**2)*math.log(144)/math.log(96))
    setups, times, records = synthetic_ledger(w, 3)
    tracks = extract_tracks(w, records, 3)
    cost = verify_costs(w, setups, times, tracks, count=3)
    assert cost["ngm6"]["wall_s"] == w.horizon//w.block
    assert cost["ngm6"]["fft_units"] == 95*w.steps*w.horizon*3
    times[0]["fft_units"] += 1
    with pytest.raises(ValueError, match="transform"):
        verify_costs(w, setups, times, tracks, count=3)
    times[0], times[1] = times[1], times[0]
    with pytest.raises(ValueError, match="Order"):
        verify_costs(w, setups, times, tracks, count=3)


def test_synthetic_seal_rejects_modified_forecast():
    w = WINDOWS["stress32"]
    jobs = roster(w)
    with TemporaryDirectory(dir=HERE) as tmp:
        directory = Path(tmp)
        history = dict(condition=asdict(w), seed=26001226, interval=H, file="v_vort_test.npy",
                       jobs=[asdict(j) for j in jobs.values()], code=FROZEN)
        (directory/"run.json").write_text(json.dumps(history))
        for name in ("tracks.csv", "times.csv", "setup.csv"):
            (directory/name).write_text("synthetic\n")
        for tag in jobs:
            np.save(directory/(tag+".npy"), np.arange(4, dtype=float))
        hashes = {tag: sha(directory/(tag+".npy")) for tag in jobs}
        seal = dict(hashes=hashes, data={f.name: sha(f) for f in directory.iterdir()
                                       if f.suffix in (".csv", ".json")})
        (directory/"complete.json").write_text(json.dumps(seal))
        verify_seal(w, directory, directory)
        np.save(directory/"wave.npy", np.zeros(4))
        with pytest.raises(ValueError, match="Prediction mismatch"):
            verify_seal(w, directory, directory)


def test_generated_pipeline_is_gated(monkeypatch):
    import audit
    from ledger import rows
    w, _, fields, logs, _ = toy_case()
    raw = np.random.default_rng(13).normal(size=(3, 7, 32, 32))
    plans, costs, tracks = synthetic_ledger(w, 3)
    fields[5:, 0] = 0.
    for r in tracks:
        for k in ("input", "raw"):
            r[k] = logs[r["trajectory"]][k]
    jobs = roster(w)
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        folder, cache = root/"results"/w.name, root/"long-kf-cache"/w.name
        for p in (folder, cache, root/"independent"):
            p.mkdir(parents=True)
        for filename in ("audit.py", "ledger.py", "spectra.py", "PLAN.md"):
            (root/"independent"/filename).write_text("synthetic")
        history = dict(condition=asdict(w), seed=26001226, interval=H, file="v_vort_test.npy",
                       jobs=[asdict(j) for j in jobs.values()], code=FROZEN, source="synthetic",
                       modules_s=0., machine="synthetic")
        (folder/"run.json").write_text(json.dumps(history))
        for name, table in (("tracks", tracks), ("setup", plans), ("times", costs)):
            audit.save_csv(folder/(name+".csv"), table)
        for tag in jobs:
            np.save(cache/(tag+".npy"), fields)
        seal = dict(hashes={tag: sha(cache/(tag+".npy")) for tag in jobs},
                    data={f.name: sha(f) for f in folder.iterdir()}, resumed=False, prepare_s=0.)
        (folder/"complete.json").write_text(json.dumps(seal))
        calls = []
        def mock_source(path):
            calls.append(path)
            return raw
        monkeypatch.setattr(audit, "open_source", mock_source)
        monkeypatch.setattr(audit, "COUNT", 3)
        monkeypatch.setattr(audit, "HERE", root/"independent")
        np.save(cache/"wave.npy", np.zeros(4))
        with pytest.raises(ValueError, match="Prediction mismatch"):
            audit.run(w, root)
        assert not calls
        np.save(cache/"wave.npy", fields)
        audit.run(w, root)
        assert len(calls) == 1
        output = root/"independent"/"reports"/w.name
        pairs = rows(output/"paired.csv")
        assert len(pairs) == 210
        main = [r for r in pairs if r["primary"] == "1"]
        assert len(main) == 1 and main[0]["candidate"] == "wave"
        assert main[0]["comparator"] == "ngm6" and main[0]["common"] == "2"
        assert all(r["failed"] == "1" and r["alive"] == "2" for r in rows(output/"models.csv"))
