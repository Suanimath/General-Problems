"""Independent component-level checks for the failed AB2 attempts."""
import math

import numpy as np
import pytest

from audit import DATA, digest, read, verify
from instability import H, K, N, frozen_gain, critical, analyze


def test_corner_mode_characteristic_polynomial():
    k = 511
    for cfl in np.linspace(0,.19,30):
        left = 1+H*(.1+k**2/20000)
        right = 1-H*k**2/20000
        wave = 1j*H*k*(cfl*2*math.pi/(H*N))
        recurrence = np.array([[(right-1.5*wave)/left,.5*wave/left],[1,0]])
        assert np.isclose(max(abs(np.linalg.eigvals(recurrence))),frozen_gain(cfl),
                          rtol=0,atol=2e-15)
    edge = critical()
    assert frozen_gain(edge-1e-6)<1<frozen_gain(edge+1e-6)


def test_archived_numerical_failures():
    for frame in (0,9):
        s,rows = analyze(frame)
        assert s["status"]=="spectral peak nonfinite or above 1e4"
        assert s["samples"]==len(rows)
        assert rows[-1]["outer_Z_fraction"]>1e-3
        assert rows[-1]["outer_Z_fraction"]>10*rows[-2]["outer_Z_fraction"]
        assert rows[-1]["filtered_Z"]<2*rows[0]["filtered_Z"]
        assert rows[-1]["t"]<s["first_bad_t"]<=rows[-1]["t"]+.25


def test_accounting():
    if not (DATA/"activity.json").exists():
        pytest.skip("final AB2 process log not yet archived")
    report = read(DATA/"activity.json")
    assert digest(DATA/"progress.txt")==report["progress_sha256"]
    assert report["rhs"]==sum(row["executed"] for row in report["runs"])
    assert np.isclose(report["gpu_event_s"],sum(row["gpu_s"] for row in report["runs"]))
    for row in report["runs"]:
        key = f'{row["frame"]:02d}-dns'
        verified = verify(key)
        assert row["status"]==verified["status"]
        if row["status"]!="complete":
            assert row["unobserved_steps"]==2000 and row["unobserved_gpu_s"]>0
    assert report["elapsed_s"]>=sum(row["total_wall_s"] for row in report["runs"])
