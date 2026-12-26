"""Checks use signed evidence, synthetic spectra and direct quadrature only."""
import csv
import numpy as np
import pytest

from audit import read,verify,DATA
from paired import STARTS,LES,SCALARS,METRICS,les_sources,checked_series,average,aggregate,distances


def test_validation_evidence():
    result = verify("validation")
    assert result["samples"]==6 and result["status"]=="complete"
    report = read(DATA/"validation.json")
    assert len(report["probe"]["hashes"])==4 and report["probe"]["exact"]
    assert max(row["short_comparison"]["relative_field"] for row in report["trace"])<1e-10


def test_archived_les():
    assert read(DATA/"les_sources.json")==les_sources()
    for frame in STARTS:
        for method in LES:
            path,spectra,observations = checked_series(frame,method)
            assert path["status"]=="complete"
            assert spectra.shape==(2,92) and observations.shape==(len(SCALARS),)


def test_time_weights():
    data = np.zeros((101,2))
    data[[0,-1],0]=.5
    data[1,1]=1
    np.testing.assert_allclose(average(data),[.005,.01],rtol=0,atol=1e-15)


def test_two_estimands_are_distinct():
    spectra = {}
    for j,ratio in zip(STARTS,(.5,1.,1.5),strict=True):
        spectra[j,"dns"] = np.ones((2,92))
        for method in LES:
            spectra[j,method] = ratio*spectra[j,"dns"]
    _,_,results = aggregate(spectra,STARTS)
    for method in LES:
        for key in METRICS:
            assert abs(results["mean_distance"][method][key]-1/3)<1e-15
            assert results["distance_of_means"][method][key]==0


def test_spectral_ranges():
    reference = np.ones((2,92))
    x = reference.copy()
    x[:,[0,65,91]] = 20
    assert all(v==0 for v in distances(x,reference).values())
    x[0,32] += 2
    x[1,33] += 4
    d = distances(x,reference)
    assert d["E"]==.25 and d["Z"]==.5 and d["E_33_64"]==0 and d["Z_1_32"]==0


def test_production_and_paired_tables():
    if not (DATA/"distances.csv").exists():
        pytest.skip("all three completed references required")
    for j in STARTS:
        assert verify(f"{j:02d}-dns")["samples"]==201
    rows = list(csv.DictReader((DATA/"window_spectra.csv").read_text().splitlines()))
    actual = list(csv.DictReader((DATA/"distances.csv").read_text().splitlines()))
    assert len(actual)==8 and len(rows)==4*5*92
    def spectra(j,m,key):
        return np.array([float(r[key]) for r in rows if r["frame"]==str(j) and
                         r["method"]==m and 1<=int(r["shell"])<=64])
    for r in actual:
        for key in ("E","Z"):
            left = [spectra(j,r["method"],key) for j in STARTS]
            right = [spectra(j,"dns",key) for j in STARTS]
            score = lambda x,y: np.sqrt(((x-y)**2).sum()/(y*y).sum())
            if r["aggregation"]=="mean_distance":
                expected = np.mean([score(x,y) for x,y in zip(left,right,strict=True)])
            else:
                expected = score(np.sum(left,axis=0),np.sum(right,axis=0))
            assert np.isclose(expected,float(r[key]),rtol=1e-13,atol=1e-15)
