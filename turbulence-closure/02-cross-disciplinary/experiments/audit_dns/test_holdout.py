"""I/O and aggregation checks without re-evaluating the held-out fields."""
import csv
import h5py
import numpy as np
import pytest

from blind import OUTPUT, holdout_frames
from measure import frames
from summarize import MODELS, matrix, read_cases, resamples


def test_framing_matches_frozen_loader(tmp_path):
    y, x, t = np.mgrid[:148,:148,:20]
    file = tmp_path / "mock.mat"
    expected = y*1000+x+t/100
    with h5py.File(file,"w") as f:
        f.create_dataset("Omega", data=np.swapaxes(expected,0,1), chunks=(37,1,20))
    for (i,u),(j,v) in zip(holdout_frames(file,148), frames(file,20),strict=True):
        assert i == j
        np.testing.assert_array_equal(u, v)
        np.testing.assert_array_equal(v, expected[:,:,i])


def test_common_resampling_preserves_paired_difference():
    array = np.random.default_rng(11).standard_normal((4,20,2))
    array[:,:,0] = array[:,:,1] + 0.1
    means = resamples(array,4)
    np.testing.assert_allclose(means[:,0]-means[:,1], .1, atol=2e-14)


@pytest.mark.skipif(not (OUTPUT/"overall.csv").exists(), reason="formal run incomplete")
def test_locked_result_aggregation():
    data = read_cases(OUTPUT)
    estimates = matrix(data,"cc_P")
    assert estimates.shape == (4,20,len(MODELS))
    with (OUTPUT/"overall.csv").open() as source:
        rows = list(csv.DictReader(source))
    for i,name in enumerate(MODELS):
        assert rows[i]["model"]==name
        np.testing.assert_allclose(float(rows[i]["cc_P"]),estimates[:,:,i].mean(),
                                   atol=2e-15,rtol=0)
    estimates = matrix(data,"P")
    reference = matrix(data,"P_ref")
    for k in range(4):
        np.testing.assert_array_equal(reference[k], np.repeat(estimate_column(estimates,k),len(MODELS),axis=1))


def estimate_column(estimates,k):
    return estimates[k,:,0:1]


def test_orientation_matters_for_signed_powers():
    """A plain x/y swap keeps scalar array values and reverses signed FDNS transfer."""
    from audit import labelled
    w = np.random.default_rng(91).normal(size=(64,64))
    a, s1 = labelled(w, 32)
    b, s2 = labelled(w.T.copy(), 32)
    for ref, swapped in zip(a.powers(s1),b.powers(s2), strict=True):
        np.testing.assert_allclose(ref, -swapped.T, atol=1e-13)
