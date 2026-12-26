"""Small deterministic checks; none of them generates production trajectories."""
from compare_steps import (ARCHIVE, FRAMES, MODELS, OUT, archive, error, field_difference,
                           gap, load_shells, mean, score)
from refine import direct_test, project, setup, shells, verify_sources

from csv import DictReader
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

import numpy as np
import pytest


def test_fourier_direct_sum(monkeypatch):
    verify_sources()
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "native", raising=False)
    with TemporaryDirectory() as path:
        try:
            result = direct_test(setup(Path(path)))
        finally:
            sys.modules.pop("native", None)
    assert set(result) == {2000, 4000}
    assert max(v for metrics in result.values() for v in metrics.values()) < 5e-14


def test_trapezoidal_spectra_before_norm():
    spectra = np.zeros((6, 2, 92))
    spectra[:, :, 0] = 1e20
    spectra[:, :, 65:] = 1e20
    spectra[:, 0, 1] = [1, 1, 2, 0, 1, 1]
    spectra[:, 1, 64] = [5, 1, 1, 1, 1, 7]
    expected = np.zeros((2, 64))
    expected[0, 0] = 1.
    expected[1, -1] = 2.
    np.testing.assert_allclose(mean(spectra), expected)
    np.testing.assert_allclose(error(mean(spectra), expected), 0., atol=5e-16)


def test_square_corner_and_parseval():
    w = np.zeros((1024, 513), complex)
    # DC, both Nyquists and mode outside square must disappear completely.
    w[0, 0] = w[1, 64] = w[64, 1] = w[-64, 2] = w[66, 3] = 1.
    w[-63, 63] = 1.
    p = project(w)
    assert np.count_nonzero(p) == 1
    fore = np.exp(-(4*np.pi/128)**2*(2*63**2)/24)
    np.testing.assert_allclose(p[-63, 63], fore)
    e, z = shells(p)
    np.testing.assert_allclose(z[89], fore**2)
    np.testing.assert_allclose(e[89], z[89]/(2*63**2))
    np.testing.assert_allclose(mean(np.repeat(shells(p)[None], 6, axis=0)), 0.)
    np.testing.assert_allclose(field_difference(p, p*1.125), [.125, .125])
    v = np.fft.irfft2(p, norm="forward")
    np.testing.assert_allclose(.5*np.mean(v*v), z.sum())


def test_ranking_change_and_tie():
    x, b, c = [np.array([v, 0.]) for v in (4., 2., 2.)]
    row = gap(0, "mean_E", "visible", x, b, c, x)
    assert row["sign_flip"] == 1 and row["tied"] == 0
    assert row["squared_bound"] == row["squared_fraction"] == 2.
    row = gap(0, "mean_E", "visible", x, x, c, x)
    assert row["tied"] == 1 and row["sign_flip"] == 0
    assert row["ref_over_gap"] == row["squared_bound"] == ""


def test_sign_ball_and_direction():
    rng = np.random.default_rng(217)
    for scale in (1e-6, .1, 1.):
        for _ in range(8):
            x, b, c, d = rng.standard_normal((4, 64))
            f = c+scale*d
            row = gap(0, "mean_Z", "ngm4", x, b, c, f)
            assert abs(row["squared_fraction"]) <= row["squared_bound"]+1e-12
            if row["squared_bound"] < 1 or row["ref_over_gap"] < .5:
                assert row["sign_flip"] == row["tied"] == 0
            if row["squared_fraction"] > 1:
                assert row["sign_flip"] == 1


@pytest.mark.skipif(not (OUT/"shells.csv").is_file() or not all(
    (ARCHIVE/f"frame_{f:02}"/"complete.json").exists() for f in FRAMES),
    reason="Both the projected DNS shell archive and completed LES main lines are required")
def test_published_scores():
    spectra = load_shells()
    archives = {f: archive(f) for f in FRAMES}
    scores, gaps = score(spectra, archives)
    assert len(scores) == 2*len(MODELS)*(len(FRAMES)+1)
    assert len(gaps) == 2*(len(MODELS)-1)*(len(FRAMES)+1)
    for name, rows in (("scores", scores), ("gaps", gaps)):
        with (OUT/f"{name}.csv").open() as handle:
            saved = list(DictReader(handle))
        for s, row in zip(saved, rows, strict=True):
            for key, val in row.items():
                if isinstance(val, str):
                    assert val == s[key]
                else:
                    np.testing.assert_allclose(float(s[key]), val, rtol=1e-11, atol=1e-15)
