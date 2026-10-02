import numpy as np

from src.slutsky import _detrend, _stats


def test_detrend_removes_line():
    y = 3.0 - 0.07 * np.arange(54)
    assert np.allclose(_detrend(y), 0.0, atol=1e-10)


def test_stats_see_a_long_wave_and_not_white_noise():
    years = np.arange(1961, 2015)
    t = np.arange(54)
    wave = _stats(_detrend(np.sin(2 * np.pi * t / 50)), years, 0.5)
    assert 1 <= wave["turns"] <= 2 and wave["r2"] > 0.5
    noise = _stats(_detrend(np.random.default_rng(0).normal(size=54)), years, 0.5)
    assert noise["r2"] < wave["r2"]
