import numpy as np
import pandas as pd
import pytest

from src import preprocess as pp
from src.baseline import linear_trend, lowess_triweight, moving_average


def _series(n=152, seed=0, start=1871):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 3 + 0.5 * np.sin(2 * np.pi * t / 50) - 0.01 * t + rng.normal(0, 1.5, n)
    return pd.Series(x, index=pd.Index(range(start, start + n), name="year"), name="g")


def test_winsorize_clips_one_point_each_side_on_152():
    s = _series()
    w, aff = pp.winsorize(s)
    assert len(aff) == 2
    assert w.max() <= s.max() and w.min() >= s.min()
    assert (w.index == s.index).all()


def test_hamilton_loses_h_plus_p_minus_1():
    s = _series()
    r = pp.hamilton_detrend(s, h=8, p=4)
    assert r.index.min() == 1871 + 11 == 1882
    assert len(r) == len(s) - 11
    assert abs(r.mean()) < 1e-8  # OLS residuals with intercept have zero mean


def test_hamilton_removes_deterministic_trend_when_predictable():
    # strong trend, weak noise: y_t is predictable from y_{t-8..t-11}, residual must be trend-free
    rng = np.random.default_rng(3)
    t = np.arange(152)
    s = pd.Series(0.05 * t + rng.normal(0, 0.1, 152), index=range(1871, 2023))
    r = pp.hamilton_detrend(s)
    assert abs(linear_trend(r).slope) < 0.002


def test_hp_cycle_has_zero_mean_and_full_length():
    s = _series()
    c = pp.hp_detrend(s, 100)
    assert len(c) == len(s)
    assert abs(c.mean()) < 1e-6


def test_aligned_lengths_match_and_start_1882():
    d = pp.detrend_aligned(_series(), methods=("hp", "hamilton", "linear"))
    assert len(d["hp"]) == len(d["hamilton"]) == len(d["linear"]) == 141
    assert d["hp"].index.min() == d["hamilton"].index.min() == d["linear"].index.min() == 1882
    assert set(pp.detrend_aligned(_series())) == {"hamilton", "linear"}


def test_detrend_rejects_diff():
    with pytest.raises(ValueError):
        pp.detrend(_series(), "diff")


def test_stationarity_on_white_noise():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(size=300))
    st = pp.stationarity(s)
    assert st.adf_p < 0.05 and st.kpss_p > 0.05 and st.stationary


def test_pad_power_of_two():
    s = _series(141)
    padded, n, mu = pp.pad_power_of_two(s)
    assert n == 141 and len(padded) == 256
    assert abs(padded[:n].mean()) < 1e-10
    assert np.all(padded[n:] == 0)
    assert np.isclose(mu, s.mean())


def test_prepare_bundle():
    pr = pp.prepare(_series(), "g", methods=("hp", "hamilton"))
    assert set(pr.detrended) == {"hp", "hamilton"}
    assert set(pr.stationarity) == {"hp", "hamilton"}
    assert len(pr.winsor_affected) == 2


def test_lowess_triweight_recovers_line():
    x = pd.Series(np.linspace(0, 10, 50), index=range(50))
    sm = lowess_triweight(2 + 3 * x, frac=0.5)
    assert np.allclose(sm.values, 2 + 3 * x.values, atol=1e-8)


def test_lowess_smooths_noise():
    s = _series(55, start=1960)
    sm = lowess_triweight(s, 0.5)
    assert sm.std() < s.std()
    assert len(sm) == len(s)


def test_moving_average_centred():
    s = pd.Series(np.arange(20, dtype=float), index=range(1960, 1980))
    ma = moving_average(s, 9)
    assert np.isnan(ma.iloc[0]) and np.isnan(ma.iloc[-1])
    assert ma.loc[1964] == 4.0  # mean of 0..8
