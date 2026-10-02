import numpy as np
import pandas as pd

from src import bai_perron as BP
from src import cwt as C
from src import nullmodels as NM
from src import ridge as R
from src import ssa as S
from src.calibration import synthetic


def _cycle(T=40, N=141, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    return pd.Series(np.cos(2 * np.pi * t / T) + noise * rng.normal(size=N), index=range(1882, 1882 + N), name="c")


def test_ridge_recovers_frequency_of_stationary_cycle():
    s = _cycle(36)
    res = C.compute_cwt(s)
    null = NM.run_null_models(s, res, B=200)
    rr = R.ridge_pipeline(res, null, rule="ar1")
    f = rr.f_t[np.isfinite(rr.f_t)]
    assert len(f) >= 30  # a 36-year period is outside the COI only at d > 49 from both edges (≈ 43 of 141 points)
    assert abs(np.median(f) - 1 / 36) < 0.003
    c = R.classify(rr)
    assert c["nan_share_feasible"] < c["nan_share"] and 55 <= c["n_feasible"] <= 60
    assert c["label"].startswith("H1")
    assert np.nanmedian(rr.ridge_period) == np.median(rr.ridge_period[np.isfinite(rr.ridge_period)])


def test_ridge_on_noise_is_mostly_nan():
    s = synthetic("S3", N=141)
    res = C.compute_cwt(s)
    null = NM.run_null_models(s, res, B=200)
    rr = R.ridge_pipeline(res, null, rule="ar1")
    assert rr.nan_share > 0.6


def test_bootstrap_ci_contains_truth():
    s = _cycle(40)
    res = C.compute_cwt(s)
    null = NM.run_null_models(s, res, B=200)
    rr = R.ridge_pipeline(res, null, rule="ar1")
    fb, meta = R.bootstrap_ft(s, res, null, B=30, scheme="residual", rule="ar1")
    rr = R.add_bootstrap_ci(rr, fb, meta)
    v = np.isfinite(rr.ci_lower) & np.isfinite(rr.f_t)
    assert v.sum() > 20
    assert ((rr.ci_lower[v] <= 1 / 40 + 0.002) & (rr.ci_upper[v] >= 1 / 40 - 0.002)).mean() > 0.7
    fb2, _ = R.bootstrap_ft(s, res, null, B=5, scheme="block", block_length=10, rule="ar1")
    assert fb2.shape == (5, 141)


def test_instantaneous_frequency_nan_handling():
    s = _cycle(40)
    res = C.compute_cwt(s)
    ridge = np.full(res.N, R.NO_RIDGE)
    ridge[50:80] = np.argmin(np.abs(res.periods - 40))
    f = R.instantaneous_frequency(res, ridge)
    assert np.isnan(f[50]) and np.isfinite(f[51:80]).all() and np.isnan(f[80])
    assert abs(np.median(f[51:80]) - 1 / 40) < 0.003


def test_ssa_finds_pair_and_matches_pyts():
    from pyts.decomposition import SingularSpectrumAnalysis

    s = _cycle(45, noise=0.3)
    r = S.ssa(s)
    assert r.pairs and abs(r.pairs[0][2] - 45) < 8
    assert r.share > 0.3
    # reconstruction cross-check with pyts (sum of the first 2 components)
    L = r.L
    p = SingularSpectrumAnalysis(window_size=L, groups=[[0, 1]]).fit_transform(s.values[None, :])[0]
    assert np.allclose(p, r.components[:2].sum(axis=0), atol=1e-8)
    corr = np.corrcoef(r.long_wave, np.cos(2 * np.pi * np.arange(141) / 45))[0, 1]
    assert corr > 0.9


def test_breakpoints_detects_level_shift_and_handles_nan():
    years = np.arange(1882, 2023)
    f = np.full(141, np.nan)
    f[10:130] = 0.02
    f[70:130] = 0.03
    f[10:130] += np.random.default_rng(0).normal(0, 0.001, 120)
    r = BP.breakpoints(f, years, model="rbf")
    assert r.n_breaks == 1 and abs(r.break_years[0] - years[70]) <= 3
    r2 = BP.breakpoints(np.full(141, np.nan), years)
    assert r2.n_breaks == 0 and "insufficient" in r2.note
    flat = np.full(141, np.nan)
    flat[5:120] = 0.02 + np.random.default_rng(1).normal(0, 0.001, 115)
    assert BP.breakpoints(flat, years, model="l2").n_breaks == 0
