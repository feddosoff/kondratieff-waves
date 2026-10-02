import numpy as np
import pandas as pd

from src import cwt as C
from src import nullmodels as NM


def _sin(T, N=141, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    return pd.Series(np.cos(2 * np.pi * t / T) + noise * rng.normal(size=N), index=range(1882, 1882 + N), name="s")


def test_period_mapping_recovers_known_periods():
    for T in [10, 25, 50]:
        res = C.compute_cwt(_sin(T))
        mid = slice(res.N // 2 - 10, res.N // 2 + 10)
        est = res.periods[res.power[:, mid].mean(axis=1).argmax()]
        assert abs(est - T) / T < 0.06, (T, est)


def test_trimmed_shape_and_coi():
    s = _sin(30)
    res = C.compute_cwt(s)
    assert res.W.shape == (64, 141) and res.power.shape == (64, 141)
    assert res.coi.shape == (64, 141)
    # edges: nothing interpretable; centre: periods up to ~0.73*70 ≈ 51 years
    assert not res.coi[:, 0].any() and not res.coi[:, -1].any()
    assert abs(res.coi_period[70] - 0.73 * 70) < 1.0
    assert res.coi[res.periods < 50, 70].all()


def test_white_noise_power_is_flat_in_scale():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 141))
    P = np.abs(C.cwt_batch(X, C.make_periods(8, 40, 50))) ** 2
    m = P[:, :, 40:100].mean(axis=(0, 2))  # away from the edges
    assert m.max() / m.min() < 1.25
    assert abs(m.mean() - 1.0) < 0.15


def test_ar1_fit_and_simulation():
    rng = np.random.default_rng(0)
    fit = NM.AR1Fit(phi=0.7, const=1.0, sigma=1.0, mean=1.0)
    y = NM.simulate_ar1(fit, 2000, 1, rng)[0]
    f = NM.fit_ar1(y)
    assert abs(f.phi - 0.7) < 0.06 and abs(f.sigma - 1.0) < 0.06 and abs(f.mean - 1.0) < 0.2


def test_iaaft_surrogates_pass_spec_checks():
    x = _sin(20, noise=0.5).values
    sur = NM.iaaft_surrogates(x, 3, np.random.default_rng(1))
    for s in sur:
        NM.check_iaaft(x, s)
    # different seeds → different surrogates
    assert not np.allclose(sur[0], sur[1])


def test_null_threshold_false_positive_rate_on_ar1():
    """Power of fresh AR(1) draws exceeds the 95 % AR(1) threshold ≈ 5 % of the time."""
    rng = np.random.default_rng(2)
    fit = NM.AR1Fit(phi=0.5, const=0.0, sigma=1.0, mean=0.0)
    periods = C.make_periods(8, 60, 50)
    thr = NM.threshold_map(NM.simulate_ar1(fit, 141, 600, rng), periods, 6.0)
    test = np.abs(C.cwt_batch(NM.simulate_ar1(fit, 141, 300, rng), periods, 6.0)) ** 2
    rate = (test > thr[None]).mean()
    assert 0.03 < rate < 0.08, rate


def test_signal_is_significant_noise_is_not(tmp_path):
    s = _sin(40, noise=0.7, seed=5)
    res = C.compute_cwt(s)
    null = NM.run_null_models(s, res, B=300)
    band = res.band_mask((30, 55))
    # AR(1) null: the 40-year cycle is significant in-band, nothing at short periods
    sig = null.significant(res.power, "ar1") & res.coi
    share_ar1 = NM.significant_area(res, null, (30, 55), "ar1")["share"]  # share of COI-valid band points
    assert share_ar1 > 0.3
    assert sig[res.periods < 15].mean() < 0.1
    # IAAFT surrogates carry the same spectrum (incl. the cycle) → stationary cycle far less significant
    share_iaaft = NM.significant_area(res, null, (30, 55), "iaaft")["share"]
    assert share_iaaft < 0.5 * share_ar1
    assert NM.significant_area(res, null, (30, 55), "both")["share"] <= share_iaaft
    p = C.plot_power(res, tmp_path / "p.png", significance=null.significant(res.power, "ar1"))
    assert p.exists()
