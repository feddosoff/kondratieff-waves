"""Sanity checks of the Paper 2 feature vector (brief v6 §6.1)."""

import numpy as np
import pytest

from src.p2 import features as fe
from src.p2 import simulate as sim


@pytest.fixture(scope="module")
def batches():
    rng = np.random.default_rng(0)
    N = 400
    cyc, _ = sim.m1(60, N, rng, T=40.0, rho=0.99, snr=4.0)
    noise, _ = sim.ar1(60, N, rng, phi=0.3)
    return fe.compute(cyc), fe.compute(noise)


def test_shape_and_finite(batches):
    F, _ = batches
    assert F.shape[0] == 60 and F.shape[1] > 80
    core = [c for c in F.columns if not c.startswith(("ssa_pair_period", "ridge"))]
    assert np.isfinite(F[core].to_numpy()).mean() > 0.99


def test_cycle_features_separate_from_noise(batches):
    C, W = batches
    assert C["wpk_ratio_kw"].median() > W["wpk_ratio_kw"].median() + 1.0
    assert np.exp(C["wpk_period_kw"].median()) == pytest.approx(40, rel=0.2)
    assert C["ssa_pair_share_kw"].median() > 0.1 > W["ssa_pair_share_kw"].median()
    assert C["wsig_kw"].median() > 0.15 and C["wsig_kw"].median() > 4 * W["wsig_kw"].median()
    assert np.exp(C["dur_mean_kw"].median()) == pytest.approx(40, rel=0.25)


def test_preprocess_removes_trend():
    t = np.arange(300)
    X = fe.preprocess(np.vstack([0.01 * t + np.sin(t), -0.02 * t + np.cos(0.5 * t)]))
    assert np.abs(np.polyfit(t, X.T, 1)[0]).max() < 1e-10
    assert X.std(1) == pytest.approx([1.0, 1.0])


def test_local_whittle_recovers_d():
    rng = np.random.default_rng(1)
    z, _ = sim.arfima(100, 800, rng, d=0.3)
    d = fe.local_whittle(fe.preprocess(z))
    assert np.median(d) == pytest.approx(0.3, abs=0.08)


def test_regime_features_detect_steps():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((20, 300))
    x[:, 150:] += 2.0
    r = fe.regime_features(fe.preprocess(x))
    assert np.median(r["reg_nbreaks"]) >= 1
    w = fe.regime_features(fe.preprocess(rng.standard_normal((20, 300))))
    assert np.median(w["reg_nbreaks"]) == 0


def test_binseg_finds_break():
    x = np.r_[np.zeros(100), np.ones(100) * 3] + np.random.default_rng(3).normal(0, 0.5, 200)
    bk, gain = fe._binseg(x, 20, pen=10.0)
    assert any(abs(b - 100) <= 2 for b in bk)
