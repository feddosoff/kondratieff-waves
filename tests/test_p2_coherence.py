"""Wavelet coherence test (H5) on simulations."""

import numpy as np

from src.p2 import coherence as co
from src.p2 import simulate as sim


def test_common_cycle_is_coherent_independent_cycles_are_not():
    rng = np.random.default_rng(0)
    N = 400
    common, _ = sim.m1(1, N, rng, T=40.0, rho=0.99, snr=1.0)
    n1, _ = sim.ar1(1, N, rng, phi=0.3)
    n2, _ = sim.ar1(1, N, rng, phi=0.3)
    x = common[0] + n1[0]
    y = np.roll(common[0], 5) + n2[0]                    # y lags x by 5 years
    r = co.coherence_test(x, y, B=200, seed=1)
    assert r["p_kw"] < 0.05
    assert 20 < r["phase_kw_deg"] < 70                  # 5/40 of a cycle = 45°
    # two independent cycles of the same period: own spectra kept by IAAFT → not significant
    c1, _ = sim.m1(1, N, rng, T=40.0, rho=0.99, snr=1.0)
    c2, _ = sim.m1(1, N, rng, T=40.0, rho=0.99, snr=1.0)
    r0 = co.coherence_test(c1[0], c2[0], B=200, seed=2)
    assert r0["p_kw"] > 0.05


def test_coherence_bounds():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3, 200))
    R2, ph = co.coherence(x, x)
    assert np.allclose(R2[:, 5:-5, 50:-50], 1.0, atol=1e-6)
    assert np.allclose(ph[:, 5:-5, 50:-50], 0.0, atol=1e-6)
