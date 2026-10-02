"""Unit tests of the Paper 2 simulator (brief v6 §7 phase 2)."""

import numpy as np
import pytest

from src.p2 import simulate as sim


def _mean_periodogram(z):
    z = z - z.mean(1, keepdims=True)
    p = np.abs(np.fft.rfft(z, axis=1)) ** 2
    f = np.fft.rfftfreq(z.shape[1])
    return f[1:], p[:, 1:].mean(0)


def test_ar1_and_arfima_moments():
    rng = np.random.default_rng(0)
    z, _ = sim.ar1(200, 500, rng, phi=0.7)
    r1 = np.mean([np.corrcoef(x[:-1], x[1:])[0, 1] for x in z])
    assert r1 == pytest.approx(0.7, abs=0.03)
    acf = lambda x, k: np.corrcoef(x[:-k], x[k:])[0, 1]
    z, _ = sim.arfima(300, 2000, rng, d=0.2)
    assert np.mean([acf(x, 1) for x in z]) == pytest.approx(0.25, abs=0.03)   # ρ1 = d/(1−d)
    z, _ = sim.arfima(200, 500, rng, d=0.4)
    # long memory: ACF still clearly positive at lag 20 (sample ACF is biased down at this N)
    assert np.mean([acf(x, 20) for x in z]) > 0.1


def test_ar2_real_roots_have_no_interior_peak():
    rng = np.random.default_rng(1)
    z, p = sim.ar2_real(300, 400, rng, roots=(0.8, 0.3))
    f, P = _mean_periodogram(z)
    # no interior peak: maximum at the lowest frequencies, spectrum falls by orders of magnitude
    sm = np.convolve(P, np.ones(9) / 9, mode="valid")
    assert np.argmax(sm) == 0
    assert sm[0] > 50 * sm[len(sm) // 2] > 50 * sm[-1] * 0.5


def test_m1_spectrum_peaks_at_T():
    rng = np.random.default_rng(2)
    z, p = sim.m1(200, 600, rng, T=40.0, rho=0.98, snr=3.0)
    f, P = _mean_periodogram(z)
    band = (f > 1 / 120) & (f < 1 / 10)
    fpk = f[band][np.argmax(P[band])]
    assert 1 / fpk == pytest.approx(40, rel=0.1)
    assert p["Q"][0] == pytest.approx(np.pi / (40 * 0.02))


def test_m1_snr_definition():
    rng = np.random.default_rng(3)
    z, _ = sim.m1(300, 800, rng, T=30.0, rho=0.95, snr=1.0)
    # background has unit variance, cycle variance = snr → total ≈ 2
    assert z.var(axis=1).mean() == pytest.approx(2.0, rel=0.15)


def test_m2_period_drifts():
    rng = np.random.default_rng(4)
    N = 800
    z, p = sim.m2(150, N, rng, T0=60.0, gamma=1.0, rho=0.99, snr=5.0)
    assert p["T_end"][0] == pytest.approx(60 * np.exp(-1))
    f1, P1 = _mean_periodogram(z[:, : N // 3])
    f2, P2 = _mean_periodogram(z[:, -N // 3:])
    b1, b2 = f1 > 1 / 120, f2 > 1 / 120
    T_first = 1 / f1[b1][np.argmax(P1[b1])]
    T_last = 1 / f2[b2][np.argmax(P2[b2])]
    assert T_first > T_last * 1.4


def test_m2_gamma_prior_respects_min_change():
    g = sim._draw_gamma(np.random.default_rng(5), 5000)
    assert np.all(np.abs(np.exp(-g) - 1) >= 0.2)
    assert g.min() >= -1.5 and g.max() <= 1.5


def test_m3_regularity_increases_with_k():
    rng = np.random.default_rng(6)

    def cv(k):
        durs = []
        for _ in range(100):
            st = sim.regime_path(1500, rng, 2, 30.0, k)
            ch = np.flatnonzero(np.diff(st) != 0)
            durs += list(np.diff(ch))
        durs = np.array(durs)
        return durs.std() / durs.mean(), durs.mean()

    cv1, m1_ = cv(1.0)
    cv8, m8 = cv(8.0)
    assert cv1 == pytest.approx(1.0, abs=0.15)      # memoryless
    assert cv8 == pytest.approx(1 / np.sqrt(8), abs=0.08)
    assert m8 == pytest.approx(30, rel=0.1)


def test_m4_pulses_asymmetric():
    t = np.arange(-100, 101, dtype=float)
    y = sim.pulse(t, 0.0, 10.0, 0.5)
    assert y.max() == pytest.approx(1.0)
    # slow fall (skew > 0): more mass after the peak
    assert y[t > 0].sum() > 1.5 * y[t < 0].sum()
    rng = np.random.default_rng(7)
    z, p = sim.m4(20, 300, rng, snr=2.0)
    assert z.shape == (20, 300) and np.isfinite(z).all()


@pytest.mark.parametrize("group", sim.GROUPS)
def test_simulate_group_shapes(group):
    z, p = sim.simulate_group(group, 7, 150, np.random.default_rng(8))
    assert z.shape == (7, 150) and np.isfinite(z).all()
    assert len(p["submodel"]) == 7
    assert all(len(v) == 7 for v in p.values())


def test_artifacts_interpolation_and_frozen():
    spec = sim.ArtifactSpec("x", np.arange(1700, 1800), splices=[1750], interp_runs=[(1710, 1719)],
                            frozen_runs=[(1760, 1764)])
    rng = np.random.default_rng(9)
    z, _ = sim.ar1(5, 100, rng, phi=0.3)
    out, _ = sim.apply_artifacts(z, spec, rng, clean=True)
    seg = out[:, spec.idx(1710):spec.idx(1720) + 1]
    assert np.allclose(seg, seg[:, :1])                  # constant growth over 1710–1720
    assert np.allclose(out[:, spec.idx(1760):spec.idx(1765) + 1], 0.0)   # frozen level → zero change
    full, nuis = sim.apply_artifacts(z, spec, rng)
    assert full.shape == z.shape and np.isfinite(full).all()
    assert set(nuis) == {"w", "meas", "jump"}


def test_artifacts_smoothing_only_in_reconstructed_segment():
    spec = sim.ArtifactSpec("x", np.arange(1000), reconstructed_until=499, meas_noise_max=0.0, jump_max=0.0,
                            seg_var_range=(1.0, 1.0), winsor=0.0)
    rng = np.random.default_rng(10)
    z = rng.standard_normal((50, 1000))
    out, nuis = sim.apply_artifacts(z, spec, rng)
    zs = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    assert np.allclose(out[:, 500:], zs[:, 500:])
    smoothed = nuis["w"] > 3
    assert out[smoothed, :500].var(1).mean() < 0.5
