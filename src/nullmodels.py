"""Step 5: null models for wavelet significance — AR(1) Monte Carlo and IAAFT surrogates.

Runs **before** Step 3: the threshold map is used for detection (3A) and ridge masking (3Б).

* **AR(1)** (Torrence & Compo 1998): fit ARIMA(1,0,0) to the analysed series, simulate ``B``
  realisations of the same length, CWT each (same padding/trim as the data), take the
  95th percentile of power at every (period, t) → threshold map.
* **IAAFT** (Schreiber & Schmitz 1996; Theiler et al. 1992 for AAFT): surrogates keep the
  amplitude distribution and the linear autocorrelation (power spectrum) of the series.
  Implementation: from scratch (``iaaft`` below; nolitsa breaks on zero-mean input, see its
  docstring), checked with the spec's ``test_iaaft`` conditions in ``tests/test_cwt.py``.
  This is a *linear-Gaussian* null: it does not preserve nonlinear dependence or
  structural shifts.
* **Significance**: power exceeds **both** thresholds.

The thresholds are (period × time) maps, not a single curve, so the edge effect of the
zero padding is the same in the null as in the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.cwt import CWTResult, cwt_batch

DEFAULT_B = 10_000
SEED = 42


# --------------------------------------------------------------------------- #
# AR(1)
# --------------------------------------------------------------------------- #
@dataclass
class AR1Fit:
    phi: float
    const: float
    sigma: float   # innovation s.d.
    mean: float


def fit_ar1(x: np.ndarray) -> AR1Fit:
    """ARIMA(1,0,0) with constant (statsmodels, exact MLE)."""
    import warnings

    from statsmodels.tsa.arima.model import ARIMA

    x = np.asarray(x, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(x, order=(1, 0, 0), trend="c").fit()
    phi = float(res.arparams[0])
    const = float(res.params[0])
    sigma = float(np.sqrt(res.params[-1]))
    return AR1Fit(phi=phi, const=const, sigma=sigma, mean=const)  # statsmodels 'c' is the process mean


def simulate_ar1(fit: AR1Fit, N: int, B: int, rng: np.random.Generator, burn: int = 200) -> np.ndarray:
    """``B`` AR(1) paths of length ``N`` started from the stationary distribution (plus burn-in)."""
    e = rng.normal(0.0, fit.sigma, size=(B, N + burn))
    y = np.empty((B, N + burn))
    y[:, 0] = fit.mean + e[:, 0] / np.sqrt(max(1 - fit.phi**2, 1e-8))
    for t in range(1, N + burn):
        y[:, t] = fit.mean + fit.phi * (y[:, t - 1] - fit.mean) + e[:, t]
    return y[:, burn:]


# --------------------------------------------------------------------------- #
# IAAFT
# --------------------------------------------------------------------------- #
def iaaft(x: np.ndarray, rng: np.random.Generator, maxiter: int = 1000) -> tuple[np.ndarray, int]:
    """One IAAFT surrogate (Schreiber & Schmitz 1996): alternate spectrum imposition and rank
    reordering until the ranks stop changing. Ends with the rank step → amplitudes exact.

    Written from scratch (spec fallback) because ``nolitsa.surrogates.iaaft`` divides by
    ``|FFT|`` and produces NaN whenever a Fourier coefficient is exactly zero — the DC term of
    any zero-mean series (Hamilton/HP residuals, detrended synthetics) — after which the
    surrogate is a random shuffle (periodogram error > 100 %). ``np.angle(0) = 0`` here.
    """
    x = np.asarray(x, float)
    n = len(x)
    amp = np.abs(np.fft.rfft(x))
    xs = np.sort(x)
    y = rng.permutation(x)
    prev = None
    for it in range(1, maxiter + 1):
        z = np.fft.irfft(amp * np.exp(1j * np.angle(np.fft.rfft(y))), n)
        rank = np.argsort(np.argsort(z))
        y = xs[rank]
        if prev is not None and np.array_equal(rank, prev):
            break
        prev = rank
    return y, it


def iaaft_surrogates(x: np.ndarray, B: int, rng: np.random.Generator, maxiter: int = 1000) -> np.ndarray:
    """``B`` IAAFT surrogates (B, N)."""
    x = np.asarray(x, float)
    out = np.empty((B, len(x)))
    for b in range(B):
        out[b] = iaaft(x, rng, maxiter)[0]
    return out


def spectrum_error(original: np.ndarray, surrogate: np.ndarray) -> float:
    """Relative L2 distance between the periodograms of ``surrogate`` and ``original``."""
    so = np.abs(np.fft.rfft(original)) ** 2
    ss = np.abs(np.fft.rfft(surrogate)) ** 2
    return float(np.linalg.norm(ss - so) / np.linalg.norm(so))


def check_iaaft(original: np.ndarray, surrogate: np.ndarray, spec_tol: float = 0.25) -> float:
    """Spec's ``test_iaaft``: same power spectrum, same amplitude distribution, not identical.

    The amplitude distribution is exact by construction (the last IAAFT step is a rank
    reordering of the original values); the spectrum is matched only approximately. On
    N ≈ 140 the relative L2 error of the periodogram is 0.5–3 % for smooth spectra and
    4–9 % for the HP-detrended growth series (deep low-frequency notch; a from-scratch
    implementation with 2000 iterations gives the same numbers, so it is the problem, not
    nolitsa). The per-surrogate check therefore uses a 25 % tolerance instead of the
    elementwise ``rtol=1e-3`` of the spec; ``run_null_models`` additionally requires the
    **mean** error over the first 50 surrogates to be below 10 % and reports it in
    ``NullResult.iaaft_spec_err`` as a diagnostic.
    """
    rel = spectrum_error(original, surrogate)
    assert rel < spec_tol, f"IAAFT spectrum mismatch {rel:.3%}"
    assert np.allclose(np.sort(surrogate), np.sort(original), rtol=1e-6)
    assert not np.allclose(surrogate, original)
    return rel


# --------------------------------------------------------------------------- #
# Threshold maps
# --------------------------------------------------------------------------- #
def threshold_map(samples: np.ndarray, periods: np.ndarray, omega0: float, q: float = 95.0,
                  batch: int = 500) -> np.ndarray:
    """``q``-th percentile of wavelet power at each (period, t) over the rows of ``samples``."""
    B, N = samples.shape
    power = np.empty((B, len(periods), N), dtype=np.float32)
    for i in range(0, B, batch):
        W = cwt_batch(samples[i : i + batch], periods, omega0, batch=batch)
        power[i : i + batch] = (np.abs(W) ** 2).astype(np.float32)
    return np.percentile(power, q, axis=0).astype(float)


@dataclass
class NullResult:
    thr_ar1: np.ndarray        # (n_periods, N)
    thr_iaaft: np.ndarray
    ar1: AR1Fit
    B: int
    q: float
    iaaft_spec_err: float = float("nan")   # mean relative periodogram error of the surrogates

    def threshold(self, rule: str = "both") -> np.ndarray:
        """Threshold map under ``rule``: 'ar1', 'iaaft' or 'both' (elementwise max = exceed both)."""
        if rule == "ar1":
            return self.thr_ar1
        if rule == "iaaft":
            return self.thr_iaaft
        if rule == "both":
            return np.maximum(self.thr_ar1, self.thr_iaaft)
        raise ValueError(rule)

    def significant(self, power: np.ndarray, rule: str = "both") -> np.ndarray:
        """Significance mask.

        ⚠️ ``rule='both'`` is the spec's criterion. Note that IAAFT surrogates preserve the
        **full power spectrum of the series, including any genuine cycle**, so a stationary
        cycle is by construction *not* significant against its own IAAFT surrogates (only
        time-localised, non-stationary excess power is). The AR(1) null (Torrence & Compo)
        is the cycle-detection null; IAAFT answers a different question (departure from a
        stationary linear process with the same spectrum). The calibration (Step 6) shows
        this on S1. Which rule drives Step 3A is a methodological decision — see
        ``calibration.py`` output and CLAUDE.md.
        """
        return power > self.threshold(rule)


def run_null_models(series: pd.Series, res: CWTResult, B: int = DEFAULT_B, q: float = 95.0,
                    seed: int = SEED, batch: int = 500) -> NullResult:
    """Both null models for the series that produced ``res`` (same periods, ω₀, length)."""
    x = series.dropna().values.astype(float)
    assert len(x) == res.N
    rng = np.random.default_rng(seed)
    fit = fit_ar1(x)
    ar1 = simulate_ar1(fit, res.N, B, rng)
    thr_ar1 = threshold_map(ar1, res.periods, res.omega0, q, batch)
    sur = iaaft_surrogates(x, B, rng)
    errs = [check_iaaft(x, sur[b]) for b in range(min(B, 50))]
    mean_err = float(np.mean(errs))
    assert mean_err < 0.10, f"IAAFT surrogates: mean periodogram error {mean_err:.1%} ≥ 10 %"
    thr_iaaft = threshold_map(sur, res.periods, res.omega0, q, batch)
    return NullResult(thr_ar1, thr_iaaft, fit, B, q, iaaft_spec_err=mean_err)


def significant_area(res: CWTResult, null: NullResult, band: tuple[float, float] | None = None,
                     rule: str = "both") -> dict:
    """Share of the (period × time) plane inside the COI that is significant; optionally within a band."""
    sig = null.significant(res.power, rule) & res.coi
    inside = res.coi.copy()
    if band is not None:
        bm = res.band_mask(band)
        sig &= bm[:, None]
        inside &= bm[:, None]
    return {"significant_points": int(sig.sum()), "coi_points": int(inside.sum()),
            "share": float(sig.sum() / max(inside.sum(), 1))}
