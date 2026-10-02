"""Step 0 (methods): winsorization, detrending, alignment, stationarity tests, padding.

Rules from the pipeline spec (system prompt, v2.0):

* **Winsorization** at the 1st/99th percentile is applied to Steps 2–7 (wavelet analysis),
  **not** to Step 1 (baseline). Affected years are reported for the Appendix.
* **Detrending**: HP filter (λ = 100) and Hamilton (2018) filter (h = 8, p = 4) only.
  First differences are excluded (Slutsky–Yule effect).
* **Alignment**: the Hamilton filter loses the first ``h + p - 1 = 11`` observations;
  with growth starting in 1871 its first value is 1882. The HP-detrended series is cut
  to the same start so both have the same effective length.
* **Stationarity**: ADF + KPSS on each detrended series, reported in the Data section.
* **Padding** (before CWT): subtract the mean, then zero-pad to the next power of two.
  No mirror/reflective padding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import mstats
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import adfuller, kpss

SPEC_METHODS = ("hp", "hamilton")          # system prompt v2.0 — HP λ=100 removes the K band (see CLAUDE.md)
DETREND_METHODS = ("hamilton", "linear")   # adopted 2026-10-01 for the dominance principle


# --------------------------------------------------------------------------- #
# Winsorization
# --------------------------------------------------------------------------- #
def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.01) -> tuple[pd.Series, pd.DataFrame]:
    """Winsorize at the given tail shares (default 1 % each side).

    Returns ``(winsorized, affected)`` where ``affected`` lists the years whose value was
    clipped, with original and clipped values (Appendix table).
    """
    s = series.dropna()
    w = np.asarray(mstats.winsorize(s.values.astype(float), limits=[lower, upper]))
    out = pd.Series(w, index=s.index, name=series.name)
    changed = ~np.isclose(w, s.values)
    affected = pd.DataFrame({"year": s.index[changed], "original": s.values[changed], "winsorized": w[changed]})
    return out, affected


# --------------------------------------------------------------------------- #
# Detrending
# --------------------------------------------------------------------------- #
def hp_detrend(series: pd.Series, lamb: float = 100.0) -> pd.Series:
    """Hodrick–Prescott cycle component (λ = 100, annual data)."""
    s = series.dropna()
    cycle, _trend = hpfilter(s.values.astype(float), lamb=lamb)
    return pd.Series(np.asarray(cycle), index=s.index, name=f"{series.name}_hp")


def hamilton_detrend(series: pd.Series, h: int = 8, p: int = 4) -> pd.Series:
    """Hamilton (2018) regression filter: residual of OLS ``y_t ~ 1 + y_{t-h} … y_{t-h-p+1}``.

    The first ``h + p - 1`` observations have no residual (dropped, not NaN-filled).
    """
    s = series.dropna()
    y = s.values.astype(float)
    n = len(y)
    first = h + p - 1
    X = np.column_stack([np.ones(n - first)] + [y[first - h - j : n - h - j] for j in range(p)])
    Y = y[first:]
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    return pd.Series(resid, index=s.index[first:], name=f"{series.name}_hamilton")


def linear_detrend(series: pd.Series) -> pd.Series:
    """OLS linear trend removed (diagnostic alternative that leaves the K band intact)."""
    s = series.dropna()
    t = np.arange(len(s), dtype=float)
    resid = s.values - np.polyval(np.polyfit(t, s.values.astype(float), 1), t)
    return pd.Series(resid, index=s.index, name=f"{series.name}_linear")


def detrend(series: pd.Series, method: str, **kw) -> pd.Series:
    """Dispatch: ``method in {'hp', 'hamilton', 'linear'}``. First differences are deliberately absent.

    ⚠️ Gain of the filters on a long cycle (measured, cycle + noise, SNR 3, N = 154):
    HP λ=100 passes ≈ 2 % of a 50-year wave (≈ 16 % of 30 y), Hamilton h=8,p=4 passes a
    fraction that depends on the noise level. Both are *business-cycle* filters; see the
    calibration output and ``notes`` in CLAUDE.md before interpreting K-band results.
    """
    if method == "hp":
        return hp_detrend(series, **kw)
    if method == "hamilton":
        return hamilton_detrend(series, **kw)
    if method == "linear":
        return linear_detrend(series)
    raise ValueError(f"method must be one of ('hp', 'hamilton', 'linear'), got {method!r}")


def detrend_aligned(series: pd.Series, hp_lamb: float = 100.0, h: int = 8, p: int = 4,
                    methods: tuple[str, ...] = DETREND_METHODS) -> dict[str, pd.Series]:
    """Detrended series cut to the common support (start of the Hamilton residuals, 1882 for growth from 1871).

    The alignment to the Hamilton start is applied even when 'hamilton' is not in ``methods``,
    so that every variant has the same effective interval.
    """
    start = series.dropna().index[h + p - 1]
    out = {}
    for m in methods:
        if m == "hp":
            out[m] = hp_detrend(series, hp_lamb).loc[start:]
        elif m == "hamilton":
            out[m] = hamilton_detrend(series, h, p)
        elif m == "linear":
            out[m] = linear_detrend(series).loc[start:]
        else:
            raise ValueError(m)
    lens = {len(v) for v in out.values()}
    assert len(lens) == 1, lens
    return out


# --------------------------------------------------------------------------- #
# Stationarity
# --------------------------------------------------------------------------- #
@dataclass
class StationarityResult:
    adf_stat: float
    adf_p: float
    kpss_stat: float
    kpss_p: float

    @property
    def stationary(self) -> bool:
        """Both tests agree: ADF rejects a unit root (p < .05) and KPSS does not reject stationarity (p > .05)."""
        return self.adf_p < 0.05 and self.kpss_p > 0.05

    def as_dict(self) -> dict:
        return {"adf_stat": self.adf_stat, "adf_p": self.adf_p, "kpss_stat": self.kpss_stat,
                "kpss_p": self.kpss_p, "stationary": self.stationary}


def stationarity(series: pd.Series, regression: str = "c") -> StationarityResult:
    """ADF (autolag AIC) + KPSS (level, auto lags). KPSS p-values are truncated to [.01, .10] by statsmodels."""
    import warnings

    x = series.dropna().values.astype(float)
    adf_stat, adf_p, *_ = adfuller(x, regression=regression, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # InterpolationWarning when p is outside the table
        kpss_stat, kpss_p, *_ = kpss(x, regression=regression, nlags="auto")
    return StationarityResult(float(adf_stat), float(adf_p), float(kpss_stat), float(kpss_p))


# --------------------------------------------------------------------------- #
# Padding
# --------------------------------------------------------------------------- #
def pad_power_of_two(x: np.ndarray | pd.Series) -> tuple[np.ndarray, int, float]:
    """Mean-subtract, then zero-pad at the end to the next power of two.

    Returns ``(padded, N, mean)`` where ``N`` is the original length (used to trim the CWT).
    """
    v = np.asarray(x, dtype=float)
    assert not np.isnan(v).any(), "NaN in series before padding"
    n = len(v)
    n_pad = 2 ** int(np.ceil(np.log2(n)))
    mu = float(v.mean())
    padded = np.pad(v - mu, (0, n_pad - n), mode="constant")
    return padded, n, mu


# --------------------------------------------------------------------------- #
# Convenience: full Step-0 bundle for one series
# --------------------------------------------------------------------------- #
@dataclass
class Prepared:
    name: str
    raw: pd.Series
    winsorized: pd.Series
    winsor_affected: pd.DataFrame
    detrended: dict[str, pd.Series]            # 'hp', 'hamilton' — aligned
    stationarity: dict[str, StationarityResult]


def prepare(series: pd.Series, name: str | None = None, winsor: bool = True,
            hp_lamb: float = 100.0, h: int = 8, p: int = 4, methods: tuple[str, ...] = DETREND_METHODS) -> Prepared:
    """Winsorize (optional) → detrend (aligned) → stationarity tests."""
    name = name or str(series.name)
    raw = series.dropna().rename(name)
    if winsor:
        w, affected = winsorize(raw)
    else:
        w, affected = raw.copy(), pd.DataFrame(columns=["year", "original", "winsorized"])
    det = detrend_aligned(w, hp_lamb, h, p, methods)
    st = {m: stationarity(s) for m, s in det.items()}
    return Prepared(name, raw, w, affected, det, st)
