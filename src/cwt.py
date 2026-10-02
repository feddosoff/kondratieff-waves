"""Step 2: Continuous Wavelet Transform (Morlet ω₀ = 6) with COI, Torrence & Compo normalisation.

Library: ``ssqueezepy`` for both CWT and (Step 3) ridge extraction — one ecosystem.

Conventions (verified numerically, see ``tests/test_cwt.py``):

* ssqueezepy's Morlet with ``mu = ω₀`` peaks at ``scale·ω = mu`` → **Fourier period
  λ = 2π·scale / ω₀**. We work in periods (years) throughout and convert to scales with
  ``scales = ω₀·periods / 2π``.
* ``l1_norm=False`` (L2 normalisation) gives a flat expected power for white noise across
  scales (≈ σ²), which is the Torrence & Compo (1998) convention. ``l1_norm=True`` does not.
* Padding is done here (mean-subtract + zero-pad to the next power of two, Step 0) and
  ``padtype=None`` is passed to ssqueezepy; the transform is trimmed back to ``N``.
* Cone of influence (T&C Table 1, Morlet): e-folding time ``√2·s`` with
  ``s = λ·(ω₀ + √(2+ω₀²)) / 4π``. At distance ``d`` from an edge, periods
  ``λ > d·4π / (√2·(ω₀ + √(2+ω₀²)))`` ≈ ``0.73·d`` (ω₀ = 6) are inside the cone and are
  **not interpreted**.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import pad_power_of_two

DEFAULT_OMEGA0 = 6.0
PERIOD_MIN, PERIOD_MAX, N_PERIODS = 8.0, 100.0, 64
KWAVE_BAND = (30.0, 80.0)  # K-wave band with margin (Step 3A)


def make_periods(pmin: float = PERIOD_MIN, pmax: float = PERIOD_MAX, n: int = N_PERIODS) -> np.ndarray:
    """Log-spaced Fourier periods (years), ascending, at least 50 points."""
    assert n >= 50, "spec: at least 50 scale points"
    return np.geomspace(pmin, pmax, n)


def periods_to_scales(periods: np.ndarray, omega0: float = DEFAULT_OMEGA0) -> np.ndarray:
    return omega0 * np.asarray(periods, float) / (2 * np.pi)


def scales_to_periods(scales: np.ndarray, omega0: float = DEFAULT_OMEGA0) -> np.ndarray:
    return 2 * np.pi * np.asarray(scales, float) / omega0


def fourier_factor(omega0: float = DEFAULT_OMEGA0) -> float:
    """λ / s for the Morlet wavelet (T&C 1998, Table 1)."""
    return 4 * np.pi / (omega0 + np.sqrt(2 + omega0**2))


COI_RULES = ("efolding", "period")


def coi_period(N: int, omega0: float = DEFAULT_OMEGA0, rule: str = "efolding") -> np.ndarray:
    """Largest interpretable period at each time index.

    ``rule='efolding'`` (default, Torrence & Compo): e-folding distance ``√2·s`` → λ < 0.73·d.
    ``rule='period'``: the looser "one period from the edge" convention → λ < d. Kept only
    for the sensitivity discussion: with N = 141 the e-folding rule leaves no interpretable
    point for periods > 51 years.
    """
    d = np.minimum(np.arange(N), N - 1 - np.arange(N)).astype(float)
    d = np.maximum(d, 1e-9)
    if rule == "efolding":
        return fourier_factor(omega0) / np.sqrt(2) * d
    if rule == "period":
        return d
    raise ValueError(rule)


def coi_mask(N: int, periods: np.ndarray, omega0: float = DEFAULT_OMEGA0, rule: str = "efolding") -> np.ndarray:
    """Boolean (n_periods, N): True where the point is **outside** the cone (interpretable)."""
    cp = coi_period(N, omega0, rule)
    return periods[:, None] < cp[None, :]


def _wavelet(omega0: float):
    from ssqueezepy import Wavelet

    return Wavelet(("morlet", {"mu": float(omega0)}))


def cwt_batch(X: np.ndarray, periods: np.ndarray, omega0: float = DEFAULT_OMEGA0,
              batch: int = 500) -> np.ndarray:
    """CWT of rows of ``X`` (B, N): mean-subtract, zero-pad, transform, trim. Returns complex (B, n_periods, N).

    Used by the null models (Step 5) and the bootstrap (Step 3Г) so every realisation
    goes through exactly the pipeline applied to the data.
    """
    from ssqueezepy import cwt

    X = np.atleast_2d(np.asarray(X, float))
    B, N = X.shape
    n_pad = 2 ** int(np.ceil(np.log2(N)))
    scales = periods_to_scales(periods, omega0)
    wav = _wavelet(omega0)
    out = np.empty((B, len(periods), N), dtype=np.complex64)
    for i in range(0, B, batch):
        xb = X[i : i + batch]
        xb = np.pad(xb - xb.mean(axis=1, keepdims=True), ((0, 0), (0, n_pad - N)))
        W, _ = cwt(xb, wav, scales=scales, l1_norm=False, padtype=None, astensor=False, nan_checks=False)
        out[i : i + batch] = W[..., :N]
    return out


@dataclass
class CWTResult:
    W: np.ndarray            # complex (n_periods, N), trimmed to the original length
    power: np.ndarray        # |W|²
    periods: np.ndarray      # years
    scales: np.ndarray       # ssqueezepy scales
    years: np.ndarray        # time axis
    coi: np.ndarray          # bool (n_periods, N): True = interpretable
    coi_period: np.ndarray   # (N,)
    omega0: float
    mean: float
    name: str = ""
    coi_rule: str = "efolding"

    @property
    def N(self) -> int:
        return self.W.shape[1]

    def band_mask(self, band: tuple[float, float] = KWAVE_BAND) -> np.ndarray:
        return (self.periods >= band[0]) & (self.periods <= band[1])


def compute_cwt(series: pd.Series, omega0: float = DEFAULT_OMEGA0, periods: np.ndarray | None = None,
                name: str | None = None, coi_rule: str = "efolding") -> CWTResult:
    """CWT of one (detrended, winsorized) series. ``series`` must have no NaN."""
    periods = make_periods() if periods is None else np.asarray(periods, float)
    s = series.dropna()
    x = s.values.astype(float)
    N = len(x)
    padded, N_, mu = pad_power_of_two(x)
    assert N_ == N
    W = cwt_batch(x[None, :], periods, omega0)[0].astype(np.complex128)
    assert W.shape[1] == N, "CWT must be trimmed to the original length"
    return CWTResult(
        W=W, power=np.abs(W) ** 2, periods=periods, scales=periods_to_scales(periods, omega0),
        years=s.index.values, coi=coi_mask(N, periods, omega0, coi_rule), coi_period=coi_period(N, omega0, coi_rule),
        omega0=omega0, mean=mu, name=name or str(series.name), coi_rule=coi_rule,
    )


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot_power(res: CWTResult, path: Path, significance: np.ndarray | None = None,
               ridge_period: np.ndarray | None = None, title: str | None = None,
               source: str = "Maddison Project 2023 / World Bank", null_label: str = "AR(1)") -> Path:
    """Power spectrum (time × period, log y), COI hatched, optional 95 % significance contour and ridge."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    T, P = np.meshgrid(res.years, res.periods)
    pw = res.power / res.power[res.coi].mean() if res.coi.any() else res.power
    cf = ax.contourf(T, P, pw, levels=20, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="wavelet power (relative to mean inside COI)")
    if significance is not None:
        ax.contour(T, P, significance.astype(float), levels=[0.5], colors="w", linewidths=1.2)
    if ridge_period is not None:
        ax.plot(res.years, ridge_period, color="r", lw=1.5, label="ridge")
        ax.legend(loc="upper right", fontsize=8)
    ax.fill_between(res.years, res.coi_period, res.periods.max(), facecolor="none", hatch="//",
                    edgecolor="w", linewidth=0.3, alpha=0.6)
    ax.plot(res.years, res.coi_period, color="w", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(res.periods.min(), res.periods.max())
    ax.set_ylabel("period, years")
    ax.set_xlabel(f"year ({res.years.min()}–{res.years.max()})")
    ax.set_title(title or f"{res.name}: Morlet CWT power, ω₀ = {res.omega0:g}")
    fig.text(0.01, 0.005, f"Source: {source}. Hatched: cone of influence (not interpreted). "
                           f"White contour: power above the 95th percentile of the {null_label} null.", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
