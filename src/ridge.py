"""Step 3: detection → ridge extraction → instantaneous frequency f(t) → bootstrap CI.

Two-stage architecture (spec v2.0):

* **3A Detection.** For each t, is there power in the K-wave band (30–80 y) exceeding the
  null threshold (Step 5) *and* inside the COI? If not, no f(t) is estimated at t (H0).
* **3Б Ridge.** ``ssqueezepy.ridge_extraction.extract_ridges`` (Iatsenko et al. 2016
  forward–backward tracking with a frequency-jump penalty) on the band-restricted
  transform; ridge points whose power is below the threshold, or outside the COI, or at a
  t without detected energy, are set to ``-1`` ("no ridge").
* **3В f(t)** from the phase increment of the ridge coefficients:
  ``f_t = angle(W_r[t]·conj(W_r[t-1])) / 2π`` (1/year) — no phase unwrapping.
* **3Г Bootstrap** of the *whole* pipeline (series → CWT → ridge → f(t)):
  - ``scheme='residual'`` (default; see CLAUDE.md): the long-wave component
    (Christiano–Fitzgerald band-pass 30–80 y) is held fixed and the residual is resampled
    with a stationary block bootstrap (short blocks keep the short-run autocorrelation);
  - ``scheme='block'``: stationary block bootstrap of the series itself (spec's original;
    blocks of 6–15 years destroy a ~50-year cycle, so its CI mostly reflects the null —
    kept for the sensitivity table, Step 8).
  The null threshold map is held fixed inside the bootstrap.

Interpretation helpers: share of NaN in f(t) (≥ 50 % → H0), sign of df/dt on the valid
points (LOESS-smoothed for display only; the change-point step uses the raw f(t)).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.cwt import KWAVE_BAND, CWTResult, compute_cwt
from src.nullmodels import NullResult

NO_RIDGE = -1


# --------------------------------------------------------------------------- #
# 3A — detection
# --------------------------------------------------------------------------- #
def detect_band_energy(res: CWTResult, null: NullResult, band: tuple[float, float] = KWAVE_BAND,
                       rule: str = "both") -> np.ndarray:
    """Bool (N,): significant power (inside COI) anywhere in ``band`` at time t."""
    sig = null.significant(res.power, rule) & res.coi
    return sig[res.band_mask(band)].any(axis=0)


# --------------------------------------------------------------------------- #
# 3Б — ridge
# --------------------------------------------------------------------------- #
def extract_ridge(res: CWTResult, band: tuple[float, float] = KWAVE_BAND, penalty: float = 2.0) -> np.ndarray:
    """Index (into ``res.periods``) of the single max-energy ridge, tracked inside ``band``."""
    from ssqueezepy.ridge_extraction import extract_ridges

    bm = res.band_mask(band)
    idx_band = np.flatnonzero(bm)
    W = res.W[bm].astype(np.complex128)
    r = extract_ridges(W, res.scales[bm], penalty=penalty, n_ridges=1, transform="cwt", parallel=False)
    return idx_band[np.asarray(r)[:, 0]]


def mask_ridge(ridge: np.ndarray, res: CWTResult, null: NullResult, has_energy: np.ndarray,
               rule: str = "both") -> np.ndarray:
    """Set ridge to ``NO_RIDGE`` where the ridge power is below threshold, outside COI or no energy was detected."""
    t = np.arange(res.N)
    power_on_ridge = res.power[ridge, t]
    thr_on_ridge = null.threshold(rule)[ridge, t]
    ok = (power_on_ridge > thr_on_ridge) & res.coi[ridge, t] & has_energy
    out = ridge.copy()
    out[~ok] = NO_RIDGE
    return out


# --------------------------------------------------------------------------- #
# 3В — instantaneous frequency
# --------------------------------------------------------------------------- #
def instantaneous_frequency(res: CWTResult, ridge: np.ndarray) -> np.ndarray:
    """f(t) in 1/year from the phase increment along the ridge; NaN where no ridge at t or t-1."""
    N = res.N
    t = np.arange(N)
    valid = ridge != NO_RIDGE
    Wr = np.where(valid, res.W[np.where(valid, ridge, 0), t], np.nan + 0j)
    f = np.full(N, np.nan)
    dphi = np.angle(Wr[1:] * np.conj(Wr[:-1]))
    f[1:] = dphi / (2 * np.pi)
    f[1:][~(valid[1:] & valid[:-1])] = np.nan
    return f


def ridge_period(res: CWTResult, ridge: np.ndarray) -> np.ndarray:
    """Period (years) of the ridge scale itself — coarse cross-check of 1/f(t)."""
    out = np.full(res.N, np.nan)
    v = ridge != NO_RIDGE
    out[v] = res.periods[ridge[v]]
    return out


# --------------------------------------------------------------------------- #
# Full single-series pipeline (used by bootstrap and calibration)
# --------------------------------------------------------------------------- #
@dataclass
class RidgeResult:
    years: np.ndarray
    has_energy: np.ndarray
    ridge: np.ndarray
    f_t: np.ndarray
    ridge_period: np.ndarray
    rule: str
    band: tuple[float, float]
    ci_lower: np.ndarray | None = None
    ci_upper: np.ndarray | None = None
    f_boot: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    feasible: np.ndarray | None = None   # bool (N,): some band period is outside the COI at t

    @property
    def nan_share(self) -> float:
        """Share of the whole series without an f(t) estimate."""
        return float(np.isnan(self.f_t).mean())

    @property
    def nan_share_feasible(self) -> float:
        """Share of NaN among the points where the K band is interpretable at all (outside the COI).

        ⚠️ With N = 141 and the Torrence–Compo COI (e-folding √2·s), a period λ is outside the
        cone only at distance d > λ/0.73 from both edges: a 30-year period on 1882–2022 is
        interpretable only in 1923–1981, a 50-year period in 4 central years, > 51 years never.
        The spec's "NaN on ≥ 50 % of the series → H0" is therefore evaluated on the feasible
        points; the raw share is reported alongside.
        """
        if self.feasible is None or not self.feasible.any():
            return 1.0
        return float(np.isnan(self.f_t[self.feasible]).mean())

    def to_frame(self) -> pd.DataFrame:
        d = {"has_energy": self.has_energy, "ridge_period": self.ridge_period, "f_t": self.f_t,
             "period_from_f": np.where(np.isfinite(self.f_t) & (self.f_t > 0), 1 / np.where(self.f_t > 0, self.f_t, np.nan), np.nan)}
        if self.ci_lower is not None:
            d["f_ci_lower"], d["f_ci_upper"] = self.ci_lower, self.ci_upper
        return pd.DataFrame(d, index=pd.Index(self.years, name="year"))


def ridge_pipeline(res: CWTResult, null: NullResult, band: tuple[float, float] = KWAVE_BAND,
                   rule: str = "both", penalty: float = 2.0) -> RidgeResult:
    has = detect_band_energy(res, null, band, rule)
    r = extract_ridge(res, band, penalty)
    r = mask_ridge(r, res, null, has, rule)
    f = instantaneous_frequency(res, r)
    feasible = res.coi[res.band_mask(band)].any(axis=0)
    return RidgeResult(res.years, has, r, f, ridge_period(res, r), rule, band, feasible=feasible)


def pipeline_from_series(x: np.ndarray, years: np.ndarray, null: NullResult, omega0: float, periods: np.ndarray,
                         band: tuple[float, float], rule: str, penalty: float, coi_rule: str = "efolding") -> np.ndarray:
    """series → CWT → ridge → f(t), with a fixed null threshold map. Returns f(t)."""
    res = compute_cwt(pd.Series(x, index=years), omega0=omega0, periods=periods, coi_rule=coi_rule)
    return ridge_pipeline(res, null, band, rule, penalty).f_t


# --------------------------------------------------------------------------- #
# 3Г — bootstrap of the whole pipeline
# --------------------------------------------------------------------------- #
def long_wave_component(x: np.ndarray, low: float = 30.0, high: float = 80.0) -> np.ndarray:
    """Christiano–Fitzgerald band-pass (periods ``low``–``high``) of the mean-subtracted series."""
    from statsmodels.tsa.filters.cf_filter import cffilter

    cycle, _trend = cffilter(x - x.mean(), low=low, high=high, drift=False)
    return np.asarray(cycle)


def block_resample(x: np.ndarray, B: int, rng: np.random.Generator, block_length: float | str = "auto") -> np.ndarray:
    """Stationary block bootstrap (Politis & Romano 1994) of ``x`` → (B, N). ``'auto'``: Politis–White optimal length."""
    from arch.bootstrap import StationaryBootstrap, optimal_block_length

    if block_length == "auto":
        block_length = float(optimal_block_length(x)["stationary"].iloc[0])
        block_length = max(block_length, 1.0)
    bs = StationaryBootstrap(block_length, x, seed=int(rng.integers(0, 2**31 - 1)))
    out = np.empty((B, len(x)))
    for b, (pos, _kw) in enumerate(bs.bootstrap(B)):
        out[b] = pos[0]
    return out


def bootstrap_ft(series: pd.Series, res: CWTResult, null: NullResult, B: int = 500, scheme: str = "residual",
                 block_length: float | str = "auto", band: tuple[float, float] = KWAVE_BAND, rule: str = "both",
                 penalty: float = 2.0, seed: int = 42, cf_band: tuple[float, float] = (30.0, 80.0)) -> tuple[np.ndarray, dict]:
    """(B, N) array of bootstrap f(t) (NaN where no ridge) and a dict with the scheme parameters."""
    rng = np.random.default_rng(seed)
    x = series.dropna().values.astype(float)
    assert len(x) == res.N
    if scheme == "residual":
        comp = long_wave_component(x, *cf_band)
        resid = x - comp
        samples = comp[None, :] + block_resample(resid, B, rng, block_length)
    elif scheme == "block":
        samples = block_resample(x, B, rng, block_length)
    else:
        raise ValueError(scheme)
    f_boot = np.empty((B, res.N))
    for b in range(B):
        f_boot[b] = pipeline_from_series(samples[b], res.years, null, res.omega0, res.periods, band, rule, penalty,
                                         res.coi_rule)
    meta = {"scheme": scheme, "block_length": block_length, "B": B, "cf_band": cf_band if scheme == "residual" else None}
    return f_boot, meta


def add_bootstrap_ci(rr: RidgeResult, f_boot: np.ndarray, meta: dict, alpha: float = 0.05) -> RidgeResult:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # all-NaN columns
        rr.ci_lower = np.nanpercentile(f_boot, 100 * alpha / 2, axis=0)
        rr.ci_upper = np.nanpercentile(f_boot, 100 * (1 - alpha / 2), axis=0)
    rr.f_boot = f_boot
    rr.meta.update(meta)
    rr.meta["boot_valid_share"] = float(np.isfinite(f_boot).mean())
    return rr


# --------------------------------------------------------------------------- #
# Interpretation
# --------------------------------------------------------------------------- #
def loess_smooth(f_t: np.ndarray, frac: float = 0.1) -> np.ndarray:
    """LOESS of the valid f(t) points (display / interpretation only). NaN preserved."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    out = np.full_like(f_t, np.nan)
    v = np.isfinite(f_t)
    if v.sum() < 5:
        return out
    t = np.flatnonzero(v).astype(float)
    sm = lowess(f_t[v], t, frac=frac, return_sorted=False)
    out[v] = sm
    return out


def df_dt_sign(f_t: np.ndarray, years: np.ndarray, rel_tol: float = 0.10) -> dict:
    """OLS slope of f(t) on the valid points and its sign.

    The sign is decided by the **relative change of f over the valid span**
    (``slope × span / mean f``): ``|Δf/f| < rel_tol`` → "≈0" (a 10 % change of frequency is
    below the ±5-year resolution of a ~50-year period on this series, brief §5.2а). The
    OLS t-statistic is reported for information only — f(t) is strongly autocorrelated, so
    it overstates significance; the bootstrap share of positive slopes is the proper
    uncertainty measure.
    """
    v = np.isfinite(f_t)
    n = int(v.sum())
    if n < 10:
        return {"n_valid": n, "slope": np.nan, "t_stat": np.nan, "rel_change": np.nan, "sign": "insufficient"}
    x = years[v].astype(float)
    y = f_t[v]
    X = np.column_stack([np.ones(n), x - x.mean()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    se = np.sqrt(resid @ resid / (n - 2) / ((x - x.mean()) ** 2).sum())
    t = beta[1] / se if se > 0 else np.nan
    rel = float(beta[1] * (x.max() - x.min()) / y.mean()) if y.mean() > 0 else np.nan
    sign = "≈0" if abs(rel) < rel_tol else ("+" if beta[1] > 0 else "−")
    return {"n_valid": n, "slope": float(beta[1]), "t_stat": float(t), "rel_change": rel, "sign": sign}


def classify(rr: RidgeResult) -> dict:
    """H0 (NaN ≥ 50 %), H1 (stable, df/dt ≈ 0), H2 (df/dt > 0 → period compression), or 'H1/H3' (df/dt < 0)."""
    s = df_dt_sign(rr.f_t, rr.years)
    if rr.nan_share_feasible >= 0.5:
        label = "H0 (no sustained significant ridge)"
    elif s["sign"] == "≈0":
        label = "H1 (stable period)"
    elif s["sign"] == "+":
        label = "H2 (period compression)"
    else:
        label = "period lengthening (df/dt < 0)"
    return {"nan_share": rr.nan_share, "nan_share_feasible": rr.nan_share_feasible,
            "n_feasible": int(rr.feasible.sum()) if rr.feasible is not None else 0, **s, "label": label}


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot_ft(rr: RidgeResult, path, title: str = "", loess_frac: float = 0.1, source: str = "Maddison Project 2023 / World Bank"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.2))
    yrs = rr.years
    h0 = ~np.isfinite(rr.f_t)
    ax.fill_between(yrs, 0, 1, where=h0, transform=ax.get_xaxis_transform(), color="0.92", label="H0 region (no significant ridge)")
    if rr.ci_lower is not None:
        ax.fill_between(yrs, rr.ci_lower, rr.ci_upper, color="C0", alpha=0.25, label="95 % bootstrap CI")
    ax.plot(yrs, rr.f_t, ".", color="C0", ms=4, label="f(t), raw")
    sm = loess_smooth(rr.f_t, loess_frac)
    ax.plot(yrs, sm, color="C3", lw=2, label=f"LOESS span {loess_frac}")
    for T in (30, 50, 80):
        ax.axhline(1 / T, color="0.7", lw=0.6, ls=":")
        ax.text(yrs[0], 1 / T, f" {T} y", fontsize=7, va="bottom", color="0.4")
    ax.set_ylim(0, 1 / 20)
    ax.set_ylabel("instantaneous frequency, 1/year")
    ax.set_xlabel(f"year ({yrs.min()}–{yrs.max()})")
    ax.set_title(title or "Instantaneous frequency of the K-band ridge")
    ax.legend(fontsize=7, loc="upper left")
    fig.text(0.01, 0.005, f"Source: {source}. Band {rr.band[0]:g}–{rr.band[1]:g} y, significance rule: {rr.rule}.", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
