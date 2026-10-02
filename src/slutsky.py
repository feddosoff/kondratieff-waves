"""Slutsky–Yule check of the Korotayev et al. (2020) visual method on their own window.

Their evidence for K-waves in 1960–2014 is the shape of a LOWESS curve (triweight, 50 % of points ≈ 27-year
window on 54 years) fitted to annual growth, or a 9-year MA of deviations from a linear trend (their Fig. 3).
A smoother that wide turns any persistent noise into slow "waves" (Slutsky 1937; Yule 1927). This module asks
how often an AR(1) process with the persistence and variance of the actual series produces a wave at least
as pronounced as the observed one.

For each series (World Bank WLD / HIC / LMY / LMY ex China, 1961–2014, raw growth as in the paper):

1. remove the OLS linear trend (their own decomposition: trend + wave), residual ``e``;
2. statistics of the LOWESS fit ``L`` of ``e`` (``frac`` = 0.5, triweight):
   * ``swing``  = max L − min L (pp), the visual amplitude of the wave;
   * ``r2``     = var(L) / var(e), share of the detrended variance carried by the wave;
   * ``turns``  = number of interior extrema of L (a 50-year wave on 54 years gives 1–2);
3. AR(1) null: φ = lag-1 autocorrelation of ``e``, innovations N(0, σ²(1 − φ²)), same length, B replicates,
   each detrended and smoothed exactly like the data; one-sided p = P(stat_null ≥ stat_obs).

The same is done for the 9-year MA of the trend residuals (their Fig. 3 / Fig. 6 technique).

Output: ``data/processed/slutsky_korotayev.csv``, ``figures/fig_slutsky_korotayev.png``.
Run ``python -m src.slutsky`` (``--B`` default 10 000).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import data
from src.baseline import BASELINE_END, lowess_triweight, moving_average

FIG_DIR = data.ROOT / "figures"
START = 1961


def _detrend(y: np.ndarray) -> np.ndarray:
    t = np.arange(len(y), dtype=float)
    b, a = np.polyfit(t, y, 1)
    return y - (a + b * t)


def _stats(e: np.ndarray, years: np.ndarray, frac: float) -> dict:
    L = lowess_triweight(pd.Series(e, index=years), frac).values
    d = np.diff(L)
    turns = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))
    ma = moving_average(pd.Series(e, index=years), 9).dropna().values
    return {"swing": L.max() - L.min(), "r2": L.var() / e.var(), "turns": turns, "ma9_swing": ma.max() - ma.min()}


def series_1961_2014() -> dict[str, pd.Series]:
    from src.robustness import ensure_worldbank_codes

    wb = ensure_worldbank_codes(["CHN"])
    lv = {"world (WB WLD)": wb["WLD"], "developed (WB HIC)": wb["HIC"], "developing (WB LMY)": wb["LMY"],
          "developing ex China (LMY − CHN)": wb["LMY"] - wb["CHN"]}
    return {k: data.growth_rates(v).loc[START:BASELINE_END].dropna() for k, v in lv.items()}


def run(B: int = 10_000, frac: float = 0.5, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    rows, nulls = [], {}
    for name, g in series_1961_2014().items():
        y, years = g.values.astype(float), g.index.values
        e = _detrend(y)
        obs = _stats(e, years, frac)
        phi = float(np.corrcoef(e[:-1], e[1:])[0, 1])
        sig = e.std(ddof=1) * np.sqrt(max(1 - phi**2, 1e-6))
        n = len(e)
        sims = {k: np.empty(B) for k in obs}
        for b in range(B):
            x = np.empty(n + 100)
            x[0] = 0.0
            eps = rng.normal(0, sig, n + 100)
            for t in range(1, n + 100):
                x[t] = phi * x[t - 1] + eps[t]
            s = _stats(_detrend(x[100:]), years, frac)
            for k in obs:
                sims[k][b] = s[k]
        nulls[name] = (obs, sims)
        rows.append({"series": name, "years": f"{years.min()}–{years.max()}", "N": n, "ar1_phi": phi,
                     **{f"{k}_obs": v for k, v in obs.items()},
                     **{f"{k}_p": float(np.mean(sims[k] >= obs[k])) for k in ("swing", "r2", "ma9_swing")},
                     **{f"{k}_null_median": float(np.median(sims[k])) for k in ("swing", "r2", "ma9_swing")},
                     "turns_null_share_1_2": float(np.mean((sims["turns"] >= 1) & (sims["turns"] <= 2))),
                     "B": B, "frac": frac})
    return pd.DataFrame(rows), nulls


def plot(nulls: dict, path=FIG_DIR / "fig_slutsky_korotayev.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(nulls), figsize=(3.4 * len(nulls), 3.2), sharey=True)
    for ax, (name, (obs, sims)) in zip(np.atleast_1d(axes), nulls.items()):
        ax.hist(sims["r2"], bins=60, color="0.75", density=True, label="AR(1) null")
        ax.axvline(obs["r2"], color="C3", lw=2, label=f"observed, p = {np.mean(sims['r2'] >= obs['r2']):.2f}")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("variance share of LOWESS wave")
        ax.legend(fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("density")
    fig.text(0.01, 0.005, "World Bank WDI, 1961–2014. Linear trend removed; LOWESS triweight, 50 % of points "
             "(Korotayev et al. 2020). Null: AR(1) with the series' φ and variance.", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--B", type=int, default=10_000)
    p.add_argument("--frac", type=float, default=0.5)
    a = p.parse_args(argv)
    df, nulls = run(B=a.B, frac=a.frac)
    df.to_csv(data.PROCESSED_DIR / "slutsky_korotayev.csv", index=False, float_format="%.4f")
    plot(nulls)
    cols = ["series", "ar1_phi", "swing_obs", "swing_null_median", "swing_p", "r2_obs", "r2_null_median", "r2_p",
            "ma9_swing_obs", "ma9_swing_p", "turns_obs", "turns_null_share_1_2"]
    print(df[cols].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
