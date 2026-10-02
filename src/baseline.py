"""Step 1: reproduce the Korotayev, Bilyuga & Shishkina (2020) baseline, 1960–2014.

Korotayev et al. (2020, *Journal of Globalization Studies* 11(1): 33–63) plot annual
GDP growth rates (% per year) with a **LOWESS** smoother (triweight kernel, SPSS
default) for:

* world GDP (Fig. 1a/1b: 1945–2014, Maddison 2010 + World Bank 2019; LOWESS, triweight, 50 %),
* economically developed countries = World Bank "High income: OECD" (Fig. 2, 1961–2014,
  linear trend y = −0.076x + 154.17, R² = 0.40; Fig. 3 = deviations from it, 9-year MA),
* developing countries = World Bank "Low & middle income" (Fig. 8, 1961–2014).

Their finding: K-wave dynamics are visible in world and developing-country growth, while
developed countries show a monotone downward trend with K-waves "hardly visible".

This module applies exactly that smoothing to **raw, non-winsorized** growth rates
(system prompt, Step 1) so the baseline is comparable with their figures. Because the
article is built on World Bank aggregates and ours on a constant Maddison sample, the
comparison is at the level of the *pattern* (LOWESS shape, sign of the linear trend);
when the World Bank cache is present the same routine can be run on ``HIC``/``LMY``
(``run(source="worldbank")``). Values digitised from the paper by ``src/digitize_korotayev.py``
(``data/raw/korotayev2020_fig{1,2,8}.csv`` + ``fig1_lowess``) are overlaid; the summary reports
RMSE/bias/correlation of our annual series against the paper's points and of our LOWESS
against their Fig. 1b curve. ``smoother_check`` tests the smoother alone on their points.

Also provided: a centred 9-year moving average (the "classical" smoother named in the
pipeline spec) and an OLS linear trend with slope and R².

Run ``python -m src.baseline``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import data

FIG_DIR = data.ROOT / "figures"
BASELINE_START, BASELINE_END = 1960, 2014

# Kondratieff phase dating used by Korotayev and co-authors (vertical guides on figures).
K_PHASES: list[tuple[int, str]] = [(1973, "4th K: A→B"), (1991, "5th K: B→A"), (2008, "5th K: A→B")]


# --------------------------------------------------------------------------- #
# Smoothers
# --------------------------------------------------------------------------- #
def lowess_triweight(y: pd.Series, frac: float = 0.5, degree: int = 1, iterations: int = 0) -> pd.Series:
    """LOWESS with a **triweight** kernel ``(1-u²)³`` (SPSS default), local polynomial of ``degree``.

    ``frac`` is the share of points used in each local fit (SPSS "% of points to fit",
    default 50 %). ``iterations`` robustness passes with bisquare weights on the residuals
    (Cleveland 1979; scale = 6·median|residual|). Differs from ``statsmodels`` lowess, which
    uses the tricube kernel. NaN values are dropped before fitting.

    Default ``iterations=0``: on the digitised Fig. 1b points of Korotayev et al. (2020) the plain
    fit reproduces their curve to RMSE ≈ 0.035 pp; robust passes make it slightly worse
    (``smoother_check``), so SPSS did not use them.
    """
    s = y.dropna()
    x = s.index.values.astype(float)
    v = s.values.astype(float)
    n = len(v)
    k = max(int(np.ceil(frac * n)), degree + 2)
    robust = np.ones(n)
    for _ in range(iterations + 1):
        out = np.empty(n)
        for i in range(n):
            d = np.abs(x - x[i])
            h = np.sort(d)[k - 1]
            u = d / h if h > 0 else np.zeros_like(d)
            w = np.where(u < 1, (1 - u**2) ** 3, 0.0) * robust
            X = np.vander(x - x[i], degree + 1)  # columns: (x-xi)^degree … 1
            sw = np.sqrt(w)
            beta, *_ = np.linalg.lstsq(X * sw[:, None], v * sw, rcond=None)
            out[i] = beta[-1]
        resid = v - out
        scale = 6 * np.median(np.abs(resid))
        if scale <= 0:
            break
        r = resid / scale
        robust = np.where(np.abs(r) < 1, (1 - r**2) ** 2, 0.0)
    return pd.Series(out, index=s.index, name=f"lowess_triweight_{frac:g}")


def moving_average(y: pd.Series, window: int = 9) -> pd.Series:
    """Centred simple moving average; NaN at the edges (no shrinking window)."""
    return y.rolling(window, center=True).mean().rename(f"ma{window}")


@dataclass
class Trend:
    slope: float          # percentage points per year
    intercept: float
    r2: float
    fitted: pd.Series

    def equation(self) -> str:
        return f"y = {self.intercept:.3f} + {self.slope:+.4f}·t  (R² = {self.r2:.3f})"


def linear_trend(y: pd.Series) -> Trend:
    """OLS linear trend on the calendar year; returns slope (pp/year), intercept, R² and fit."""
    s = y.dropna()
    x = s.index.values.astype(float)
    slope, intercept = np.polyfit(x, s.values, 1)
    fit = intercept + slope * x
    ss_res = ((s.values - fit) ** 2).sum()
    ss_tot = ((s.values - s.values.mean()) ** 2).sum()
    return Trend(slope, intercept, 1 - ss_res / ss_tot, pd.Series(fit, index=s.index, name="trend"))


# --------------------------------------------------------------------------- #
# Baseline run
# --------------------------------------------------------------------------- #
@dataclass
class BaselineResult:
    series: dict[str, pd.Series]              # raw growth per label
    lowess: dict[str, pd.Series]
    ma: dict[str, pd.Series]
    trend: dict[str, Trend]
    reference: dict[str, pd.Series]           # digitised Korotayev values, if any
    summary: pd.DataFrame


REF_FIGS = {"world": "fig1", "developed": "fig2", "developing": "fig8"}


def _load_reference(raw_dir: Path = data.RAW_DIR) -> dict[str, pd.Series]:
    """Digitised Korotayev et al. (2020) values (``src/digitize_korotayev.py``), keyed by series label.

    ``fig1`` = world (Fig. 1b points), ``fig2`` = High income OECD, ``fig8`` = Low & middle income;
    ``world_lowess`` = their LOWESS curve of Fig. 1b.
    """
    ref = {}
    for label, fig in REF_FIGS.items():
        p = raw_dir / f"korotayev2020_{fig}.csv"
        if p.exists():
            ref[label] = pd.read_csv(p).set_index("year")["value"].rename(f"{label} ({fig})")
    p = raw_dir / "korotayev2020_fig1_lowess.csv"
    if p.exists():
        ref["world_lowess"] = pd.read_csv(p).set_index("year")["lowess"].rename("world LOWESS (fig1b)")
    return ref


def _rmse(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    """RMSE, mean difference (a − b) and number of common years."""
    j = pd.concat([a, b], axis=1).dropna()
    d = j.iloc[:, 0] - j.iloc[:, 1]
    return float(np.sqrt((d**2).mean())), float(d.mean()), len(d)


def smoother_check(frac: float = 0.5, iterations: tuple[int, ...] = (0, 1, 2, 3, 5)) -> pd.DataFrame:
    """Our LOWESS on the digitised Fig. 1b points vs the digitised Fig. 1b curve (tests the smoother alone)."""
    ref = _load_reference()
    if "world" not in ref or "world_lowess" not in ref:
        return pd.DataFrame()
    rows = []
    for it in iterations:
        rmse, bias, n = _rmse(lowess_triweight(ref["world"], frac=frac, iterations=it), ref["world_lowess"])
        rows.append({"frac": frac, "iterations": it, "rmse": rmse, "bias": bias, "n": n})
    return pd.DataFrame(rows)


def run(
    source: str = "sample",
    start: int = BASELINE_START,
    end: int = BASELINE_END,
    frac: float = 0.5,
    ma_window: int = 9,
) -> BaselineResult:
    """``source='sample'``: our constant-sample aggregates (Maddison). ``'worldbank'``: WLD/HIC/LMY."""
    if source == "sample":
        g = data.load_growth()
        series = {"world": g["world"], "developed": g["developed"], "developing": g["developing"]}
    elif source == "worldbank":
        wb = data.load_worldbank()
        if wb is None:
            raise FileNotFoundError("World Bank cache missing: run `python -m src.data --fetch-wb`")
        wg = data.growth_rates(wb)
        series = {"world": wg["WLD"], "developed": wg["HIC"], "developing": wg["LMY"]}
    else:
        raise ValueError(source)
    series = {k: v.loc[start:end].dropna() for k, v in series.items()}

    lowess = {k: lowess_triweight(v, frac=frac) for k, v in series.items()}
    ma = {k: moving_average(v, ma_window) for k, v in series.items()}
    trend = {k: linear_trend(v) for k, v in series.items()}
    reference = _load_reference()

    rows = []
    for k, v in series.items():
        t = trend[k]
        row = {"series": k, "source": source, "years": f"{v.index.min()}–{v.index.max()}",
               "mean_growth": v.mean(), "trend_slope_pp_per_year": t.slope, "trend_r2": t.r2,
               "lowess_first": lowess[k].iloc[0], "lowess_last": lowess[k].iloc[-1]}
        if k in reference:
            # Annual data vs the paper's points (data reproduction), over the common years.
            row["ref_fig"] = REF_FIGS[k]
            row["rmse_raw_vs_paper"], row["bias_raw_vs_paper"], row["n_common"] = _rmse(v, reference[k])
            row["corr_raw_vs_paper"] = float(pd.concat([v, reference[k]], axis=1).dropna().corr().iloc[0, 1])
        if k == "world" and "world_lowess" in reference:
            row["rmse_lowess_vs_paper"], row["bias_lowess_vs_paper"], _ = _rmse(lowess[k], reference["world_lowess"])
        rows.append(row)
    return BaselineResult(series, lowess, ma, trend, reference, pd.DataFrame(rows))


def plot(res: BaselineResult, path: Path = FIG_DIR / "fig_baseline_reproduction.png",
         source_note: str = "Maddison Project 2023 (constant sample)") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(res.series)
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 3.4 * len(labels)), sharex=True)
    for ax, k in zip(np.atleast_1d(axes), labels):
        v = res.series[k]
        ax.plot(v.index, v.values, color="0.55", lw=1, marker="o", ms=2.5, label="annual GDP growth, %")
        ax.plot(res.lowess[k].index, res.lowess[k].values, color="C3", lw=2.2,
                label=f"LOWESS, triweight, {res.lowess[k].name.split('_')[-1]} of points (Korotayev et al. 2020)")
        ax.plot(res.ma[k].index, res.ma[k].values, color="C0", lw=1.4, ls="--", label=f"{res.ma[k].name[2:]}-year centred MA")
        t = res.trend[k]
        ax.plot(t.fitted.index, t.fitted.values, color="k", lw=1, ls=":", label=f"linear trend: {t.equation()}")
        if k in res.reference:
            rv = res.reference[k]
            ax.plot(rv.index, rv.values, color="C2", lw=0, marker="s", ms=3,
                    label=f"Korotayev et al. 2020, {rv.name}, digitised")
        if k == "world" and "world_lowess" in res.reference:
            rv = res.reference["world_lowess"]
            ax.plot(rv.index, rv.values, color="C2", lw=1.8, label="their LOWESS (Fig. 1b), digitised")
        for yr, txt in K_PHASES:
            ax.axvline(yr, color="0.8", lw=0.8)
            ax.text(yr + 0.3, ax.get_ylim()[1] * 0.92, txt, fontsize=7, color="0.4")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{k}: GDP growth rate, {v.index.min()}–{v.index.max()}")
        ax.set_ylabel("% per year")
        ax.legend(fontsize=7, loc="lower left")
    np.atleast_1d(axes)[-1].set_xlabel("year")
    fig.text(0.01, 0.005, f"Source: {source_note}. Raw (non-winsorized) growth rates.", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["sample", "worldbank"], default="sample")
    p.add_argument("--frac", type=float, default=0.5, help="LOWESS share of points (SPSS default 0.5)")
    a = p.parse_args(argv)
    res = run(source=a.source, frac=a.frac)
    note = "Maddison Project 2023 (constant sample)" if a.source == "sample" else "World Bank WDI (WLD, HIC, LMY)"
    suffix = "" if a.source == "sample" else "_worldbank"
    path = plot(res, FIG_DIR / f"fig_baseline_reproduction{suffix}.png", note)
    res.summary.to_csv(data.PROCESSED_DIR / f"baseline_summary{suffix}.csv", index=False, float_format="%.4f")
    print(res.summary.round(3).to_string(index=False))
    sc = smoother_check(frac=a.frac)
    if not sc.empty:
        sc.to_csv(data.PROCESSED_DIR / "baseline_smoother_check.csv", index=False, float_format="%.4f")
        print("\nSmoother check (our LOWESS on digitised Fig. 1b points vs their curve):\n", sc.round(3).to_string(index=False))
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
