"""Black-and-white figures with Russian labels for the almanac article → ``paper/figures_iim/``.

Run from the repo root after ``python -m src.almanac`` and ``python -m src.patents``: ``python paper/make_figures_iim.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, per_capita, patents  # noqa: E402
from src import phase_test as pt  # noqa: E402
from src.baseline import lowess_triweight, moving_average  # noqa: E402
from src.calibration import run_case  # noqa: E402
from src.cwt import coi_period, compute_cwt, make_periods  # noqa: E402
from src.nullmodels import run_null_models  # noqa: E402
from src.preprocess import prepare  # noqa: E402
from src.ridge import long_wave_component  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures_iim"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "axes.formatter.use_locale": False})


def comma(ax, x=False):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    (ax.xaxis if x else ax.yaxis).set_major_formatter(f)


def phase_lines(ax, s, cal, **kw):
    y, v = s.index.values, s.values
    lab = pt.labels(y, cal)
    m = pt.phase_means(v, lab, len(cal))[0]
    for i in range(len(cal)):
        yy = y[lab == i]
        ax.plot([yy[0] - .5, yy[-1] + .5], [m[i]] * 2, label=kw.pop("label", None), **kw)


def shade_a(ax, cal, end):
    st = [a for a, _ in cal] + [end + 1]
    for (a, p), b in zip(cal, st[1:]):
        if p == "A":
            ax.axvspan(a - .5, b - .5, color="0.9", lw=0)


def fig1(pc, gdp):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    for ax, s, t in zip(axes, (pc["world"].dropna(), gdp["world"].dropna()), ("а) ВВП на душу населения", "б) ВВП")):
        shade_a(ax, pt.CALENDARS["KG2"], 2024)
        ax.plot(s.index, s.values, color="0.55", lw=.8)
        phase_lines(ax, s, pt.CALENDARS["KG2"], color="k", lw=2.4, label="Средние по фазам: Коротаев, Гринин 2017 (КГ-2)")
        phase_lines(ax, s, pt.CALENDARS["PL"], color="k", lw=1.2, ls=(0, (3, 2)), label="Средние по фазам: Пантин, Лапкин (ПЛ)")
        ax.axhline(0, color="k", lw=.5)
        ax.set_title(t, loc="left", fontsize=11)
        ax.set_ylabel("% в год")
        comma(ax)
    axes[0].legend(fontsize=9, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_phases.png")


def fig2():
    N, yrs, per = 143, np.arange(1882, 2025), np.arange(20, 81, .25)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for rule, c, l in (("period", "0.82", "мягкое правило (λ < d)"), ("efolding", "0.45", "правило Торренса–Компо")):
        ax.contourf(yrs, per, (per[:, None] < coi_period(N, rule=rule)[None]).astype(float), levels=[.5, 1.5], colors=[c])
        ax.fill_between([], [], color=c, label=l)
    ax.axhline(30, color="k", lw=.8, ls="--")
    ax.text(1884, 30.6, "30 лет", fontsize=9, va="bottom")
    for a in (1960, 2014):
        ax.axvline(a, color="k", lw=.8, ls=":")
    ax.text(1987, 77, "интервал КБШ\n1960–2014", ha="center", va="top", fontsize=9)
    ax.set(xlabel="год", ylabel="период, лет", ylim=(20, 80), xlim=(1882, 2024))
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_resolvability.png")


def power_panel(ax, res, sig, title, ridge=None):
    T, P = np.meshgrid(res.years, res.periods)
    ax.contourf(T, P, res.power / res.power[res.coi].mean(), levels=14, cmap="Greys")
    ax.contour(T, P, sig.astype(float), levels=[.5], colors="k", linewidths=1.6)
    ax.fill_between(res.years, np.clip(res.coi_period, res.periods.min(), None), res.periods.max(), facecolor="none", hatch="///", edgecolor="0.35", lw=0)
    ax.plot(res.years, res.coi_period, color="k", lw=1, ls="--")
    ax.axhline(30, color="k", lw=.6, ls=":")
    if ridge is not None:
        ax.plot(res.years, ridge, color="w", lw=3.5)
        ax.plot(res.years, ridge, color="k", lw=1.6)
    ax.set_yscale("log")
    ax.set_ylim(res.periods.min(), res.periods.max())
    ax.set_yticks([10, 20, 30, 50, 80], ["10", "20", "30", "50", "80"])
    ax.minorticks_off()
    ax.set_ylabel("период, лет")
    ax.set_title(title, loc="left", fontsize=11)


def fig3(pc, B):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.2), sharex=True)
    for ax, (k, t) in zip(axes, {"world": "а) мир", "developed": "б) развитые страны", "developing": "в) развивающиеся страны"}.items()):
        det = prepare(pc[k], k).detrended["hamilton"]
        res = compute_cwt(det)
        power_panel(ax, res, run_null_models(det, res, B=B).significant(res.power, "ar1"), t)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_wavelet.png")


def fig4(B):
    cases = {"S1b": "цикл 38 лет", "S2b": "период сжимается с 45 до 28 лет", "S1": "цикл 50 лет", "S3": "шум AR(1) без цикла"}
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True, sharey=True)
    for ax, l, (c, t) in zip(axes.flat, "абвг", cases.items()):
        res, null, rr = run_case(c, B=B, rules=("ar1",), methods=("hamilton",))[1][("hamilton", "ar1")]
        power_panel(ax, res, null.significant(res.power, "ar1"), f"{l}) {t}", rr.ridge_period)
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_calibration.png")


def fig5(pc):
    s = pc["world"].dropna()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for ax in (a1, a2):
        ax.axvspan(1960, 2014, color="0.92", lw=0)
        ax.axhline(0, color="k", lw=.5)
        ax.set_ylabel("п. п." if ax is a2 else "% в год")
        comma(ax)
    a1.plot(s.index, s.values, color="0.6", lw=.8, label="Рост ВВП на душу")
    full, win = lowess_triweight(s, .5 * 55 / len(s)), lowess_triweight(s.loc[1960:2014], .5)
    a1.plot(full.index, full.values, color="k", lw=1.2, ls="--", label="LOWESS по всему ряду")
    a1.plot(win.index, win.values, color="k", lw=2.6, label="LOWESS по 1960–2014 гг.")
    a1.legend(fontsize=9, frameon=False, loc="lower right")
    a1.set_title("а) сглаживание", loc="left", fontsize=11)
    det = prepare(s, "w").detrended["linear"]
    a2.plot(det.index, long_wave_component(det.values), color="k", lw=1.6)
    a2.set_title("б) полосовая компонента 30–80 лет", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_lowess.png")


def fig6():
    df = pd.read_csv(patents.PATH).set_index("Year").iloc[:, -1]
    g = patents.growth()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True)
    for ax in (a1, a2):
        shade_a(ax, patents.CAL["KG"], 2020)
    a1.plot(df.index, df.values, color="k", lw=1.1)
    a1.set_yscale("log")
    a1.set_yticks([10, 100, 1000, 10_000, 100_000], ["10", "100", "1 тыс.", "10 тыс.", "100 тыс."])
    a1.set_ylabel("патентов в год")
    a1.set_title("а) число патентов на изобретения, США (логарифмическая шкала)", loc="left", fontsize=11)
    a2.plot(g.index, g.values, color="0.6", lw=.7)
    phase_lines(a2, g, patents.CAL["KG"], color="k", lw=2.4)
    phase_lines(a2, g, patents.CAL["PL"], color="k", lw=1.2, ls=(0, (3, 2)))
    a2.axhline(0, color="k", lw=.5)
    a2.set_ylim(-45, 60)
    a2.set_ylabel("100·Δln")
    a2.set_title("б) темп прироста и средние по фазам", loc="left", fontsize=11)
    comma(a2)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_patents.png")


def fig7():
    pw = pd.read_csv(data.PROCESSED_DIR / "paper2" / "power_m1.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axvspan(.03, .3, color="0.9", lw=0)
    ax.axhline(.8, color="0.4", lw=.8, ls="--")
    for (k, l), m, ls, c in zip({"p1_world": "154 года", "consol": "316 лет", "gdp": "754 года", "cpi": "815 лет"}.items(), "os^D",
                                (":", "-.", "--", "-"), ("0.5", "0.35", "0.15", "0")):
        g = pw[(pw.series == k) & (pw["T"] == 50) & (pw.rho == .97)].sort_values("snr")
        ax.plot(g.snr, g["share_Pcyc_ge_0.8"], color=c, marker=m, ls=ls, lw=1.5, ms=5, label=l)
    ax.set_xscale("log")
    ax.set_xticks([.05, .1, .25, .5, 1, 2, 4], ["0,05", "0,1", "0,25", "0,5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set(xlim=(.028, 4.5), ylim=(0, 1.02), xlabel="сила цикла (дисперсия цикла / дисперсия шума)", ylabel="доля подтверждённых циклов")
    comma(ax)
    ax.legend(title="длина ряда", fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(.28, 1))
    fig.tight_layout()
    fig.savefig(OUT / "fig7_length.png")


def main(B: int = 10_000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig2(); fig4(B); fig6(); fig7()
    pc, gdp = per_capita.growth_pc(), data.load_growth()
    fig1(pc, gdp); fig3(pc, B); fig5(pc)


if __name__ == "__main__":
    main()
