"""Resolvability map (Paper 1, Fig. 3): which (period, year) pairs a 1882–2024 annual series can test.

For the detrended world series (the COI depends only on N and ω₀, so all aggregates share it) and both COI
conventions (Torrence–Compo e-folding — main; λ < distance to edge — loose), reports for each period the
interpretable years. Marks the K band (30–80 y) and the Korotayev et al. (2020) window 1960–2014.

Output: ``data/processed/coi_resolvability.csv``, ``figures/fig_coi_resolvability.png``.
Run ``python -m src.coi_map``.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import data
from src.baseline import BASELINE_END, BASELINE_START
from src.cwt import KWAVE_BAND, compute_cwt
from src.preprocess import prepare

FIG_DIR = data.ROOT / "figures"
RULES = {"efolding": "Torrence–Compo e-folding (main)", "period": "period < distance to edge (loose)"}


def resolvability(method: str = "hamilton") -> tuple[pd.DataFrame, dict]:
    pr = prepare(data.load_growth()["world"], "world", methods=(method,))
    rows, res_by_rule = [], {}
    for rule in RULES:
        res = compute_cwt(pr.detrended[method], coi_rule=rule)
        res_by_rule[rule] = res
        for i, T in enumerate(res.periods):
            yrs = res.years[res.coi[i]]
            rows.append({"coi": rule, "period": T, "n_years": int(res.coi[i].sum()),
                         "first": int(yrs.min()) if yrs.size else np.nan, "last": int(yrs.max()) if yrs.size else np.nan})
    return pd.DataFrame(rows), res_by_rule


def plot(res_by_rule: dict, path=FIG_DIR / "fig_coi_resolvability.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.6))
    styles = {"efolding": dict(color="C0", alpha=0.45), "period": dict(color="C0", alpha=0.15)}
    for rule in ("period", "efolding"):
        res = res_by_rule[rule]
        ax.contourf(res.years, res.periods, res.coi.astype(float), levels=[0.5, 1.5], colors=[styles[rule]["color"]],
                    alpha=styles[rule]["alpha"])
        ax.plot([], [], lw=8, color=styles[rule]["color"], alpha=styles[rule]["alpha"] + 0.1, label=f"testable: {RULES[rule]}")
    ax.axhspan(*KWAVE_BAND, color="gold", alpha=0.15, label="K band 30–80 y")
    ax.axvspan(BASELINE_START, BASELINE_END, facecolor="none", edgecolor=(0.84, 0.15, 0.16, 0.5), hatch="/", lw=0.6,
               label="Korotayev et al. 2020 window")
    ax.axhline(50, color="0.4", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_yticks([8, 10, 15, 20, 30, 40, 50, 60, 80, 100])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(8, 100)
    ax.set_xlabel("year")
    ax.set_ylabel("period, years")
    ax.set_title("Which periods an annual 1882–2024 series can test (outside the cone of influence)")
    ax.legend(fontsize=7, loc="upper right")
    fig.text(0.01, 0.005, "Morlet ω₀ = 6, N = 143 (Hamilton-detrended growth, 1882–2024). Same for all aggregates.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    df, res_by_rule = resolvability()
    df.to_csv(data.PROCESSED_DIR / "coi_resolvability.csv", index=False, float_format="%.2f")
    plot(res_by_rule)
    for rule in RULES:
        d = df[df.coi == rule]
        pick = [d.iloc[(d.period - T).abs().argmin()] for T in (20, 30, 40, 45, 50, 60, 80)]
        print(rule)
        print(pd.DataFrame(pick).round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
