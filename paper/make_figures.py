"""Assemble the Paper 1 figures under the article's numbering into ``paper/figures/``.

Most figures are produced by the pipeline scripts (see CLAUDE.md run order) and are copied here;
Fig. 3 stacks the three wavelet spectra; Fig. A2 (LMY with / without China) is drawn here.
Run from the repo root: ``python paper/make_figures.py``.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.baseline import lowess_triweight  # noqa: E402

SRC = ROOT / "figures"
OUT = Path(__file__).resolve().parent / "figures"

COPY = {
    "fig1_baseline.png": "fig_baseline_reproduction_worldbank.png",
    "fig2_resolvability.png": "fig_coi_resolvability.png",
    "fig4_calibration.png": "fig_calibration_S1_S2_efolding.png",
    "fig5_interval_vs_full.png": "fig_interval_vs_full_world.png",
    "fig6_slutsky.png": "fig_slutsky_korotayev.png",
    "figA1_calibration_noise.png": "fig_calibration_A1_S3_S4_efolding.png",
    "figA3_validation.png": "fig_sample_validation.png",
}


def stack(paths: list[Path], out: Path) -> None:
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)
    canvas = Image.new("RGB", (w, sum(i.height for i in ims)), "white")
    y = 0
    for im in ims:
        canvas.paste(im, ((w - im.width) // 2, y))
        y += im.height
    canvas.save(out, dpi=(300, 300))


def lmy_china(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wb = data.load_worldbank()
    fig, ax = plt.subplots(figsize=(9, 4))
    for (lbl, lvl), c in zip({"Low & middle income (LMY)": wb["LMY"], "LMY excluding China": wb["LMY"] - wb["CHN"]}.items(),
                             ("C3", "C0")):
        g = data.growth_rates(lvl).loc[1961:2014]
        ax.plot(g.index, g.values, color=c, lw=0.8, alpha=0.5)
        lw = lowess_triweight(g, 0.5)
        ax.plot(lw.index, lw.values, color=c, lw=2.2, label=f"{lbl}, LOWESS 50 %")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("GDP growth, % per year")
    ax.set_xlabel("year")
    ax.legend(fontsize=8)
    fig.text(0.01, 0.005, "World Bank WDI, NY.GDP.MKTP.KD (constant 2015 US$); China's level subtracted before computing growth.",
             fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


LENGTH_SERIES = {  # Paper 2 power maps (simulations only): series → label (length, artefacts)
    "p1_world": "154 years (this article)",
    "consol": "316 years (UK consol yield, 1709–2024)",
    "gdp": "754 years (UK GDP, 1271–2024)",
    "cpi": "815 years (UK prices, 1210–2024)",
}
LIT_SNR = (0.03, 0.3)  # Korotayev and Tsirel (2010, Table 3) phase differences / s.d. of growth (Section 4.6)


def length_power(out: Path) -> None:
    """Fig. 7: share of simulated cycles confirmed (P(cycle) ≥ 0.8) vs SNR, by record length."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    pw = pd.read_csv(ROOT / "data" / "processed" / "paper2" / "power_m1.csv")
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(LENGTH_SERIES)))
    markers = ("o", "s", "^", "D")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, T in zip(axes, (30, 50)):
        ax.axvspan(*LIT_SNR, color="0.88", lw=0)
        ax.text(np.sqrt(LIT_SNR[0] * LIT_SNR[1]), 0.97, "range implied by\nthe literature", ha="center", va="top",
                fontsize=7, color="0.35")
        ax.axhline(0.8, color="0.5", lw=0.7, ls="--")
        for (s, lbl), c, m in zip(LENGTH_SERIES.items(), colors, markers):
            g = pw[(pw["series"] == s) & (pw["T"] == T) & (pw["rho"] == 0.97)].sort_values("snr")
            ax.plot(g["snr"], g["share_Pcyc_ge_0.8"], color=c, lw=2, marker=m, ms=5, label=lbl)
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4], ["0.05", "0.1", "0.25", "0.5", "1", "2", "4"])
        ax.set_xlim(0.025, 4.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"cycle period {T} years", fontsize=10)
        ax.set_xlabel("strength of the cycle, SNR = var(cycle) / var(noise)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="0.92", lw=0.6)
    axes[0].set_ylabel("share of cycles confirmed\n(posterior P(cycle) ≥ 0.8)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=4, fontsize=8, frameon=False, title="record length",
               title_fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for dst, src in COPY.items():
        shutil.copyfile(SRC / src, OUT / dst)
    stack([SRC / f"fig_wavelet_power_spectrum_{s}_hamilton.png" for s in ("world", "developed", "developing")],
          OUT / "fig3_wavelet.png")
    lmy_china(OUT / "figA2_lmy_china.png")
    length_power(OUT / "fig7_length_power.png")
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
