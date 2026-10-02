"""Validation of the constant-sample aggregates against full aggregates (1950+).

Decision "option 3" (CLAUDE.md): on 1950–2024 compare growth rates of the sample
aggregates (``world`` = 28 countries, ``developed`` = 20, ``developing`` = 8) against

* Maddison "full" World, bottom-up: sum of all Maddison countries with complete
  annual coverage 1950–2022 (145 countries; the ex-USSR / ex-Yugoslavia successor
  states start later and are excluded, so this slightly overstates the Maddison World
  benchmark levels but tracks its growth);
* Maddison's own ``World`` row (benchmark years only: 1950, 1960, …, 2010, 2015–2022)
  via average growth over benchmark intervals;
* World Bank aggregates (``WLD``, ``HIC``, ``LMY``), 1961+, when the World Bank cache
  ``data/raw/worldbank_gdp_constant.csv`` is present.

Outputs ``data/processed/validation_sample_vs_full.csv`` and
``figures/fig_sample_validation.png``. Run ``python -m src.validate_sample``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import data

FIG_DIR = data.ROOT / "figures"


def maddison_full_world(mpd: pd.DataFrame, start: int = 1950, end: int = data.MADDISON_END) -> pd.Series:
    """Bottom-up sum over all countries with complete annual coverage on [start, end]."""
    sub = mpd.loc[start:end].drop(columns=[c for c in mpd.columns if c.startswith("OWID_")], errors="ignore")
    full = sub.columns[sub.notna().all()]
    s = sub[full].sum(axis=1)
    s.attrs["n_countries"] = len(full)
    return s


def benchmark_growth(levels: pd.Series) -> pd.Series:
    """Average annual growth (%) between consecutive available years (benchmark intervals)."""
    lv = levels.dropna()
    yrs = lv.index.values
    g = (lv.values[1:] / lv.values[:-1]) ** (1.0 / np.diff(yrs)) - 1
    return pd.Series(g * 100, index=pd.Index(yrs[1:], name="year"))


def compare(a: pd.Series, b: pd.Series) -> dict:
    """Correlation and RMSE between two growth series on their common support."""
    j = pd.concat([a, b], axis=1).dropna()
    j.columns = ["a", "b"]
    return {
        "n": int(len(j)),
        "first": int(j.index.min()),
        "last": int(j.index.max()),
        "corr": float(j["a"].corr(j["b"])),
        "rmse_pp": float(np.sqrt(((j["a"] - j["b"]) ** 2).mean())),
        "mean_diff_pp": float((j["a"] - j["b"]).mean()),
    }


def run(build: data.DataBuild | None = None, start: int = 1950) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = build or data.build()
    mpd = data.load_maddison()
    sample_g = b.growth.loc[start:]

    rows, panels = [], {}

    full = maddison_full_world(mpd, start)
    full_g = data.growth_rates(full)
    rows.append({"sample": "world", "reference": f"Maddison bottom-up ({full.attrs['n_countries']} countries)",
                 **compare(sample_g["world"], full_g)})
    panels["world"] = [("sample (28 countries)", sample_g["world"]),
                       (f"Maddison bottom-up ({full.attrs['n_countries']} c.)", full_g)]

    if "OWID_WRL" in mpd.columns:
        bench = benchmark_growth(mpd["OWID_WRL"].loc[start:])
        # sample growth averaged over the same benchmark intervals
        bench_sample = benchmark_growth(b.levels_aggregates["world"].reindex(bench.index.union([start])).dropna())
        rows.append({"sample": "world", "reference": "Maddison World row (benchmark intervals)",
                     **compare(bench_sample, bench)})

    wb = data.load_worldbank()
    if wb is not None:
        wb_g = data.growth_rates(wb)
        for s, ref in [("world", "WLD"), ("developed", "HIC"), ("developing", "LMY")]:
            if ref in wb_g:
                rows.append({"sample": s, "reference": f"World Bank {ref} ({data.WB_AGGREGATES[ref]})",
                             **compare(sample_g[s], wb_g[ref])})
                panels.setdefault(s, [(f"sample ({len(data.GROUPS.get(s, data.SAMPLE))} countries)", sample_g[s])])
                panels[s].append((f"World Bank {ref}", wb_g[ref]))

    table = pd.DataFrame(rows)
    _plot(panels, FIG_DIR / "fig_sample_validation.png")
    return table, full_g


def _plot(panels: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(9, 3.2 * n), sharex=True, squeeze=False)
    for ax, (name, series_list) in zip(axes[:, 0], panels.items()):
        for label, s in series_list:
            ax.plot(s.index, s.values, lw=1.4, label=label)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{name}: sample aggregate vs full aggregate, GDP growth (%)")
        ax.set_ylabel("growth, % / year")
        ax.legend(fontsize=8, loc="lower left")
    axes[-1, 0].set_xlabel("year")
    fig.text(0.01, 0.005, "Sources: Maddison Project 2023; World Bank NY.GDP.MKTP.KD", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> int:
    table, _ = run()
    out = data.PROCESSED_DIR / "validation_sample_vs_full.csv"
    table.to_csv(out, index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
    print(f"\n→ {out}\n→ {FIG_DIR / 'fig_sample_validation.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
