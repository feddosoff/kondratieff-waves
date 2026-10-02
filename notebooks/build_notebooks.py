"""Generate and execute the Paper 1 notebooks (spec: notebooks/00–03, plus 04 robustness).

The notebooks are thin views over the scripts in ``src/``: they read the outputs in ``data/processed/`` and
``figures/`` (produced by the run order in CLAUDE.md) and recompute only cheap things, so they execute in
seconds. Heavy steps (null models with B = 10 000, calibration) stay in the scripts.

Run from the repo root: ``python notebooks/build_notebooks.py`` (``--no-execute`` to only write them).
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_DIR = Path(__file__).resolve().parent
ROOT = NB_DIR.parent

SETUP = """\
import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
from src import data
P, F = ROOT / "data" / "processed", ROOT / "figures"
pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
def fig(name, width=900):
    display(Image(filename=str(F / name), width=width))"""


def nb(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    n = new_notebook()
    n.cells = [new_markdown_cell(s) if k == "md" else new_code_cell(s) for k, s in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


NOTEBOOKS: dict[str, list[tuple[str, str]]] = {
    "00_data_inspection.ipynb": [
        ("md", "# 00 — Data inspection\n\nConstant sample 1870–2024: Maddison Project 2023 (OWID mirror) spliced to the "
               "World Bank (`NY.GDP.MKTP.KD`) **by levels** in 1960 (Sri Lanka 1961). Built by `python -m src.data`; "
               "validated by `python -m src.validate_sample`."),
        ("code", SETUP),
        ("code", "meta = json.loads((P / 'metadata.json').read_text(encoding='utf-8'))\n"
                 "{k: meta[k] for k in ('start', 'end', 'maddison_end', 'n_interpolated_country_years') if k in meta}"),
        ("code", "g = data.load_growth()\ng.describe().T"),
        ("code", "ax = g.plot(figsize=(11, 4), lw=0.9)\nax.axhline(0, color='k', lw=0.5)\n"
                 "ax.set_ylabel('% per year'); ax.set_title('GDP growth of the three aggregates, 1871–2024');"),
        ("md", "## Interpolated country-years (Appendix)\nLinear in log GDP between Maddison benchmark years."),
        ("code", "pd.read_csv(P / 'interpolation_gaps.csv')"),
        ("md", "## Splice ratios (Maddison / World Bank level at the splice year)"),
        ("code", "pd.read_csv(P / 'splice_ratios.csv')[['code', 'splice_year', 'ratio', 'wb_first_year', 'wb_last_year']]"),
        ("md", "## Sample aggregates vs full aggregates (1950+)\n"
               "The developing sample (8 countries, no China) is a weak proxy of WB *Low & middle income*; "
               "see notebook 04 for why."),
        ("code", "pd.read_csv(P / 'validation_sample_vs_full.csv')"),
        ("code", "fig('fig_sample_validation.png')"),
    ],
    "01_baseline_reproduction.ipynb": [
        ("md", "# 01 — Baseline: Korotayev, Bilyuga & Shishkina (2020)\n\n"
               "JGS 11(1): 33–63. Fig. 1b (world, LOWESS triweight 50 %), Fig. 2 (High income OECD, linear trend), "
               "Fig. 8 (Low & middle income), digitised from the PDF by `src/digitize_korotayev.py`. "
               "Raw, non-winsorized growth, 1960–2014."),
        ("code", SETUP),
        ("code", "from src.baseline import run, smoother_check, lowess_triweight\n"
                 "res_wb = run(source='worldbank')\nres_s = run(source='sample')\n"
                 "pd.concat([res_wb.summary, res_s.summary])"),
        ("md", "**Smoother check.** Our `lowess_triweight` applied to *their* Fig. 1b points vs *their* curve. "
               "Plain LOWESS (no robustness iterations) reproduces it to ≈ 0.035 pp, so the smoother is identical."),
        ("code", "smoother_check()"),
        ("code", "ref = res_wb.reference\nfig_, ax = plt.subplots(figsize=(10, 4))\n"
                 "ax.plot(ref['world'].index, ref['world'].values, 'o', ms=3, color='0.5', label='their Fig. 1b points')\n"
                 "ax.plot(ref['world_lowess'].index, ref['world_lowess'].values, color='C2', lw=2, label='their LOWESS')\n"
                 "lw = lowess_triweight(ref['world'], 0.5)\n"
                 "ax.plot(lw.index, lw.values, '--', color='C3', lw=2, label='our LOWESS on their points')\n"
                 "ax.legend(); ax.set_ylabel('% per year');"),
        ("md", "**Fig. 2 check.** Linear trend on the digitised points vs the equation printed in the paper "
               "(y = −0.076x + 154.17, R² = 0.40)."),
        ("code", "from src.baseline import linear_trend\nt = linear_trend(ref['developed'])\n"
                 "print(f'slope {t.slope:.4f}, intercept {t.intercept:.2f}, R2 {t.r2:.3f}')"),
        ("code", "fig('fig_baseline_reproduction_worldbank.png')"),
        ("code", "fig('fig_baseline_reproduction.png')"),
        ("md", "## Slutsky–Yule check of the visual method\n`python -m src.slutsky` (B = 10 000): how often does AR(1) "
               "noise with the series' φ and variance give a LOWESS / 9-year-MA wave at least as large as the observed one "
               "(linear trend removed, 1961–2014)?"),
        ("code", "sl = pd.read_csv(P / 'slutsky_korotayev.csv')\n"
                 "sl[['series', 'ar1_phi', 'swing_obs', 'swing_null_median', 'swing_p', 'r2_obs', 'r2_null_median', 'r2_p',\n"
                 "    'ma9_swing_obs', 'ma9_swing_p']]"),
        ("code", "fig('fig_slutsky_korotayev.png', 1000)"),
    ],
    "02_full_pipeline.ipynb": [
        ("md", "# 02 — Full pipeline (Steps 2–9) on 1882–2024\n\n"
               "Produced by `python -m src.pipeline` (adopted settings: Hamilton h=8 p=4 + linear trend, AR(1) rule, "
               "Torrence–Compo e-folding COI, B_null = 10 000, B_boot = 500). Variants: `_coiperiod` (loose COI), "
               "`_spec` (HP λ=100 + Hamilton, rule 'both')."),
        ("code", SETUP),
        ("code", "cols = ['series', 'detrend', 'N', 'ar1_phi', 'sig_share_band_ar1', 'sig_share_band_iaaft', 'nan_share',\n"
                 "        'label', 'ssa_pairs_L2', 'ssa_pairs_L3', 'breaks_rbf']\n"
                 "main = {t or 'adopted': pd.read_csv(P / f'results_main{t}.csv') for t in ('', '_coiperiod', '_spec')}\n"
                 "pd.concat(main, names=['variant']).reset_index(level=0)[['variant'] + cols]"),
        ("md", "## Where the K band can be tested at all (COI)\n"
               "`python -m src.coi_map` (paper Fig. 3), then the share of years outside the e-folding COI per period."),
        ("code", "fig('fig_coi_resolvability.png')"),
        ("code", "from src.cwt import compute_cwt\nfrom src.preprocess import prepare\n"
                 "pr = prepare(data.load_growth()['world'], 'world', methods=('hamilton',))\n"
                 "res = compute_cwt(pr.detrended['hamilton'])\n"
                 "feas = pd.Series(res.coi.mean(axis=1), index=res.periods.round(1))\n"
                 "ax = feas.plot(logx=True, figsize=(9, 3)); ax.axvspan(30, 80, color='gold', alpha=0.2)\n"
                 "ax.set_xlabel('period, years'); ax.set_ylabel('share of years inside COI');\n"
                 "feas.loc[[p for p in feas.index if p in feas.index[::8]]]"),
        ("code", "for s in ('world', 'developed', 'developing'):\n    fig(f'fig_wavelet_power_spectrum_{s}_hamilton.png', 800)"),
        ("code", "for s in ('world', 'developed', 'developing'):\n    fig(f'fig_interval_vs_full_{s}.png', 800)"),
        ("md", "## Step 8 sensitivity (ω₀ × bootstrap block)"),
        ("code", "sens = pd.read_csv(P / 'results_sensitivity.csv')\n"
                 "sens.groupby(['series', 'detrend'])[['nan_share', 'sig_share_band']].agg(['min', 'max'])"),
        ("md", "## Stationarity of the detrended series"),
        ("code", "pd.read_csv(P / 'stationarity.csv')"),
    ],
    "03_calibration.ipynb": [
        ("md", "# 03 — Calibration (Step 6)\n\n"
               "Synthetic cases through the full pipeline (`python -m src.calibration --B 10000`): S1 (T=50), "
               "S1b (T=38), S2 (chirp 60→30), S2b (45→28), S3 (AR(1), ρ=0.7), S4 (ARFIMA d=0.4, long memory). "
               "Expected: S1b → H1, S2b → H2, S3/S4 → H0."),
        ("code", SETUP),
        ("code", "cal = {k: pd.read_csv(P / f'calibration_summary_{k}.csv') for k in ('efolding', 'coiperiod', 'spec')}\n"
                 "cal['efolding']"),
        ("code", "cal['coiperiod']"),
        ("code", "cal['spec']"),
        ("code", "fig('fig_calibration_S1_S2_efolding.png')\nfig('fig_calibration_A1_S3_S4_efolding.png')"),
        ("md", "## HP λ=100 as a filter\nAmplitude gain of HP(λ=100) on a sinusoid of period T: the K band is removed."),
        ("code", "from statsmodels.tsa.filters.hp_filter import hpfilter\nN = 154; t = np.arange(N)\n"
                 "gain = {T: np.std(hpfilter(np.sin(2*np.pi*t/T), lamb=100)[0][20:-20]) / np.std(np.sin(2*np.pi*t/T)[20:-20])\n"
                 "        for T in (8, 10, 15, 20, 30, 40, 50, 60)}\npd.Series(gain, name='HP(100) gain').round(3)"),
    ],
    "04_robustness.ipynb": [
        ("md", "# 04 — Robustness to sample composition\n\n"
               "`python -m src.robustness`: the detection chain on alternative aggregates "
               "(no Venezuela / no Japan / 19 developed / equal weights / developing + China chain-linked / "
               "WB aggregates 1961–2024)."),
        ("code", SETUP),
        ("code", "pd.read_csv(P / 'robustness_validation.csv')"),
        ("md", "## Why the developing sample is a weak LMY proxy\nWB *Low & middle income* is summed in constant 2015 US$; "
               "China is ≈ half of it by 2024. Same 8 countries with US$ weights, with and without China:"),
        ("code", "wb = data.load_worldbank(); gw = data.growth_rates(wb)\ndvg = list(data.DEVELOPING)\n"
                 "def cmp(s):\n    j = pd.concat([s, gw['LMY']], axis=1).loc[1961:2024].dropna()\n"
                 "    return pd.Series({'corr': j.corr().iloc[0, 1], 'rmse': np.sqrt(((j.iloc[:, 0] - j.iloc[:, 1])**2).mean())})\n"
                 "pd.DataFrame({'8 countries, US$ weights': cmp(data.growth_rates(wb[dvg].sum(axis=1))),\n"
                 "              '8 + China, US$ weights': cmp(data.growth_rates(wb[dvg + ['CHN']].sum(axis=1)))}).T"),
        ("md", "## Korotayev's developing-country claim without China\n"
               "Their Fig. 8: a K-wave on an *upward* trend. Removing China from LMY:"),
        ("code", "pd.read_csv(P / 'robustness_lmy_without_china.csv')"),
        ("code", "from src.baseline import lowess_triweight\nfig_, ax = plt.subplots(figsize=(10, 4))\n"
                 "for lbl, lvl in {'LMY': wb['LMY'], 'LMY ex China': wb['LMY'] - wb['CHN']}.items():\n"
                 "    gg = data.growth_rates(lvl).loc[1961:2014]\n"
                 "    ax.plot(gg.index, gg.values, lw=0.7, alpha=0.6)\n"
                 "    lw = lowess_triweight(gg, 0.5); ax.plot(lw.index, lw.values, lw=2.2, label=f'{lbl}, LOWESS 50 %')\n"
                 "ax.legend(); ax.set_ylabel('% per year'); ax.set_title('Low & middle income, with and without China');"),
        ("md", "## Detection on the alternative aggregates"),
        ("code", "rc = pd.read_csv(P / 'robustness_composition.csv')\n"
                 "rc[['series', 'detrend', 'years', 'coi_feasible_share_band', 'sig_share_band_ar1', 'sig_share_band_iaaft',\n"
                 "    'nan_share', 'label', 'ssa_pairs_L2']]"),
    ],
}


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    execute = "--no-execute" not in args
    only = [a for a in args if not a.startswith("--")]  # e.g. "00" "04" → prefixes of notebook names
    for name, cells in NOTEBOOKS.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        n = nb(cells)
        if execute:
            from nbclient import NotebookClient

            NotebookClient(n, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbformat.write(n, NB_DIR / name)
        print(f"{'executed' if execute else 'written'}: notebooks/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
