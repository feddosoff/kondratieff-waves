"""All numbers of the almanac article (paper/iim_ru.md): GDP per capita is the main indicator, total GDP the check.

Run ``python -m src.almanac`` (needs ``data/raw/worldbank_population.csv``; B = 10 000, seed 42). Writes
``phase_test.csv``, ``phase_means.csv``, ``out_of_sample.csv``, ``forecast_power.csv``, ``slutsky_korotayev_pc.csv``,
``lmy_china_pc.csv``, ``cwt_per_capita.csv``, ``gdp_pc_growth.csv`` into ``data/processed/``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, per_capita, robustness, slutsky
from src import phase_test as pt
from src.baseline import linear_trend, lowess_triweight
from src.cwt import KWAVE_BAND, compute_cwt
from src.nullmodels import run_null_models, significant_area
from src.preprocess import prepare
from src.ridge import classify, ridge_pipeline
from src.ssa import ssa

OUT = data.PROCESSED_DIR
PUBLISHED = {"KG1": [2.09, 1.68, 2.57, 1.50, 4.84, 3.05, 3.49, np.nan], "KG2": [2.09, 1.68, 2.34, 0.98, 4.84, 2.88, 3.42, np.nan]}


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False, float_format="%.4f")
    print(f"\n== {name}\n{df.round(3).to_string()}", flush=True)


def phases(series: dict[str, pd.Series], B: int) -> None:
    rows, means = [], []
    for name, s in series.items():
        rows += pt.test_series(s, name, B=B)
        rows += [{**r, "series": name + " (no world wars)"} for r in pt.test_series(s, name, B=B, exclude=pt.WAR_YEARS)]
        s = s.dropna()
        for c, cal in pt.CALENDARS.items():
            m = pt.phase_means(s.values, pt.labels(s.index.values, cal), len(cal))[0]
            ends = [x - 1 for x, _ in cal[1:]] + [int(s.index[-1])]
            for i, ((a, p), e, v) in enumerate(zip(cal, ends, m)):
                means.append({"series": name, "calendar": c, "phase": p, "years": f"{a}–{e}", "mean_growth": v,
                              "published": PUBLISHED[c][i] if name == "world GDP" and c in PUBLISHED else np.nan})
    save(pd.DataFrame(rows), "phase_test.csv")
    save(pd.DataFrame(means), "phase_means.csv")


def wavelets(pc: pd.DataFrame, B: int) -> None:
    rows = []
    for name in pc:
        pr = prepare(pc[name], name)
        for m, det in pr.detrended.items():
            for coi, w0 in (("efolding", 6.0), ("period", 6.0), ("efolding", 5.0), ("efolding", 7.0)):
                main = coi == "efolding" and w0 == 6.0
                res = compute_cwt(det, omega0=w0, coi_rule=coi)
                null = run_null_models(det, res, B=B if main else 2000)
                c = classify(ridge_pipeline(res, null, rule="ar1"))
                s = ssa(det)
                rows.append({"series": f"{name} pc", "detrend": m, "coi": coi, "omega0": w0, "phi": null.ar1.phi,
                             **{f"sig_{r}": significant_area(res, null, KWAVE_BAND, r)["share"] for r in ("ar1", "iaaft")},
                             "label": c["label"], "ssa_periods": str([round(p[2]) for p in s.pairs]), "ssa_share": s.share})
    pop = per_capita.population()
    gdp = pd.read_csv(OUT / "gdp_levels_countries.csv", index_col="year")
    dev, dvg = list(data.DEVELOPED), list(data.DEVELOPING)
    agg = lambda c: data.growth_rates(gdp[c].sum(axis=1) / pop[c].sum(axis=1)).dropna()  # noqa: E731
    cty = data.growth_rates(gdp / pop)
    for k, s in {"world pc no VEN": agg([c for c in dev + dvg if c != "VEN"]), "world pc no JPN": agg([c for c in dev + dvg if c != "JPN"]),
                 "developed pc no JPN": agg([c for c in dev if c != "JPN"]), "developing pc no VEN": agg([c for c in dvg if c != "VEN"]),
                 "world pc equal weights": cty[dev + dvg].mean(axis=1).dropna(), "developed pc equal weights": cty[dev].mean(axis=1).dropna(),
                 "developing pc equal weights": cty[dvg].mean(axis=1).dropna()}.items():
        for r in robustness.analyse(k, s):
            rows.append({"series": k, "detrend": r["detrend"], "coi": "efolding", "omega0": 6.0, "phi": r.get("ar1_phi"),
                         "sig_ar1": r.get("sig_share_band_ar1"), "sig_iaaft": r.get("sig_share_band_iaaft"), "label": r["label"]})
    save(pd.DataFrame(rows), "cwt_per_capita.csv")


def main(B: int = 10_000) -> None:
    gdp, pc = data.load_growth(), per_capita.growth_pc()
    pc.to_csv(OUT / "gdp_pc_growth.csv", float_format="%.6f")
    print("corr GDP vs pc:", {c: round(gdp[c].corr(pc[c]), 3) for c in pc},
          "mean population growth:", (gdp - pc).mean().round(2).to_dict())
    phases({**{f"{k} GDP pc": pc[k] for k in pc}, **{f"{k} GDP": gdp[k] for k in gdp}}, B)

    wb = data.growth_rates(data.load_worldbank()).loc[1961: data.END_YEAR]
    wpc = per_capita.worldbank_pc()
    spans = {"1992–2007": (1992, 2007), "2010–2024": (2010, 2024), "2005–2016": (2005, 2016), "2017–2024": (2017, 2024)}
    save(pd.DataFrame([{"series": n, "sd_detrended": (s - np.polyval(np.polyfit(s.index, s, 1), s.index)).std(ddof=2),
                        **{k: s.loc[a:b].mean() for k, (a, b) in spans.items()}}
                       for n, s in {"WLD pc": wpc["WLD"], "WLD": wb["WLD"], "HIC pc": wpc["HIC"], "HIC": wb["HIC"]}.items()]),
         "out_of_sample.csv")
    save(pd.DataFrame([{"series": n, "excluded": str(x), **pt.forecast_power(s, exclude=x)}
                       for n, s in {"WLD pc": wpc["WLD"], "WLD": wb["WLD"]}.items() for x in ((), (2009, 2020, 2021))]),
         "forecast_power.csv")

    rows = []
    for n, s in {"LMY pc": wpc["LMY"], "LMY pc ex China": wpc["LMY−CHN"]}.items():
        g = s.loc[1961:2014]
        lw = lowess_triweight(g, 0.5)
        rows.append({"series": n, "trend_pp_per_year": linear_trend(g).slope, "peak_1965_78": lw.loc[1965:1978].max(),
                     "trough_1978_95": lw.loc[1978:1995].min(), "trough_year": int(lw.loc[1978:1995].idxmin()),
                     "peak_2000_14": lw.loc[2000:2014].max()})
    save(pd.DataFrame(rows), "lmy_china_pc.csv")

    orig = slutsky.series_1961_2014
    slutsky.series_1961_2014 = lambda: {f"{c} pc": wpc[c].loc[1961:2014] for c in wpc}
    try:
        save(slutsky.run(B=B)[0], "slutsky_korotayev_pc.csv")
    finally:
        slutsky.series_1961_2014 = orig
    wavelets(pc, B)


if __name__ == "__main__":
    main()
