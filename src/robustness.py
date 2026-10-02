"""Robustness of the Step 3/5 verdict to the composition of the aggregates.

Variants (growth in percent, built from ``data/processed/gdp_levels_countries.csv`` — Maddison with the
level-based World Bank splice — plus China):

* ``developed_19``          developed without Japan (the 19 countries with full annual Maddison data)
* ``developing_noVEN``      developing without Venezuela (2013–2020 collapse, −30 % in 2019–2020)
* ``world_noVEN``, ``world_noJPN``
* ``world_eqw``, ``developed_eqw``, ``developing_eqw``  equal-weighted mean of country growth rates
  (the level-weighted aggregates are dominated by the USA / India / Brazil)
* ``developing_chn``        developing + China, **chain-linked**: the growth of year t is computed over the
  countries observed in both t−1 and t, so China enters in 1951 without interpolating its 1870–1950 benchmark
  gaps (16 years between 1913 and 1929). This tests whether the weak LMY proxy (corr 0.69) matters.
* ``wb_WLD``, ``wb_HIC``, ``wb_LMY``  the World Bank aggregates themselves, 1961–2024 — the population
  Korotayev et al. (2020) use. Too short for the K band under the COI (reported as such).

Every variant goes through the same chain as the main run (winsorize → Hamilton / linear → CWT → AR(1) and
IAAFT nulls → detection → ridge → classify → SSA), without bootstrap and figures. Output:
``data/processed/robustness_composition.csv`` and ``robustness_validation.csv`` (corr / RMSE of each
developing-type variant against WB LMY, 1961–2024).

Run ``python -m src.robustness`` (``--B-null`` default 2000).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import data
from src.cwt import KWAVE_BAND, compute_cwt
from src.nullmodels import run_null_models, significant_area
from src.preprocess import prepare
from src.ridge import classify, ridge_pipeline
from src.ssa import ssa

EXTRA_CODES = ["CHN"]


def ensure_worldbank_codes(codes: list[str]) -> pd.DataFrame:
    """Append missing country codes to the World Bank cache (one request each) and return wide levels."""
    wb = data.load_worldbank()
    missing = [c for c in codes if wb is None or c not in wb.columns]
    if missing:
        old = pd.read_csv(data.WORLDBANK_PATH) if data.WORLDBANK_PATH.exists() else None
        tmp = data.WORLDBANK_PATH.with_name("worldbank_tmp.csv")
        data.fetch_worldbank(missing, path=tmp)
        new = pd.read_csv(tmp)
        tmp.unlink()
        pd.concat([old, new], ignore_index=True).sort_values(["code", "year"]).to_csv(data.WORLDBANK_PATH, index=False)
        wb = data.load_worldbank()
    return wb


def extra_country_levels(codes: list[str], splice_year: int = data.DEFAULT_SPLICE_YEAR) -> pd.DataFrame:
    """Maddison levels for ``codes`` where annual (no interpolation), spliced to the World Bank by levels."""
    mpd = data.load_maddison()[codes]
    wb = ensure_worldbank_codes(codes)[codes]
    out = {}
    for c in codes:
        m = mpd[c].dropna()
        # keep only the annual run that ends at Maddison's last year (drops pre-1950 benchmarks for China)
        yrs = m.index.values
        brk = np.where(np.diff(yrs) > 1)[0]
        m = m.loc[yrs[brk[-1] + 1]:] if len(brk) else m
        unified, _ = data.splice_levels(m.to_frame(c), wb[[c]], splice_year=splice_year, end=data.END_YEAR)
        out[c] = unified[c]
    return pd.DataFrame(out)


def chain_linked_growth(levels: pd.DataFrame) -> pd.Series:
    """Growth (percent) of the sum over countries observed in both t−1 and t."""
    prev = levels.shift(1)
    both = levels.notna() & prev.notna()
    num = levels.where(both).sum(axis=1, min_count=1)
    den = prev.where(both).sum(axis=1, min_count=1)
    return (num / den - 1) * 100.0


def equal_weighted_growth(levels: pd.DataFrame) -> pd.Series:
    return data.growth_rates(levels).mean(axis=1, skipna=False)


def build_variants() -> dict[str, pd.Series]:
    lv = pd.read_csv(data.PROCESSED_DIR / "gdp_levels_countries.csv", index_col="year")
    dev, dvg = list(data.DEVELOPED), list(data.DEVELOPING)
    allc = dev + dvg
    agg = lambda cols: data.growth_rates(lv[cols].sum(axis=1, min_count=len(cols)))  # noqa: E731
    v = {
        "developed_19": agg([c for c in dev if c != "JPN"]),
        "developing_noVEN": agg([c for c in dvg if c != "VEN"]),
        "world_noVEN": agg([c for c in allc if c != "VEN"]),
        "world_noJPN": agg([c for c in allc if c != "JPN"]),
        "world_eqw": equal_weighted_growth(lv[allc]),
        "developed_eqw": equal_weighted_growth(lv[dev]),
        "developing_eqw": equal_weighted_growth(lv[dvg]),
    }
    extra = extra_country_levels(EXTRA_CODES).reindex(lv.index)
    v["developing_chn"] = chain_linked_growth(pd.concat([lv[dvg], extra], axis=1))
    wbg = data.growth_rates(data.load_worldbank())
    for c in ("WLD", "HIC", "LMY"):
        v[f"wb_{c}"] = wbg[c].loc[: data.END_YEAR]
    return {k: s.dropna().rename(k) for k, s in v.items()}


def analyse(name: str, s: pd.Series, methods=("hamilton", "linear"), B_null: int = 2000, rule: str = "ar1",
            seed: int = 42) -> list[dict]:
    rows = []
    pr = prepare(s, name, methods=methods)
    for m in methods:
        det = pr.detrended[m]
        row = {"series": name, "detrend": m, "years": f"{det.index.min()}–{det.index.max()}", "N": len(det)}
        try:
            res = compute_cwt(det, name=f"{name}_{m}")
            row["coi_feasible_share_band"] = float(res.coi[res.band_mask()].mean())
            if row["coi_feasible_share_band"] == 0:
                row["label"] = "not testable (K band entirely inside the COI)"
                rows.append(row)
                continue
            null = run_null_models(det, res, B=B_null, seed=seed)
            rr = ridge_pipeline(res, null, rule=rule)
            c = classify(rr)
            sm = ssa(det, L=len(det) // 2)
            row.update({
                **{f"sig_share_band_{r}": significant_area(res, null, KWAVE_BAND, r)["share"] for r in ("ar1", "iaaft")},
                "ar1_phi": null.ar1.phi, "nan_share": c["nan_share"], "n_valid": c["n_valid"],
                "median_ridge_period": float(np.nanmedian(rr.ridge_period)) if c["n_valid"] else np.nan,
                "label": c["label"], "ssa_pairs_L2": str([round(p[2]) for p in sm.pairs]),
            })
        except Exception as e:  # too short for the K band: report instead of failing the whole table
            row["label"] = f"not testable ({type(e).__name__}: {e})"
        rows.append(row)
    return rows


def validation(variants: dict[str, pd.Series], base: pd.DataFrame) -> pd.DataFrame:
    """Corr / RMSE / mean difference vs World Bank aggregates on their common years (1961–2024)."""
    wbg = data.growth_rates(data.load_worldbank())
    pairs = [("world", "WLD"), ("world_noVEN", "WLD"), ("world_noJPN", "WLD"), ("world_eqw", "WLD"),
             ("developed", "HIC"), ("developed_19", "HIC"), ("developed_eqw", "HIC"),
             ("developing", "LMY"), ("developing_noVEN", "LMY"), ("developing_eqw", "LMY"), ("developing_chn", "LMY")]
    allv = {**{k: base[k] for k in ("world", "developed", "developing")}, **variants}
    rows = []
    for k, ref in pairs:
        j = pd.concat([allv[k], wbg[ref]], axis=1).loc[1961:data.END_YEAR].dropna()
        d = j.iloc[:, 0] - j.iloc[:, 1]
        rows.append({"series": k, "reference": f"WB {ref}", "n": len(j), "corr": j.corr().iloc[0, 1],
                     "rmse_pp": float(np.sqrt((d**2).mean())), "mean_diff_pp": float(d.mean())})
    return pd.DataFrame(rows)


def korotayev_lmy_without_china(start: int = 1961, end: int = 2014, frac: float = 0.5) -> pd.DataFrame:
    """Korotayev et al. (2020) Fig. 8 logic on WB LMY with China (and India) removed from the aggregate.

    Their claim: developing-country growth shows a K-wave on an *upward* trend. Reports the linear trend and the
    LOWESS swing (1965–78 peak → 1978–95 trough → 2000–14 peak) for LMY, LMY − CHN, LMY − CHN − IND
    (levels subtracted in constant 2015 US$, then growth).
    """
    from src.baseline import linear_trend, lowess_triweight

    wb = ensure_worldbank_codes(["CHN", "IND"])
    series = {"LMY": wb["LMY"], "LMY ex CHN": wb["LMY"] - wb["CHN"], "LMY ex CHN, IND": wb["LMY"] - wb["CHN"] - wb["IND"]}
    rows = []
    for k, lvl in series.items():
        g = data.growth_rates(lvl).loc[start:end].dropna()
        lw, t = lowess_triweight(g, frac), linear_trend(g)
        peak1, trough, peak2 = lw.loc[1965:1978].max(), lw.loc[1978:1995].min(), lw.loc[2000:end].max()
        rows.append({"series": k, "years": f"{g.index.min()}–{g.index.max()}", "mean": g.mean(),
                     "trend_slope_pp_per_year": t.slope, "trend_r2": t.r2, "lowess_peak_1965_78": peak1,
                     "lowess_trough_1978_95": trough, "trough_year": int(lw.loc[1978:1995].idxmin()),
                     "lowess_peak_2000_end": peak2, "downswing_pp": peak1 - trough, "upswing_pp": peak2 - trough,
                     "china_share_of_LMY_end": float(wb.loc[end, "CHN"] / wb.loc[end, "LMY"])})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--B-null", type=int, default=2000)
    p.add_argument("--only", nargs="+", default=None, help="subset of variant names")
    a = p.parse_args(argv)
    t0 = time.time()
    variants = build_variants()
    base = data.load_growth()
    val = validation(variants, base)
    val.to_csv(data.PROCESSED_DIR / "robustness_validation.csv", index=False, float_format="%.4f")
    print(val.round(3).to_string(index=False))
    kl = korotayev_lmy_without_china()
    kl.to_csv(data.PROCESSED_DIR / "robustness_lmy_without_china.csv", index=False, float_format="%.4f")
    print("\nKorotayev Fig. 8 logic, LMY with/without China (1961–2014):\n", kl.round(3).to_string(index=False))

    names = a.only or list(variants)
    rows = []
    for k in names:
        rows += analyse(k, variants[k], B_null=a.B_null)
        print(f"[{time.time() - t0:5.0f}s] {k}: " + "; ".join(f"{r['detrend']} → {r['label']}" for r in rows[-2:]))
    out = pd.DataFrame(rows)
    out.to_csv(data.PROCESSED_DIR / "robustness_composition.csv", index=False, float_format="%.4f")
    cols = [c for c in ["series", "detrend", "years", "sig_share_band_ar1", "sig_share_band_iaaft", "nan_share",
                        "median_ridge_period", "label", "ssa_pairs_L2"] if c in out]
    print(out[cols].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
