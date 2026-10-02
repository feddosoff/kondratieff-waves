"""Sanity checks for src/data.py (Step 0 data construction)."""

import numpy as np
import pandas as pd
import pytest

from src import data


def _levels(codes, years, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(0.02, 0.03, size=(len(years), len(codes)))
    lv = 100 * np.exp(np.cumsum(g, axis=0))
    return pd.DataFrame(lv, index=pd.Index(years, name="year"), columns=codes)


def test_interpolation_is_log_linear_and_flagged():
    years = list(range(1870, 1881))
    lv = _levels(["A", "B"], years)
    lv.loc[1872:1875, "A"] = np.nan  # gap of 4 years inside
    filled, flags = data.interpolate_log_linear(lv, 1870, 1880)
    assert not filled.isna().any().any()
    assert flags["A"].sum() == 4 and flags["B"].sum() == 0
    # log-linear: constant growth rate across the gap
    g = np.diff(np.log(filled.loc[1871:1876, "A"].values))
    assert np.allclose(g, g[0])
    # observed points untouched
    assert np.allclose(filled.loc[[1870, 1871, 1876, 1880], "A"], lv.loc[[1870, 1871, 1876, 1880], "A"])


def test_interpolation_requires_edges():
    years = list(range(1870, 1875))
    lv = _levels(["A"], years)
    lv.loc[1874, "A"] = np.nan
    with pytest.raises(ValueError):
        data.interpolate_log_linear(lv, 1870, 1874)


def test_gap_table_runs():
    flags = pd.DataFrame({"A": [False, True, True, False, True], "B": [False] * 5},
                         index=range(1870, 1875))
    t = data.gap_table(flags)
    assert t.to_dict("records") == [
        {"code": "A", "gap_start": 1871, "gap_end": 1872, "n_years": 2},
        {"code": "A", "gap_start": 1874, "gap_end": 1874, "n_years": 1},
    ]


def test_splice_by_levels_keeps_wb_growth_after_splice():
    years_m = list(range(1950, 1971))
    years_w = list(range(1960, 1981))
    mpd = _levels(["A", "B"], years_m, seed=1)
    wb = _levels(["A", "B"], years_w, seed=2) * 3.7  # different units
    unified, ratios = data.splice_levels(mpd, wb, splice_year=1960, end=1980)
    assert list(unified.index) == list(range(1950, 1981))
    # before/at splice year: Maddison exactly
    assert np.allclose(unified.loc[1950:1960], mpd.loc[1950:1960])
    # after: growth equals World Bank growth, level continuous at splice year
    for c in ["A", "B"]:
        gw = wb[c].pct_change().loc[1961:1980]
        gu = unified[c].pct_change().loc[1961:1980]
        assert np.allclose(gw.values, gu.values)
        r = ratios.set_index("code").loc[c, "ratio"]
        assert np.isclose(r, mpd.loc[1960, c] / wb.loc[1960, c])
        assert np.isclose(unified.loc[1961, c], wb.loc[1961, c] * r)
    # no artificial growth jump at 1961 beyond what WB says
    assert np.isfinite(unified.loc[1961, "A"])


def test_splice_falls_back_to_first_common_year():
    # Sri Lanka case: World Bank series starts one year after the requested splice year.
    mpd = _levels(["A", "B"], range(1950, 1971), seed=1)
    wb = _levels(["A", "B"], range(1960, 1981), seed=2)
    wb.loc[1960, "B"] = np.nan
    unified, ratios = data.splice_levels(mpd, wb, splice_year=1960, end=1980)
    r = ratios.set_index("code")
    assert r.loc["A", "splice_year"] == 1960 and r.loc["B", "splice_year"] == 1961
    assert np.isclose(unified.loc[1961, "B"], mpd.loc[1961, "B"])
    assert np.allclose(unified["B"].pct_change().loc[1962:1980], wb["B"].pct_change().loc[1962:1980])


def test_splice_missing_country_raises():
    mpd = _levels(["A", "B"], range(1950, 1965))
    wb = _levels(["A"], range(1960, 1970))
    with pytest.raises(ValueError):
        data.splice_levels(mpd, wb, splice_year=1960, end=1969)


def test_aggregate_and_growth():
    lv = _levels(["A", "B", "C"], range(1870, 1880))
    agg = data.aggregate_levels(lv, {"g1": ["A", "B"], "g2": ["C"]})
    assert list(agg.columns) == ["world", "g1", "g2"]
    assert np.allclose(agg["world"], lv.sum(axis=1))
    gr = data.growth_rates(agg)
    assert np.isnan(gr.iloc[0, 0])
    assert np.isclose(gr.loc[1871, "g2"], (lv.loc[1871, "C"] / lv.loc[1870, "C"] - 1) * 100)


def test_build_on_real_file_maddison_only():
    b = data.build(use_worldbank=False)
    assert b.meta["end"] == 2022
    assert list(b.growth.columns) == ["world", "developed", "developing"]
    assert b.growth.index.min() == 1870 and b.growth.index.max() == 2022
    assert b.growth.loc[1871:].notna().all().all()
    assert set(b.gaps["code"]) == {"JPN", "IND", "IDN", "MEX"}
    assert b.interpolation_flags.values.sum() == 56
    # growth magnitudes are sane (percent)
    assert b.growth.abs().max().max() < 20
