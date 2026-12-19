"""Checks of the almanac modules: phase statistic, calendar search, population, forecast test."""
import itertools

import numpy as np
import pandas as pd

from src import patents, per_capita
from src import phase_test as pt

YEARS = np.arange(1871, 2025)


def test_d_recovers_a_known_phase_gap():
    for cal in pt.CALENDARS.values():
        lab = pt.labels(YEARS, cal)
        x = np.array([3.0 if cal[i][1] == pt.A else 1.5 for i in lab])
        assert np.isclose(pt.d_stat(x, lab, cal)[0], 1.5)
        assert np.allclose(pt.pair_diffs(x, lab, cal), 1.5)


def test_flex_max_equals_brute_force():
    x = np.random.default_rng(1).normal(size=len(YEARS))
    ranges = [(1874, 1876), (1890, 1893), (1914, 1917), (1945, 1947)]
    best = -np.inf
    for starts in itertools.product(*[range(a, b + 1) for a, b in ranges]):
        cal = [(1871, pt.A)] + [(s, pt.B_ if i % 2 == 0 else pt.A) for i, s in enumerate(starts)]
        d = pt.d_stat(x, pt.labels(YEARS, cal), cal)[0]
        if d > best:
            best, arg = d, list(starts)
    got, path = pt.flex_max(x, YEARS, ranges)
    assert np.isclose(got[0], best) and path == arg


def test_flex_is_at_least_as_good_as_published_calendars():
    g = per_capita.growth_pc()["world"].dropna()
    top = pt.flex_max(g.values, g.index.values)[0][0]
    for name in ("KG1", "KG2"):
        cal = pt.CALENDARS[name]
        assert top >= pt.d_stat(g.values, pt.labels(g.index.values, cal), cal)[0]


def test_ar1_p_is_roughly_uniform_without_a_wave():
    rng = np.random.default_rng(0)
    p = [pt.test_series(pd.Series(rng.normal(size=len(YEARS)), YEARS), "noise", {"KG2": pt.CALENDARS["KG2"]}, B=300,
                        seed=i, flex=False)[0]["p_ar1"] for i in range(150)]
    assert 0.4 < np.mean(p) < 0.6


def test_population_complete_and_growth_plausible():
    pop = per_capita.population()
    assert not pop.loc[1870:2024].isna().any().any()
    assert np.abs(np.diff(np.log(pop.loc[1950:2024].sum(axis=1)))).max() < 0.04


def test_forecast_power_increases_with_effect():
    g = pd.Series(np.random.default_rng(3).normal(2, 1.5, 64), np.arange(1961, 2025))
    r = pt.forecast_power(g, B=5000)
    powers = [r[k] for k in r if k.startswith("power_")]
    assert powers == sorted(powers) and powers[0] > 0.05


def test_patent_growth_series():
    g = patents.growth()
    assert g.index[0] == 1791 and g.index[-1] == 2020 and not g.isna().any()
