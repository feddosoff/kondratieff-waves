import numpy as np
import pandas as pd

from src.robustness import chain_linked_growth, equal_weighted_growth


def test_chain_linked_growth_ignores_entry_year():
    yrs = range(1948, 1954)
    lv = pd.DataFrame({"A": [100.0, 110, 121, 133.1, 146.41, 161.051],
                       "B": [np.nan, np.nan, np.nan, 1000, 1100, 1210]}, index=yrs)
    g = chain_linked_growth(lv)
    # B enters in 1951: its level must not show up as growth in 1951
    assert np.allclose(g.loc[1949:1953].values, 10.0)
    assert np.isnan(g.loc[1948])


def test_equal_weighted_growth_is_mean_of_country_growth():
    lv = pd.DataFrame({"A": [100.0, 110, 121], "B": [10.0, 9, 9]}, index=[2000, 2001, 2002])
    g = equal_weighted_growth(lv)
    assert np.isclose(g.loc[2001], (10 + -10) / 2)
    assert np.isclose(g.loc[2002], (10 + 0) / 2)
