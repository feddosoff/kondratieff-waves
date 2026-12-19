"""GDP per capita of the sample aggregates: group GDP / group population, growth in percent.

Population 1870–2018: Maddison Project Database 2020; 2019–2024: extended with World Bank growth (SP.POP.TOTL).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data
from src.population import load as load_wb_pop


def population(end: int = data.END_YEAR) -> pd.DataFrame:
    d = pd.read_excel(data.RAW_DIR / "mpd2020.xlsx", sheet_name="Full data", usecols=["countrycode", "year", "pop"])
    p = d.pivot(index="year", columns="countrycode", values="pop")[data.SAMPLE].loc[data.START_YEAR:2018] * 1e3
    gaps = p.isna().sum()
    if gaps.any():
        raise ValueError(f"Maddison 2020 population gaps: {gaps[gaps > 0].to_dict()}")
    wb = load_wb_pop()[data.SAMPLE].loc[2018:end]
    ext = wb.div(wb.loc[2018]).mul(p.loc[2018]).loc[2019:]
    return pd.concat([p, ext])


def levels_pc() -> pd.DataFrame:
    gdp = pd.read_csv(data.PROCESSED_DIR / "gdp_levels_countries.csv", index_col="year")
    return data.aggregate_levels(gdp) / data.aggregate_levels(population())


def growth_pc() -> pd.DataFrame:
    return data.growth_rates(levels_pc())


def worldbank_pc(codes=("WLD", "HIC", "LMY", "LMY−CHN")) -> pd.DataFrame:
    g, p = data.load_worldbank(), load_wb_pop()
    out = {}
    for c in codes:
        out[c] = (g["LMY"] - g["CHN"]) / (p["LMY"] - p["CHN"]) if c == "LMY−CHN" else g[c] / p[c]
    return data.growth_rates(pd.DataFrame(out)).loc[1961: data.END_YEAR]
