"""Paper 2, phase 1 (brief v6 §4, §7): load the long UK series, extend them to 2024, document artefacts.

Rule of brief v6 §8: the long series are **not analysed** before the OSF registration. This module only
loads, splices and documents them; its checks are load checks (spans, gaps, units, interpolated / frozen
stretches, agreement of sources on their overlap) and a plot of the **levels** for visual error checking.
No spectra, filters or cycle statistics are computed here.

Series (main unit of analysis: England → Great Britain → United Kingdom, brief §5.1)
--------------------------------------------------------------------------------------
=============  ===========  ==================================================================  =========
key            span         construction                                                       transform
=============  ===========  ==================================================================  =========
cpi            1209–2024    BoE Millennium A1/A47 CPI (Clark → Schumpeter–Gilboy → … → ONS),   dlog
                            extended 2017–2024 by ONS D7BT (ratio splice at 2016)
gdp            1270–2024    BoE A1 composite real GDP at factor cost (England 1270–1700,        dlog
                            UK constant borders 1701+), extended by ONS ABMI (market prices)
consol         1703–2024    BoE A1 consol / long-term government yield, extended by OECD        diff
                            10-y yield IRLT (difference splice at 2016)
bank_rate      1695–2024    BoE A1 Bank Rate, calendar-year average; 2017–2024 computed from    diff
                            the BoE Bank Rate change history (day-weighted average)
shares         1700–2024    BoE A1 share price index (year end), extended by OECD SHARE         dlog_real
                            (December value; ratio splice at 2016); real = deflated by cpi
coal           1700–2024    OWID UK coal production (NIC/Fouquet < 1900, Etemad–Luciani          dlog
                            1900–1964, Energy Institute 1965+)
patents_eng    1700–1851    Bottomley (2014) via OWID, patents awarded in England               dlog1p
patents_us     1790–2020    USPTO utility patents via OWID                                      dlog
population     1086–2016    BoE A1 population of England (control variable, brief §4.6)        dlog
=============  ===========  ==================================================================  =========

Outputs (``data/processed/paper2/``): ``levels.csv``, ``stationary.csv`` (transformed, not winsorised),
``sources.csv`` (source label per series-year), ``load_checks.csv``, ``splice_checks.csv``,
``artifacts.yaml``; figure ``figures/paper2/fig_p2_levels_check.png``.

Raw inputs (``data/raw/paper2/``): ``boe_millennium.xlsx`` (git-ignored, 27 MB; the columns used are
extracted to ``boe_a1_extract.csv``, which is committed), ONS / OECD / OWID CSVs, ``boe_bank_rate_changes.csv``
(table of https://www.bankofengland.co.uk/boeapps/database/Bank-Rate.asp, fetched 2026-10-02),
``JSTdatasetR6.dta`` (secondary unit, coverage only). ``python -m src.p2.data --fetch`` re-downloads the
small files.

Run ``python -m src.p2.data``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "paper2"
OUT = ROOT / "data" / "processed" / "paper2"
FIG = ROOT / "figures" / "paper2"
BOE_XLSX = RAW / "boe_millennium.xlsx"
BOE_EXTRACT = RAW / "boe_a1_extract.csv"
END_YEAR = 2024
BOE_END = 2016

# Columns of sheet "A1. Headline series" (0-based; header rows 0–6, data from row 7 = year 1086).
BOE_A1_COLUMNS: dict[str, int] = {
    "gdp_uk_mp": 1,          # real UK GDP at market prices, constant borders, £mn 2013, 1700+
    "gdp_england_fc": 9,     # real GDP of England at factor cost, 1270+
    "gdp_composite": 11,     # composite English (≤1700) / UK (1701+) real GDP at factor cost, 2013=100
    "pop_england": 25,       # 000s, 1086+
    "gdp_deflator": 34,
    "earnings": 39,          # average weekly earnings, £, 1209+
    "cpi": 40,               # 2015=100, 1209+
    "real_wages": 42,
    "wpi": 43,               # 2010=100, 1661+
    "bank_rate_end": 44,     # % end period, 1694+
    "bank_rate_avg": 45,     # % calendar-year average, 1695+
    "yield_10y": 46,         # %, 1929+
    "consol": 47,            # %, calendar-year average, 1703+
    "shares": 51,            # April 1962=100, year end, 1700+
}
BOE_A1_FIRST_ROW = 7

URLS: dict[str, str] = {
    "ons_d7bt.csv": "https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23",
    "ons_l522.csv": "https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/l522/mm23",
    "ons_abmi.csv": "https://www.ons.gov.uk/generator?format=csv&uri=/economy/grossdomesticproductgdp/timeseries/abmi/pn2",
    "oecd_finmark_gbr_annual.csv": "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/"
                                   "GBR.A........?startPeriod=1990&format=csvfilewithlabels",
    "oecd_finmark_gbr_monthly.csv": "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/"
                                    "GBR.M.SHARE+IRSTCI+IRLT.......?startPeriod=1990&format=csvfilewithlabels",
    "owid_coal-production-by-country.csv": "https://ourworldindata.org/grapher/coal-production-by-country.csv"
                                           "?v=1&csvType=full&useColumnShortNames=false",
    "owid_number-of-patents-through-the-industrial-revolution.csv":
        "https://ourworldindata.org/grapher/number-of-patents-through-the-industrial-revolution.csv"
        "?v=1&csvType=full&useColumnShortNames=false",
    "owid_annual-patents-invention-united-states-1790.csv":
        "https://ourworldindata.org/grapher/annual-patents-invention-united-states-1790.csv"
        "?v=1&csvType=full&useColumnShortNames=false",
}

TRANSFORMS = ("dlog", "dlog1p", "diff", "dlog_real")


# ---------------------------------------------------------------------------------------------------------
# Documented artefacts (from the source documentation; brief §2.6). Auto-detected stretches are added at
# build time. "[check]" marks statements to verify against Thomas & Dimsdale (2017) / the original sources.
# ---------------------------------------------------------------------------------------------------------
MANUAL_ARTIFACTS: dict[str, dict] = {
    "cpi": {
        "description": "Consumer price index, England → GB → UK, 2015=100",
        "role": "metric",
        "timing": "annual average",
        "segments": [
            {"start": 1209, "end": 1661, "source": "Clark (2009, 2014) cost of living, England",
             "construction": "reconstruction from commodity prices; missing years log-linearly interpolated "
                             "(see interpolated_runs)"},
            {"start": 1662, "end": 1750, "source": "Schumpeter–Gilboy consumer price index (Mitchell 1988)",
             "construction": "commodity-price index, England"},
            {"start": 1751, "end": 1770, "source": "Crafts and Mills (1994)", "construction": "GB cost of living"},
            {"start": 1771, "end": 1882, "source": "Feinstein (1998)", "construction": "GB cost of living"},
            {"start": 1883, "end": 1914, "source": "Feinstein (1991)", "construction": "UK cost of living"},
            {"start": 1915, "end": 1949, "source": "ONS (O'Donoghue et al. 2004)", "construction": "cost of living / RPI"},
            {"start": 1950, "end": 2016, "source": "ONS CPI (BoE A47)", "construction": "official index"},
            {"start": 2017, "end": END_YEAR, "source": "ONS D7BT (MM23)", "construction": "official index"},
        ],
        "splices": [1662, 1751, 1771, 1883, 1915, 1950, 2017],
        "source_years_verified": "verified numerically 2026-10-02: CPI growth equals the named A47 source column "
                                 "exactly in each span (splice = first year whose growth comes from the new source)",
        "territory_changes": [1707, 1801, 1922],
        "smoothing": "pre-1750 indices are built from a limited basket of commodity prices; no explicit moving "
                     "average documented [check Clark 2009] → w ~ U{1..11} nuisance for 1209–1750 (brief §2.6)",
        "measurement_noise": "decreasing over time; no published standard errors → nuisance parameter",
    },
    "gdp": {
        "description": "Real GDP: England 1270–1700, UK constant post-1922 borders 1701+ (BoE A1 composite, factor cost)",
        "role": "metric",
        "timing": "annual",
        "segments": [
            {"start": 1270, "end": 1700, "source": "Broadberry et al. (2015), English GDP(O)",
             "construction": "output-based reconstruction (agriculture, industry, services)"},
            {"start": 1701, "end": 1801, "source": "Broadberry et al. (2015), GB GDP(O) (BoE A8 col. 38)",
             "construction": "output-based reconstruction"},
            {"start": 1802, "end": 1920, "source": "BoE chain-linked GB+NI estimate (A8 col. 90): Broadberry et al., "
                                                   "Feinstein (1972) compromise, Solomou and Weale (1991) balanced 1870–1913",
             "construction": "chain-linked; internal source changes around 1855 / 1870 / 1914 [check exact years]"},
            {"start": 1921, "end": 1948, "source": "Sefton and Weale (1995) balanced GDP (A8 col. 93)",
             "construction": "balanced output–expenditure–income estimate"},
            {"start": 1949, "end": 2016, "source": "ONS GDP at factor cost (A8 col. 95)", "construction": "official"},
            {"start": 2017, "end": END_YEAR, "source": "ONS ABMI (market prices, chained volume)",
             "construction": "official; market prices vs factor-cost composite"},
        ],
        "splices": [1701, 1802, 1855, 1870, 1914, 1921, 1949, 2017],
        "territory_changes": [1707, 1801, 1922],
        "smoothing": "Broadberry et al. sectoral series partly interpolated between benchmark years and smoothed "
                     "[check] → w ~ U{1..11} nuisance for 1270–1819",
        "measurement_noise": "decreasing; Broadberry et al. give no annual s.e. → nuisance parameter",
        "source_years_verified": "1701, 1802, 1921, 1949 verified numerically 2026-10-02: composite growth equals the "
                                 "named A8 column exactly in those spans",
    },
    "consol": {
        "description": "Long-term government bond yield, %",
        "role": "metric",
        "timing": "calendar-year average",
        "segments": [
            {"start": 1703, "end": 1726, "source": "yields on new long-term issues (BoE A31)", "construction": ""},
            {"start": 1727, "end": 1755, "source": "3 % perpetual annuities (BoE A31)", "construction": ""},
            {"start": 1756, "end": 2015, "source": "Consols (BoE A31/M10); Klovland (1994) adjustment 1888–1903",
             "construction": "market yield"},
            {"start": 2016, "end": 2016, "source": "BoE 20-y zero-coupon yield", "construction": "market yield"},
            {"start": 2017, "end": END_YEAR, "source": "OECD IRLT (10-y benchmark)", "construction": "difference splice"},
        ],
        "splices": [1727, 1756, 1888, 1904, 2016, 2017],
        "territory_changes": [],
        "smoothing": "none (market data); 1703–1726 sparse new-issue yields [check for repeated values]",
        "measurement_noise": "small",
    },
    "bank_rate": {
        "description": "Bank Rate (official rate), %, calendar-year average",
        "role": "metric (informative only from 1822)",
        "timing": "calendar-year average; 2017+ day-weighted from change dates",
        "segments": [
            {"start": 1695, "end": 1971, "source": "Bank Rate (BoE A31/M9)", "construction": "administered rate"},
            {"start": 1972, "end": 2006, "source": "MLR / Band 1 dealing rate / repo rate (BoE A31)", "construction": ""},
            {"start": 2007, "end": 2016, "source": "Bank Rate (BoE A31)", "construction": ""},
            {"start": 2017, "end": END_YEAR, "source": "BoE Bank Rate change history", "construction": "day-weighted average"},
        ],
        "splices": [1972, 2017],
        "territory_changes": [],
        "smoothing": "none",
        "measurement_noise": "none (administered)",
        "notes": "Usury laws capped rates at 5 % (1714–1833): Bank Rate is frozen at 5 % for 1720–1821, i.e. the "
                 "series carries no market information before 1822. Long-run rate analysis should use consol.",
    },
    "shares": {
        "description": "Share price index, April 1962=100 (nominal); real version deflated by cpi",
        "role": "metric",
        "timing": "year end, except Mirowski's annual averages (1700–1810)",
        "segments": [
            {"start": 1700, "end": 1810, "source": "Mirowski (1981): unweighted average of six companies",
             "construction": "annual average"},
            {"start": 1811, "end": 1824, "source": "Gayer, Rostow and Schwartz (1953) excl. mines", "construction": "year end"},
            {"start": 1825, "end": 1869, "source": "Acheson et al. (2009), 681 companies",
             "construction": "market-capitalisation weighted"},
            {"start": 1870, "end": 1913, "source": "Grossman (1997), 520–1150 securities",
             "construction": "market-capitalisation weighted"},
            {"start": 1914, "end": 1961, "source": "Banker's Magazine / Morgan (1952) / LCES / Actuaries' indices (BoE M13)",
             "construction": "year end; several index changes inside the segment"},
            {"start": 1962, "end": 2016, "source": "FTSE All-Share (BoE M13)", "construction": "year end"},
            {"start": 2017, "end": END_YEAR, "source": "OECD SHARE (December value)", "construction": "ratio splice"},
        ],
        "splices": [1811, 1825, 1870, 1914, 1962, 2017],
        "territory_changes": [],
        "smoothing": "averaging (annual mean) in the Mirowski segment vs year-end later: timing change at 1811",
        "measurement_noise": "few companies before 1811 → high idiosyncratic noise",
        "source_years_verified": "from BoE A31 columns 30–36 and M13 source rows (2026-10-02)",
    },
    "coal": {
        "description": "UK coal production, TWh",
        "role": "metric (energy)",
        "timing": "annual",
        "segments": [
            {"start": 1700, "end": 1899, "source": "NIC (2020) UK historical energy data / Fouquet",
             "construction": "reconstruction; linear interpolation between benchmarks in the 18th century"},
            {"start": 1900, "end": 1964, "source": "Etemad and Luciani (1991)", "construction": ""},
            {"start": 1965, "end": END_YEAR, "source": "Energy Institute Statistical Review / EIA", "construction": ""},
        ],
        "splices": [1900, 1965],
        "territory_changes": [1922],
        "smoothing": "benchmark interpolation (see interpolated_runs)",
        "measurement_noise": "nuisance parameter",
        "notes": "Industry collapse after 1990 (production → ~0 by 2024): the end of the series is dominated by "
                 "a structural decline; strikes 1921, 1926, 1984 give single-year outliers.",
    },
    "patents_eng": {
        "description": "Patents awarded in England (Bottomley 2014, via OWID)",
        "role": "metric (technology, 4A); covariate for M4 / Tech_proxy",
        "timing": "annual counts",
        "segments": [{"start": 1700, "end": 1851, "source": "Bottomley (2014), EEH 54", "construction": "count"}],
        "splices": [],
        "territory_changes": [],
        "smoothing": "none",
        "measurement_noise": "Poisson-like count noise; counts of 1–10 before ~1750 → transform log(1+x)",
        "notes": "Ends 1851 (Patent Law Amendment Act 1852 changed the system); post-1852 UK counts not found in "
                 "machine-readable form.",
    },
    "patents_us": {
        "description": "US utility (invention) patents granted (USPTO via OWID)",
        "role": "metric (technology, 4A) — US, not UK; for the secondary/core unit and Tech_proxy",
        "timing": "annual counts",
        "segments": [{"start": 1790, "end": 2020, "source": "USPTO, U.S. patent activity since 1790", "construction": "count"}],
        "splices": [],
        "territory_changes": [],
        "smoothing": "none",
        "measurement_noise": "small; 1836 Patent Office fire / Patent Act 1836 regime change",
        "notes": "1790–1835 counts are small and reflect a registration (not examination) regime.",
    },
    "population": {
        "description": "Population of England, thousands",
        "role": "control (brief §4.6)",
        "timing": "annual",
        "segments": [{"start": 1086, "end": 2016, "source": "BoE A21 (Broadberry et al. 2015; Wrigley et al.)",
                      "construction": "benchmark years (1086, 1290, …) log-linearly interpolated before 1541 [check]"}],
        "splices": [1541],
        "territory_changes": [],
        "smoothing": "interpolation between benchmarks",
        "measurement_noise": "nuisance",
    },
}

TRANSFORM_OF: dict[str, str] = {
    "cpi": "dlog", "gdp": "dlog", "consol": "diff", "bank_rate": "diff", "shares": "dlog_real",
    "coal": "dlog", "patents_eng": "dlog1p", "patents_us": "dlog", "population": "dlog",
}


# ---------------------------------------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------------------------------------
def fetch(names: list[str] | None = None) -> None:
    """Re-download the small raw files with curl (anti-bot pages need a browser user agent)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if names and name not in names:
            continue
        dest = RAW / name
        cmd = ["curl", "-s", "-L", "-A", "Mozilla/5.0", "--max-time", "120", "-o", str(dest), url]
        subprocess.run(cmd, check=True)
        print(f"fetched {name} ({dest.stat().st_size} bytes)")
    coal = RAW / "owid_coal-production-by-country.csv"
    if coal.exists():  # keep the committed file small
        c = pd.read_csv(coal)
        c[c["Entity"].isin(["United Kingdom", "World"])].to_csv(coal, index=False)


def extract_boe(xlsx: Path = BOE_XLSX, dest: Path = BOE_EXTRACT) -> pd.DataFrame:
    """Extract the BoE A1 columns used here into a small committed CSV (the xlsx is git-ignored)."""
    df = pd.read_excel(xlsx, sheet_name="A1. Headline series", header=None)
    years = pd.to_numeric(df.iloc[BOE_A1_FIRST_ROW:, 0], errors="coerce")
    ok = years.notna().values
    out = pd.DataFrame(index=pd.Index(years[ok].astype(int).values, name="year"))
    for key, col in BOE_A1_COLUMNS.items():
        out[key] = pd.to_numeric(df.iloc[BOE_A1_FIRST_ROW:, col], errors="coerce").values[ok]
    out.to_csv(dest, float_format="%.10g")
    return out


def load_boe(path: Path = BOE_EXTRACT) -> pd.DataFrame:
    if not path.exists():
        return extract_boe(dest=path)
    return pd.read_csv(path, index_col="year")


def load_ons(name: str) -> pd.Series:
    """Annual values from an ONS 'generator' CSV (rows like "1988","49.6")."""
    vals = {}
    for line in (RAW / name).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r'"(\d{4})","([-\d.]+)"', line.strip())
        if m:
            vals[int(m.group(1))] = float(m.group(2))
    return pd.Series(vals, dtype=float).sort_index()


def load_oecd(measure: str, freq: str = "A", month: int | None = None) -> pd.Series:
    path = RAW / ("oecd_finmark_gbr_annual.csv" if freq == "A" else "oecd_finmark_gbr_monthly.csv")
    d = pd.read_csv(path)
    d = d[d["MEASURE"] == measure]
    if freq == "A":
        s = d.set_index(d["TIME_PERIOD"].astype(int))["OBS_VALUE"]
    else:
        per = d["TIME_PERIOD"].astype(str)
        d = d[per.str.endswith(f"-{month:02d}")]
        s = d.set_index(d["TIME_PERIOD"].str[:4].astype(int))["OBS_VALUE"]
    if s.index.duplicated().any():
        raise ValueError(f"OECD {measure}: duplicated periods (more than one unit/adjustment?)")
    return s.astype(float).sort_index()


def load_owid(name: str, entity: str) -> pd.Series:
    d = pd.read_csv(RAW / name)
    d = d[d["Entity"] == entity]
    return d.set_index("Year").iloc[:, -1].astype(float).sort_index()


def bank_rate_annual_average(path: Path = RAW / "boe_bank_rate_changes.csv",
                             years: range = range(2017, END_YEAR + 1)) -> pd.Series:
    """Calendar-year average of Bank Rate weighted by days in force (from the BoE change history)."""
    ch = pd.read_csv(path)
    ch["date"] = pd.to_datetime(ch["date"], format="%d %b %y")
    ch = ch.sort_values("date").set_index("date")["bank_rate"].astype(float)
    daily = ch.reindex(pd.date_range(ch.index.min(), f"{max(years)}-12-31", freq="D")).ffill()
    return pd.Series({y: daily.loc[f"{y}-01-01":f"{y}-12-31"].mean() for y in years})


def load_jst(path: Path = RAW / "JSTdatasetR6.dta") -> pd.DataFrame:
    """JST Macrohistory R6 panel (secondary unit: core 1870–2020). Coverage only in phase 1."""
    return pd.read_stata(path)


# ---------------------------------------------------------------------------------------------------------
# Splicing and artefact detection
# ---------------------------------------------------------------------------------------------------------
def ratio_splice(base: pd.Series, ext: pd.Series, link: int) -> tuple[pd.Series, float]:
    """``base`` up to ``link``; ``ext * base[link]/ext[link]`` after. Returns (series, ratio)."""
    if link not in base.index or pd.isna(base.get(link)) or link not in ext.index:
        raise ValueError(f"link year {link} missing in base or extension")
    ratio = float(base[link] / ext[link])
    tail = ext.loc[link + 1:] * ratio
    return pd.concat([base.loc[:link], tail]), ratio


def diff_splice(base: pd.Series, ext: pd.Series, link: int) -> tuple[pd.Series, float]:
    """``base`` up to ``link``; ``ext + (base[link] − ext[link])`` after. Returns (series, offset)."""
    if link not in base.index or pd.isna(base.get(link)) or link not in ext.index:
        raise ValueError(f"link year {link} missing in base or extension")
    offset = float(base[link] - ext[link])
    tail = ext.loc[link + 1:] + offset
    return pd.concat([base.loc[:link], tail]), offset


def _runs(mask: pd.Series) -> list[tuple[int, int]]:
    """Consecutive True stretches of a boolean Series indexed by year → [(start, end)]."""
    out, start, prev = [], None, None
    for y, v in mask.items():
        if v and start is None:
            start = y
        if not v and start is not None:
            out.append((start, prev))
            start = None
        prev = y
    if start is not None:
        out.append((start, prev))
    return out


def detect_interpolated(x: pd.Series, rtol: float = 1e-6, min_years: int = 1) -> list[dict]:
    """Stretches that lie exactly on a straight line in levels or in logs (benchmark interpolation),
    and frozen stretches (constant value).

    A year t is interior to an interpolated stretch if the second difference at t is ≈ 0 (points t−1, t, t+1
    collinear). Returns dicts with interior years ``start``–``end``, benchmark years ``start−1`` and ``end+1``
    and ``kind`` ∈ {constant, linear, loglinear}. Only stretches with ≥ ``min_years`` interior years.
    """
    x = x.dropna().astype(float)
    if len(x) < 3:
        return []
    yrs = x.index.values
    contiguous = pd.Series(np.r_[False, np.diff(yrs) == 1], index=x.index)
    both = contiguous & contiguous.shift(-1, fill_value=False)  # t−1, t, t+1 all present
    scale = x.abs().rolling(3, center=True).max().clip(lower=1e-12)
    d1 = x.diff()
    const = (d1.abs() <= rtol * scale) & (d1.shift(-1).abs() <= rtol * scale) & both
    lin = ((x.shift(-1) - 2 * x + x.shift(1)).abs() <= rtol * scale) & both & ~const
    loglin = pd.Series(False, index=x.index)
    if (x > 0).all():
        lx = np.log(x)
        loglin = ((lx.shift(-1) - 2 * lx + lx.shift(1)).abs() <= rtol) & both & ~const & ~lin
    out = []
    for kind, mask in (("constant", const), ("linear", lin), ("loglinear", loglin)):
        for s, e in _runs(mask):
            if e - s + 1 >= min_years:
                out.append({"kind": kind, "start": int(s), "end": int(e), "n_years": int(e - s + 1),
                            "benchmarks": [int(s - 1), int(e + 1)]})
    return sorted(out, key=lambda r: r["start"])


def transform(levels: pd.Series, kind: str, deflator: pd.Series | None = None) -> pd.Series:
    """Stationary component of brief v6 §4 (percent): growth / inflation (100·Δln), change in yield (Δ, pp),
    real growth (100·Δln(P/CPI)), or 100·Δln(1+x) for small counts."""
    if kind == "dlog":
        return 100 * np.log(levels).diff()
    if kind == "dlog1p":
        return 100 * np.log1p(levels).diff()
    if kind == "diff":
        return levels.diff()
    if kind == "dlog_real":
        if deflator is None:
            raise ValueError("dlog_real needs a deflator")
        p = levels / deflator.reindex(levels.index)
        return 100 * np.log(p).diff()
    raise ValueError(f"unknown transform {kind!r}; expected one of {TRANSFORMS}")


# ---------------------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Build:
    levels: pd.DataFrame
    sources: pd.DataFrame
    stationary: pd.DataFrame
    splice_checks: pd.DataFrame
    load_checks: pd.DataFrame
    artifacts: dict = field(default_factory=dict)


def _overlap_check(series: str, link: int, method: str, base: pd.Series, ext: pd.Series, link_value: float,
                   transform_kind: str) -> dict:
    """Agreement of two sources on their common years: correlation and mean |difference| of the
    transformed series (load check of the splice, not an analysis of dynamics)."""
    common = base.dropna().index.intersection(ext.dropna().index)
    row = {"series": series, "link_year": link, "method": method, "link_value": link_value,
           "overlap_start": int(common.min()) if len(common) else None,
           "overlap_end": int(common.max()) if len(common) else None, "overlap_n": len(common)}
    if len(common) >= 4:
        k = "diff" if transform_kind == "diff" else "dlog"
        a, b = transform(base.loc[common], k).dropna(), transform(ext.loc[common], k).dropna()
        row["overlap_corr"] = float(np.corrcoef(a, b)[0, 1])
        row["overlap_mean_abs_diff"] = float((a - b).abs().mean())
    return row


def build(end_year: int = END_YEAR) -> Build:
    boe = load_boe()
    levels, sources, checks = {}, {}, []

    def label(s: pd.Series, segments: list[dict]) -> pd.Series:
        lab = pd.Series(index=s.index, dtype=object)
        for seg in segments:
            lab.loc[seg["start"]:seg["end"]] = seg["source"]
        return lab

    # CPI: BoE → ONS D7BT (both 2015=100)
    cpi_b = boe["cpi"].dropna()
    ons_cpi = load_ons("ons_d7bt.csv")
    levels["cpi"], r = ratio_splice(cpi_b, ons_cpi, BOE_END)
    checks.append(_overlap_check("cpi", BOE_END, "ratio", cpi_b, ons_cpi, r, "dlog"))

    # GDP: BoE composite (factor cost) → ONS ABMI (market prices)
    gdp_b = boe["gdp_composite"].dropna()
    abmi = load_ons("ons_abmi.csv")
    levels["gdp"], r = ratio_splice(gdp_b, abmi, BOE_END)
    checks.append(_overlap_check("gdp", BOE_END, "ratio", gdp_b, abmi, r, "dlog"))

    # Consol / long yield → OECD IRLT (10 y)
    con_b = boe["consol"].dropna()
    irlt = load_oecd("IRLT")
    levels["consol"], off = diff_splice(con_b, irlt, BOE_END)
    checks.append(_overlap_check("consol", BOE_END, "difference", con_b, irlt, off, "diff"))
    # internal check of the BoE long-yield chain against its own 10-y series
    checks.append(_overlap_check("consol_vs_boe10y", BOE_END, "none", con_b, boe["yield_10y"].dropna(),
                                 np.nan, "diff"))

    # Bank Rate: BoE calendar-year average → day-weighted average from the change history
    br_b = boe["bank_rate_avg"].dropna()
    br_e = bank_rate_annual_average(years=range(2000, end_year + 1))
    levels["bank_rate"] = pd.concat([br_b.loc[:BOE_END], br_e.loc[BOE_END + 1:]])
    checks.append(_overlap_check("bank_rate", BOE_END, "none (same rate)", br_b, br_e, 0.0, "diff"))

    # Shares: BoE year-end index → OECD SHARE December value
    sh_b = boe["shares"].dropna()
    sh_e = load_oecd("SHARE", freq="M", month=12)
    levels["shares"], r = ratio_splice(sh_b, sh_e, BOE_END)
    checks.append(_overlap_check("shares", BOE_END, "ratio", sh_b, sh_e, r, "dlog"))

    # Coal, patents, population
    levels["coal"] = load_owid("owid_coal-production-by-country.csv", "United Kingdom")
    levels["patents_eng"] = load_owid("owid_number-of-patents-through-the-industrial-revolution.csv", "England")
    levels["patents_us"] = load_owid("owid_annual-patents-invention-united-states-1790.csv", "United States")
    levels["population"] = boe["pop_england"].dropna()

    for k in levels:
        levels[k] = levels[k].loc[:end_year]
        levels[k].index = levels[k].index.astype(int)
        sources[k] = label(levels[k], MANUAL_ARTIFACTS[k]["segments"])

    lv = pd.DataFrame(levels).sort_index()
    lv.index.name = "year"
    src = pd.DataFrame(sources).reindex(lv.index)
    st = pd.DataFrame({k: transform(lv[k].dropna(), TRANSFORM_OF[k],
                                    deflator=lv["cpi"] if TRANSFORM_OF[k] == "dlog_real" else None)
                       for k in lv.columns}).reindex(lv.index)

    load_rows, artifacts = [], {}
    for k in lv.columns:
        s = lv[k].dropna()
        full = np.arange(s.index.min(), s.index.max() + 1)
        # integer counts hit three collinear points by chance (e.g. 3, 4, 5): require ≥ 2 interior years
        is_count = bool(np.allclose(s, np.round(s)))
        runs = detect_interpolated(s, min_years=2 if is_count else 1)
        n_interp = sum(r["n_years"] for r in runs if r["kind"] != "constant")
        n_const = sum(r["n_years"] for r in runs if r["kind"] == "constant")
        load_rows.append({
            "series": k, "start": int(s.index.min()), "end": int(s.index.max()), "n": len(s),
            "internal_gaps": int(len(full) - len(s)), "nonpositive": int((s <= 0).sum()),
            "min": float(s.min()), "max": float(s.max()), "transform": TRANSFORM_OF[k],
            "interpolated_years": int(n_interp), "frozen_years": int(n_const),
            "interpolated_runs": len([r for r in runs if r["kind"] != "constant"]),
        })
        a = dict(MANUAL_ARTIFACTS[k])
        a["span"] = [int(s.index.min()), int(s.index.max())]
        a["transform"] = TRANSFORM_OF[k]
        a["interpolated_runs"] = [r for r in runs if r["kind"] != "constant"]
        a["frozen_runs"] = [r for r in runs if r["kind"] == "constant"]
        sp = [c for c in checks if c["series"] == k]
        if sp:
            a["extension_splice"] = {kk: (None if isinstance(v, float) and np.isnan(v) else v)
                                     for kk, v in sp[0].items() if kk != "series"}
        artifacts[k] = a

    meta = {
        "_about": "Artefact documentation per series (brief v6 §2.6, phase 1). Manual fields come from the "
                  "source documentation (BoE Millennium v3.1 sheets A1/A8/A21/A31/A47, OWID metadata); "
                  "interpolated_runs / frozen_runs are detected automatically (exact collinearity of 3+ "
                  "consecutive points in levels or logs, rtol 1e-6). '[check]' = to verify before registration.",
        "end_year": end_year,
        "unit_of_analysis": "England → GB → UK (brief §5.1)",
    }
    return Build(lv, src, st, pd.DataFrame(checks), pd.DataFrame(load_rows), {"meta": meta, **artifacts})


def jst_coverage(jst: pd.DataFrame | None = None) -> pd.DataFrame:
    jst = load_jst() if jst is None else jst
    cols = ["rgdpmad", "cpi", "stir", "ltrate", "eq_capgain", "pop"]
    rows = []
    for iso, g in jst.groupby("iso"):
        for c in cols:
            v = g.set_index("year")[c].dropna()
            rows.append({"iso": iso, "variable": c, "start": int(v.index.min()) if len(v) else None,
                         "end": int(v.index.max()) if len(v) else None, "n": len(v)})
    return pd.DataFrame(rows)


def plot_levels(lv: pd.DataFrame, artifacts: dict, path: Path) -> None:
    """Levels only (visual error check, brief §7 phase 1). Splice years dashed, interpolated stretches shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(lv.columns)
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 2.1 * len(keys)), sharex=True)
    for ax, k in zip(axes, keys):
        s = lv[k].dropna()
        log = TRANSFORM_OF[k] != "diff" and (s > 0).all()
        ax.plot(s.index, s.values, lw=0.8, color="black")
        if log:
            ax.set_yscale("log")
        for y in artifacts[k]["splices"]:
            ax.axvline(y, color="tab:blue", ls="--", lw=0.6)
        for r in artifacts[k]["interpolated_runs"]:
            ax.axvspan(r["start"] - 0.5, r["end"] + 0.5, color="tab:orange", alpha=0.35, lw=0)
        for r in artifacts[k]["frozen_runs"]:
            ax.axvspan(r["start"] - 0.5, r["end"] + 0.5, color="tab:red", alpha=0.2, lw=0)
        ax.set_ylabel(k, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_title("Paper 2 series — levels (load check). Dashed: splices; orange: interpolated; red: frozen",
                      fontsize=9)
    axes[-1].set_xlim(1080, END_YEAR + 5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write(b: Build, out: Path = OUT, fig_dir: Path = FIG) -> None:
    out.mkdir(parents=True, exist_ok=True)
    b.levels.to_csv(out / "levels.csv", float_format="%.10g")
    b.sources.to_csv(out / "sources.csv")
    b.stationary.to_csv(out / "stationary.csv", float_format="%.8g")
    b.splice_checks.to_csv(out / "splice_checks.csv", index=False, float_format="%.6g")
    b.load_checks.to_csv(out / "load_checks.csv", index=False, float_format="%.6g")
    with open(out / "artifacts.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(b.artifacts, f, allow_unicode=True, sort_keys=False, width=110)
    jst_coverage().to_csv(out / "jst_coverage.csv", index=False)
    plot_levels(b.levels, b.artifacts, fig_dir / "fig_p2_levels_check.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fetch", action="store_true", help="re-download ONS / OECD / OWID raw files")
    p.add_argument("--extract-boe", action="store_true", help="re-extract BoE A1 columns from the xlsx")
    args = p.parse_args(argv)
    if args.fetch:
        fetch()
    if args.extract_boe or not BOE_EXTRACT.exists():
        extract_boe()
    b = build()
    write(b)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(b.load_checks.to_string(index=False))
        print()
        print(b.splice_checks.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
