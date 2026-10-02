"""Step 0 (data): build the three GDP growth series, 1870–2024.

Series
------
* ``developed``  — constant sample of 20 countries (19 with full annual Maddison
  coverage 1870–2022 + Japan with gaps 1871–1884).
* ``developing`` — constant sample of 8 countries (5 full + India, Indonesia, Mexico
  with gaps).
* ``world``      — developed + developing (sum of levels).

Construction
------------
1. Maddison Project Database 2023 (OWID mirror ``data/raw/owid_gdp.csv``):
   GDP = gdppc × pop, constant 2011 int$, annual 1870–2022 for the sample countries.
2. Gaps inside 1870–2022 are filled by **linear interpolation of log GDP** between
   the surrounding observed (benchmark) years. Every interpolated country-year is
   flagged in ``interpolation_flags.csv`` (goes to the Appendix).
3. World Bank ``NY.GDP.MKTP.KD`` (constant 2015 US$) is spliced **by levels**
   per country at ``splice_year`` (default 1960, per the pipeline spec):
   ``ratio = maddison[splice_year] / worldbank[splice_year]``,
   ``unified = maddison[:splice_year] ∪ worldbank[splice_year+1:] * ratio``.
   The ratios are written to ``splice_ratios.csv``.
   If no World Bank file is available the series end in 2022 (Maddison only).
4. Aggregates are sums of country levels; growth = ``pct_change * 100`` (percent).

Run ``python -m src.data`` to (re)build ``data/processed/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MADDISON_PATH = RAW_DIR / "owid_gdp.csv"
WORLDBANK_PATH = RAW_DIR / "worldbank_gdp_constant.csv"

START_YEAR = 1870
MADDISON_END = 2022
END_YEAR = 2024
DEFAULT_SPLICE_YEAR = 1960

# Constant sample (decision of 2026-10-01, see CLAUDE.md).
DEVELOPED: list[str] = [
    "USA", "GBR", "FRA", "DEU", "ITA", "ESP", "PRT", "NLD", "BEL", "CHE",
    "AUT", "DNK", "SWE", "NOR", "FIN", "GRC", "CAN", "AUS", "NZL", "JPN",
]
DEVELOPING: list[str] = ["BRA", "CHL", "URY", "VEN", "LKA", "IND", "IDN", "MEX"]
GROUPS: dict[str, list[str]] = {"developed": DEVELOPED, "developing": DEVELOPING}
SAMPLE: list[str] = DEVELOPED + DEVELOPING

# World Bank aggregates used for validation of the sample aggregates (1960+).
WB_AGGREGATES: dict[str, str] = {
    "WLD": "World",
    "HIC": "High income",
    "LMY": "Low & middle income",
}
WB_INDICATOR = "NY.GDP.MKTP.KD"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_maddison(path: Path = MADDISON_PATH) -> pd.DataFrame:
    """Maddison 2023 (OWID mirror) → wide DataFrame: index=year, columns=ISO3, values=GDP level.

    Only rows with a country code are kept (regional aggregates have an empty code).
    The OWID ``World`` row (code ``OWID_WRL``) is kept under its own code.
    """
    df = pd.read_csv(path, usecols=["code", "year", "gdp"])
    df = df.dropna(subset=["code", "gdp"])
    wide = df.pivot(index="year", columns="code", values="gdp").sort_index()
    wide.index = wide.index.astype(int)
    wide.columns.name = None
    return wide


def load_worldbank(path: Path = WORLDBANK_PATH) -> pd.DataFrame | None:
    """World Bank ``NY.GDP.MKTP.KD`` cache (long: code, year, value) → wide levels.

    Returns ``None`` when the cache file does not exist.
    """
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=["value"])
    wide = df.pivot(index="year", columns="code", values="value").sort_index()
    wide.index = wide.index.astype(int)
    wide.columns.name = None
    return wide


def fetch_worldbank(
    codes: list[str],
    path: Path = WORLDBANK_PATH,
    indicator: str = WB_INDICATOR,
    timeout: int = 180,
    retries: int = 4,
) -> pd.DataFrame:
    """Download ``indicator`` for ``codes`` from the World Bank API and cache as long CSV.

    Endpoint: ``https://api.worldbank.org/v2/country/{ISO3}/indicator/{indicator}?format=json``.
    The host ``api.worldbank.org`` must be reachable (it is not from every sandbox) and is often
    slow, hence the long timeout and retries.
    """
    import time

    import requests

    frames = []
    for code in codes:
        url = (
            f"https://api.worldbank.org/v2/country/{code}/indicator/{indicator}"
            f"?format=json&per_page=20000"
        )
        for attempt in range(retries):
            try:
                resp = requests.get(url, timeout=timeout)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))
        payload = resp.json()
        if len(payload) < 2 or payload[1] is None:
            raise RuntimeError(f"World Bank returned no data for {code}: {payload[:1]}")
        rec = pd.DataFrame(payload[1])
        frames.append(
            pd.DataFrame(
                {
                    "code": rec["countryiso3code"].where(rec["countryiso3code"] != "", code),
                    "year": rec["date"].astype(int),
                    "value": pd.to_numeric(rec["value"], errors="coerce"),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True).sort_values(["code", "year"])
    out["indicator"] = indicator
    out["units"] = "constant 2015 US$"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return load_worldbank(path)


# --------------------------------------------------------------------------- #
# Gap filling
# --------------------------------------------------------------------------- #
def interpolate_log_linear(
    levels: pd.DataFrame, start: int = START_YEAR, end: int = MADDISON_END
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill gaps in ``levels[start:end]`` by linear interpolation of log GDP.

    Interpolation is only *between* observed years (no extrapolation): every column
    must be observed at ``start`` and ``end``. Returns ``(filled, flags)`` where
    ``flags`` is a boolean DataFrame marking interpolated country-years.
    """
    sub = levels.reindex(range(start, end + 1))
    missing_edges = [
        c for c in sub.columns if pd.isna(sub.at[start, c]) or pd.isna(sub.at[end, c])
    ]
    if missing_edges:
        raise ValueError(f"No observation at {start} or {end} for: {missing_edges}")
    flags = sub.isna()
    log_filled = np.log(sub).interpolate(method="index", limit_area="inside")
    filled = np.exp(log_filled)
    assert not filled.isna().any().any()
    return filled, flags


def gap_table(flags: pd.DataFrame) -> pd.DataFrame:
    """Appendix table: one row per (country, contiguous gap)."""
    rows = []
    for code in flags.columns:
        years = flags.index[flags[code].values]
        if len(years) == 0:
            continue
        run_start = prev = years[0]
        for y in list(years[1:]) + [None]:
            if y is None or y != prev + 1:
                rows.append({"code": code, "gap_start": int(run_start), "gap_end": int(prev),
                             "n_years": int(prev - run_start + 1)})
                if y is not None:
                    run_start = y
            prev = y if y is not None else prev
    return pd.DataFrame(rows, columns=["code", "gap_start", "gap_end", "n_years"])


# --------------------------------------------------------------------------- #
# Splice Maddison → World Bank (levels only)
# --------------------------------------------------------------------------- #
def splice_levels(
    maddison: pd.DataFrame,
    worldbank: pd.DataFrame,
    splice_year: int = DEFAULT_SPLICE_YEAR,
    end: int = END_YEAR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-country splice by GDP **levels** (never by growth rates).

    ``ratio_c = maddison[s_c, c] / worldbank[s_c, c]``;
    unified series = Maddison up to ``s_c`` inclusive, then ``worldbank * ratio_c`` for
    ``s_c+1 .. end``. ``s_c = splice_year`` unless the World Bank series of country ``c``
    starts later (Sri Lanka: 1961), in which case ``s_c`` is the first year both sources cover.

    Returns ``(unified, ratios)``; ``ratios`` is a one-row-per-country table with the
    ratio, the actual splice year and the levels it was computed from (documented in the paper).
    """
    codes = [c for c in maddison.columns if c in worldbank.columns]
    missing = [c for c in maddison.columns if c not in worldbank.columns]
    if missing:
        raise ValueError(f"World Bank data missing for: {missing}")
    years = range(maddison.index.min(), end + 1)
    unified = pd.DataFrame(index=pd.Index(years, name="year"), columns=codes, dtype=float)
    ratio_rows = []
    for c in codes:
        m = maddison[c]
        w = worldbank[c].reindex(years)
        common = m.index[m.notna() & w.reindex(m.index).notna() & (m.index >= splice_year)]
        if common.empty:
            raise ValueError(f"{c}: no common level at or after splice year {splice_year}")
        s = int(common.min())
        ratio = m.loc[s] / w.loc[s]
        unified.loc[:s, c] = m.loc[:s].values
        tail = (w * ratio).loc[s + 1 : end]
        unified.loc[s + 1 : end, c] = tail.values
        ratio_rows.append(
            {"code": c, "splice_year": s,
             "maddison_level": m.loc[s], "worldbank_level": w.loc[s],
             "ratio": ratio, "wb_first_year": int(w.first_valid_index()),
             "wb_last_year": int(w.last_valid_index())}
        )
    unified = unified.astype(float)
    ratios = pd.DataFrame(ratio_rows)
    return unified, ratios


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def aggregate_levels(levels: pd.DataFrame, groups: dict[str, list[str]] = GROUPS) -> pd.DataFrame:
    """Sum country levels per group; adds ``world`` = sum of all groups. NaN if any member is NaN."""
    out = {}
    for name, codes in groups.items():
        out[name] = levels[codes].sum(axis=1, min_count=len(codes))
    all_codes = [c for codes in groups.values() for c in codes]
    out["world"] = levels[all_codes].sum(axis=1, min_count=len(all_codes))
    return pd.DataFrame(out)[["world", *groups.keys()]]


def growth_rates(levels: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Annual growth in percent: ``pct_change * 100``. First year is NaN."""
    return levels.pct_change() * 100.0


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
@dataclass
class DataBuild:
    levels_countries: pd.DataFrame          # unified per-country levels
    levels_aggregates: pd.DataFrame         # world / developed / developing
    growth: pd.DataFrame                    # percent, same columns
    interpolation_flags: pd.DataFrame       # bool, 1870–2022 × countries
    gaps: pd.DataFrame                      # appendix table
    splice_ratios: pd.DataFrame | None      # None if no World Bank data
    meta: dict = field(default_factory=dict)


def build(
    maddison_path: Path = MADDISON_PATH,
    worldbank_path: Path = WORLDBANK_PATH,
    splice_year: int = DEFAULT_SPLICE_YEAR,
    start: int = START_YEAR,
    end: int = END_YEAR,
    use_worldbank: bool = True,
) -> DataBuild:
    """Full Step-0 data construction (no winsorization, no detrending — those come later)."""
    mpd = load_maddison(maddison_path)
    absent = [c for c in SAMPLE if c not in mpd.columns]
    if absent:
        raise ValueError(f"Sample countries absent from Maddison file: {absent}")
    mpd_sample = mpd[SAMPLE]
    mpd_filled, flags = interpolate_log_linear(mpd_sample, start, MADDISON_END)
    gaps = gap_table(flags)

    wb = load_worldbank(worldbank_path) if use_worldbank else None
    meta = {
        "start": start,
        "maddison_end": MADDISON_END,
        "maddison_source": "Maddison Project Database 2023 (OWID mirror), GDP = gdppc × pop, constant 2011 int$",
        "developed": DEVELOPED,
        "developing": DEVELOPING,
        "interpolation": "linear in log GDP between observed years (no extrapolation)",
        "n_interpolated_country_years": int(flags.values.sum()),
        "growth_units": "percent, pct_change*100 of aggregate levels",
    }
    if wb is not None:
        unified, ratios = splice_levels(mpd_filled, wb, splice_year=splice_year, end=end)
        meta.update(
            {
                "end": end,
                "worldbank_indicator": WB_INDICATOR,
                "worldbank_units": "constant 2015 US$",
                "splice_year": splice_year,
                "splice_method": "levels: ratio = maddison[splice]/worldbank[splice]; WB*ratio after splice",
            }
        )
    else:
        unified, ratios = mpd_filled, None
        meta.update({"end": MADDISON_END, "worldbank": "absent — series end at 2022 (Maddison only)"})

    levels_agg = aggregate_levels(unified)
    growth = growth_rates(levels_agg)
    return DataBuild(unified, levels_agg, growth, flags, gaps, ratios, meta)


def write_processed(b: DataBuild, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    b.levels_countries.rename_axis("year").to_csv(out_dir / "gdp_levels_countries.csv", float_format="%.6f")
    b.levels_aggregates.rename_axis("year").to_csv(out_dir / "gdp_levels_aggregates.csv", float_format="%.6f")
    b.growth.rename_axis("year").to_csv(out_dir / "gdp_growth.csv", float_format="%.6f")
    b.interpolation_flags.astype(int).rename_axis("year").to_csv(out_dir / "interpolation_flags.csv")
    b.gaps.to_csv(out_dir / "interpolation_gaps.csv", index=False)
    if b.splice_ratios is not None:
        b.splice_ratios.to_csv(out_dir / "splice_ratios.csv", index=False, float_format="%.10g")
    (out_dir / "metadata.json").write_text(json.dumps(b.meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_growth(out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Convenience loader for the downstream steps: growth (percent), index=year."""
    return pd.read_csv(out_dir / "gdp_growth.csv", index_col="year")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splice-year", type=int, default=DEFAULT_SPLICE_YEAR)
    p.add_argument("--fetch-wb", action="store_true", help="download World Bank data into data/raw first")
    p.add_argument("--no-wb", action="store_true", help="ignore World Bank data even if cached")
    a = p.parse_args(argv)

    if a.fetch_wb:
        codes = SAMPLE + list(WB_AGGREGATES)
        print(f"Fetching {WB_INDICATOR} for {len(codes)} codes …")
        fetch_worldbank(codes)
        print(f"  → {WORLDBANK_PATH}")

    b = build(splice_year=a.splice_year, use_worldbank=not a.no_wb)
    write_processed(b)
    print(json.dumps(b.meta, indent=2, ensure_ascii=False))
    print("\nInterpolated gaps:\n", b.gaps.to_string(index=False))
    if b.splice_ratios is not None:
        print("\nSplice ratios:\n", b.splice_ratios[["code", "ratio", "wb_first_year", "wb_last_year"]].to_string(index=False))
    print("\nGrowth (percent):\n", b.growth.describe().round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
