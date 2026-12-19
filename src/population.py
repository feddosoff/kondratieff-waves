"""World Bank population (SP.POP.TOTL) for the 28 sample countries, China and the WLD/HIC/LMY aggregates.

``python -m src.population`` downloads the series from the World Bank API into
``data/raw/worldbank_population.csv`` (long: code, year, value, indicator, units).
"""
from __future__ import annotations

import pandas as pd

from src import data

POP_PATH = data.RAW_DIR / "worldbank_population.csv"
INDICATOR = "SP.POP.TOTL"


def fetch(rounds: int = 400, timeout: int = 20) -> None:
    """One request per code, cached after each success (the API often answers 502 or hangs); re-run to resume."""
    import time

    import requests

    codes = data.SAMPLE + ["CHN"] + list(data.WB_AGGREGATES)
    cols = ["code", "year", "value", "indicator", "units"]
    have = pd.read_csv(POP_PATH) if POP_PATH.exists() else pd.DataFrame(columns=cols)
    for _ in range(rounds):
        todo = [c for c in codes if c not in set(have["code"])]
        if not todo:
            break
        for code in todo:
            url = (f"https://api.worldbank.org/v2/country/{code}/indicator/{INDICATOR}"
                   "?format=json&per_page=100&date=1960:2025")
            try:
                resp = requests.get(url, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()[1]
            except (requests.RequestException, ValueError, IndexError):
                time.sleep(2)
                continue
            new = pd.DataFrame([{"code": r["countryiso3code"] or code, "year": int(r["date"]), "value": r["value"],
                                 "indicator": INDICATOR, "units": "persons"} for r in payload])
            have = pd.concat([have, new], ignore_index=True).sort_values(["code", "year"])
            have.to_csv(POP_PATH, index=False)
            print(code, len(new), flush=True)
    missing = [c for c in codes if c not in set(have["code"])]
    if missing:
        raise RuntimeError(f"World Bank API: no answer for {missing}; run again")


def load() -> pd.DataFrame:
    return data.load_worldbank(POP_PATH)


if __name__ == "__main__":
    fetch()
    print(load().loc[[1960, 2018, 2024]].T)
