"""Invention activity and the published long-wave phases: US utility patents, 1791–2020.

Follows Section 9a (hypothesis H6) of the author's plan of 2026-10-06, written before this series was analysed and not
registered: growth = 100·Δln(patents); calendars KG (Kondratieff's own dating before 1871, then Korotayev & Grinin 2017,
variant 2) and PL (Pantin–Lapkin evolutionary cycles, Lapkin 2017); statistics d and d1 of ``phase_test``; nulls rotation,
linear trend + AR(1), and the selection-aware search.

H6-M  (Mensch 1979): inventive activity accelerates in downswings  → d < 0.
H6-PL (Pantin & Lapkin): a technological upheaval opens the upswing → d > 0, d1 > 0.
A prediction is *supported* only if its sign holds under both calendars and the flex p < 0.05; *contradicted* if the opposite
sign holds with flex p < 0.05; otherwise *not determined*.

The plan did not give search ranges for the two boundaries before 1871; Kondratieff's own ranges are used
(1810–1817 and 1844–1851). Windows 1840+ and 1871+ were added after the plan and are reported as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data
from src import phase_test as pt

PATH = data.RAW_DIR / "paper2" / "owid_annual-patents-invention-united-states-1790.csv"
A, B_ = "A", "B"
CAL = {
    "KG": [(1790, A), (1814, B_), (1848, A), (1876, B_), (1895, A), (1930, B_), (1947, A), (1974, B_), (1984, A), (2008, B_)],
    "PL": [(1789, A), (1813, B_), (1849, A), (1873, B_), (1897, A), (1921, B_), (1945, A), (1969, B_), (1981, A), (2005, B_),
           (2017, A)],
}
EARLY = [(1810, 1817), (1844, 1851)]


def growth() -> pd.Series:
    df = pd.read_csv(PATH).set_index("Year").iloc[:, -1].astype(float)
    return (100 * np.log(df).diff()).dropna()


def growth_per_capita() -> pd.Series:
    """Patents per head (the measure of Korotayev, Zinkina and Bogevolnov 2011 is patents per million); added after the plan."""
    from src.population import load as load_wb_pop

    d = pd.read_excel(data.RAW_DIR / "mpd2020.xlsx", sheet_name="Full data", usecols=["countrycode", "year", "pop"])
    p = d[d["countrycode"] == "USA"].set_index("year")["pop"].loc[1839:2018].reindex(range(1839, 2019))
    p = np.log(p).interpolate()
    wb = np.log(load_wb_pop()["USA"])
    p = pd.concat([p, wb.loc[2019:2020] - wb.loc[2018] + p.loc[2018]])
    return (growth() - 100 * p.diff()).dropna()


def clip(cal, start):
    """Calendar restricted to years ≥ start."""
    i = max(k for k, (s, _) in enumerate(cal) if s <= start)
    return [(start, cal[i][1])] + list(cal[i + 1:])


def run(B: int = 10_000, seed: int = 42) -> pd.DataFrame:
    g, gpc = growth(), growth_per_capita()
    rows = []
    for series, start in (("patents", 1791), ("patents", 1840), ("patents", 1871), ("per capita", 1840), ("per capita", 1871)):
        s = (g if series == "patents" else gpc).loc[start:]
        x, y = s.values, s.index.values
        sims, phi = pt.simulate_null(x, B, np.random.default_rng(seed))
        for name, cal0 in CAL.items():
            cal = clip(cal0, start)
            lab = pt.labels(y, cal)
            d = pt.d_stat(x, lab, cal)[0]
            dn = pt.d_stat(sims, lab, cal)
            d1, d1n = pt.d1_stat(x, y, cal, y[-1])[0], pt.d1_stat(sims, y, cal, y[-1])
            pdif = pt.pair_diffs(x, lab, cal)
            rows.append({"series": series, "window": f"{start}–{y[-1]}", "calendar": name, "phi": phi, "sd": x.std(ddof=1), "d": d,
                         "pairs_A_gt_B": int((pdif > 0).sum()), "pairs": len(pdif),
                         "p_rot_pos": pt.rotation_p(x, lab, cal), "p_rot_neg": pt.rotation_p(x, lab, cal, -1),
                         "p_ar1_pos": np.mean(dn >= d), "p_ar1_neg": np.mean(dn <= d), "d1": d1,
                         "p_d1_pos": np.mean(d1n >= d1), "d_detectable_80": 2.49 * dn.std(),
                         "phase_means": " ".join(f"{p}{s0}:{m:.2f}" for (s0, p), m in zip(cal, pt.phase_means(x, lab, len(cal))[0]))})
        first = clip(CAL["KG"], start)[0][1]
        ranges = [r for r in EARLY + pt.FLEX if r[0] > start]
        for sgn, lbl in ((1, "pos"), (-1, "neg")):
            m, best = pt.flex_max(sgn * x, y, ranges, first)
            n, _ = pt.flex_max(sgn * sims, y, ranges, first)
            rows.append({"series": series, "window": f"{start}–{y[-1]}", "calendar": f"flex_{lbl}", "phi": phi, "d": sgn * m[0],
                         "p_flex": np.mean(n >= m[0]), "null_median": sgn * np.median(n), "best": str(best)})
    return pd.DataFrame(rows)


def main() -> None:
    df = run()
    df.to_csv(data.PROCESSED_DIR / "patents_phase_test.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
