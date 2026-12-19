"""Test of published Kondratieff-wave phase calendars on annual growth rates.

Statistic ``d`` (pp): mean over adjacent phase pairs of (mean growth in the A-phase − mean growth in the B-phase).
Null hypotheses:

* ``rotation``  the calendar is shifted circularly by 1 … N−1 years;
* ``ar1``       linear trend + AR(1) fitted to the series, same calendar (B replicates);
* ``flex``      selection-aware: the best calendar within the boundary ranges found in the literature is searched on
                the data *and* on every AR(1) replicate (exact dynamic programming, since ``d`` is additive in phases).

Rewritten 2026-12 after loss of the original module; the recovered manuscript of 2026-10-06 serves as the check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

A, B_ = "A", "B"
CALENDARS = {  # start year of each phase; a phase lasts until the year before the next start
    "KG1": [(1871, A), (1876, B_), (1895, A), (1914, B_), (1947, A), (1974, B_), (1992, A), (2008, B_)],
    "KG2": [(1871, A), (1876, B_), (1895, A), (1930, B_), (1947, A), (1974, B_), (1984, A), (2008, B_)],
    "PL": [(1871, A), (1873, B_), (1897, A), (1921, B_), (1945, A), (1969, B_), (1981, A), (2005, B_), (2017, A)],
}
# Admissible start years after the first phase (Korotayev & Grinin 2017, Tables 2.1–2.2 and their own variants)
FLEX = [(1872, 1876), (1890, 1896), (1914, 1930), (1939, 1950), (1968, 1974), (1984, 1992), (2005, 2008)]
FLEX_FIRST = A
WAR_YEARS = [*range(1914, 1919), *range(1939, 1946)]


def labels(years: np.ndarray, calendar) -> np.ndarray:
    """Phase number (0, 1, …) of every year."""
    starts = np.array([s for s, _ in calendar])
    return np.searchsorted(starts, years, side="right") - 1


def phase_means(X: np.ndarray, lab: np.ndarray, k: int) -> np.ndarray:
    X = np.atleast_2d(X)
    return np.stack([X[:, lab == i].mean(axis=1) for i in range(k)], axis=1)


def d_stat(X: np.ndarray, lab: np.ndarray, calendar) -> np.ndarray:
    m = phase_means(X, lab, len(calendar))
    sign = np.array([1.0 if p == A else -1.0 for _, p in calendar])
    sm = m * sign
    return (sm[:, :-1] + sm[:, 1:]).mean(axis=1)


def pair_diffs(x: np.ndarray, lab: np.ndarray, calendar) -> np.ndarray:
    m = phase_means(x, lab, len(calendar))[0]
    sign = np.array([1.0 if p == A else -1.0 for _, p in calendar])
    return (m * sign)[:-1] + (m * sign)[1:]


def d1_stat(X: np.ndarray, years: np.ndarray, calendar, end: int) -> np.ndarray:
    """Mean growth in the first half of each A-phase minus the mean of the preceding B-phase."""
    X = np.atleast_2d(X)
    out = []
    for i, (s, p) in enumerate(calendar):
        if p != A or i == 0:
            continue
        e = calendar[i + 1][0] if i + 1 < len(calendar) else end + 1
        half = s + (e - s + 1) // 2
        a = (years >= s) & (years < half)
        b = (years >= calendar[i - 1][0]) & (years < s)
        out.append(X[:, a].mean(axis=1) - X[:, b].mean(axis=1))
    return np.mean(out, axis=0)


def simulate_null(x: np.ndarray, B: int, rng: np.random.Generator, burn: int = 200) -> tuple[np.ndarray, float]:
    """Linear trend + AR(1) paths (phi = OLS lag-1 regression on the detrended series)."""
    t = np.arange(len(x), dtype=float)
    tr = np.polyval(np.polyfit(t, x, 1), t)
    e = x - tr
    phi = float(np.dot(e[:-1], e[1:]) / np.dot(e[:-1], e[:-1]))
    sig = float(np.std(e[1:] - phi * e[:-1], ddof=1))
    eps = rng.normal(0, sig, (B, len(x) + burn))
    y = np.zeros_like(eps)
    for i in range(1, eps.shape[1]):
        y[:, i] = phi * y[:, i - 1] + eps[:, i]
    return tr + y[:, burn:], phi


def flex_max(X: np.ndarray, years: np.ndarray, ranges=None, first: str = FLEX_FIRST) -> tuple[np.ndarray, list[int]]:
    """Largest ``d`` over all calendars with boundaries inside ``ranges``; also the best boundaries of row 0."""
    ranges = FLEX if ranges is None else ranges
    X = np.atleast_2d(X)
    C = np.concatenate([np.zeros((len(X), 1)), np.cumsum(X, axis=1)], axis=1)
    pos = [np.searchsorted(years, np.arange(a, b + 1)) for a, b in ranges]
    K = len(ranges) + 1                       # phases; K − 1 adjacent pairs
    sign = [1.0 if (i % 2 == 0) == (first == A) else -1.0 for i in range(K)]
    w = [1.0 if i in (0, K - 1) else 2.0 for i in range(K)]
    V = sign[0] * w[0] * (C[:, pos[0]] - C[:, [0]]) / pos[0]
    back = []
    for i in range(1, K - 1):
        L = pos[i][None, :] - pos[i - 1][:, None]
        assert (L > 0).all()
        gain = sign[i] * w[i] * (C[:, pos[i]][:, None, :] - C[:, pos[i - 1]][:, :, None]) / L[None]
        tot = V[:, :, None] + gain
        back.append(tot[0].argmax(axis=0))
        V = tot.max(axis=1)
    n = X.shape[1]
    V = V + sign[-1] * w[-1] * (C[:, [n]] - C[:, pos[-1]]) / (n - pos[-1])
    j = int(V[0].argmax())
    path = [j]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    best = [int(years[pos[i][k]]) for i, k in enumerate(reversed(path))]
    return V.max(axis=1) / (K - 1), best


def rotation_p(x: np.ndarray, lab: np.ndarray, calendar, sgn: float = 1.0) -> float:
    n = len(x)
    R = np.stack([np.roll(x, s) for s in range(1, n)])
    obs = d_stat(x, lab, calendar)[0]
    return float((1 + np.sum(sgn * d_stat(R, lab, calendar) >= sgn * obs - 1e-12)) / n)  # the actual position counts


def test_series(s: pd.Series, name: str, calendars=None, B: int = 10_000, seed: int = 42, exclude=(), flex: bool = True
                ) -> list[dict]:
    calendars = CALENDARS if calendars is None else calendars
    s = s.dropna()
    s = s[~s.index.isin(exclude)]
    x, years = s.values.astype(float), s.index.values
    rng = np.random.default_rng(seed)
    sims, phi = simulate_null(x, B, rng)
    rows = []
    for cname, cal in calendars.items():
        lab = labels(years, cal)
        d, pd_ = d_stat(x, lab, cal)[0], pair_diffs(x, lab, cal)
        rows.append({"series": name, "calendar": cname, "years": f"{years[0]}–{years[-1]}", "excluded": len(exclude), "phi": phi,
                     "d": d, "pairs_A_gt_B": int((pd_ > 0).sum()), "pairs": len(pd_), "p_rotation": rotation_p(x, lab, cal),
                     "p_ar1": float(np.mean(d_stat(sims, lab, cal) >= d)), "pair_diffs": " ".join(f"{v:.2f}" for v in pd_)})
    if flex and not len(exclude):
        dm, best = flex_max(x, years)
        dn, _ = flex_max(sims, years)
        rows.append({"series": name, "calendar": "flex", "years": f"{years[0]}–{years[-1]}", "excluded": 0, "phi": phi,
                     "d": dm[0], "p_ar1": float(np.mean(dn >= dm[0])), "null_median": float(np.median(dn)), "best": str(best)})
    return rows


def forecast_power(g: pd.Series, fit=(1961, 2024), base=(2010, 2019), target=(2030, 2039), deltas=(0.4, 0.8, 1.2, 1.8),
                   B: int = 100_000, seed: int = 42, exclude=()) -> dict:
    """Critical value and power of 'mean(2030s) − mean(2010s)'.

    AR(1) noise is estimated around a linear trend on ``fit``; the null is "no change of the mean" — the past trend is
    *not* extrapolated (extrapolating the decline would lower the critical value and make the test easier to pass).
    """
    y = g.loc[fit[0]: fit[1]]
    fitted = y[~y.index.isin(exclude)]
    b = np.polyfit(fitted.index.values.astype(float), fitted.values, 1)
    e = y - np.polyval(b, y.index.values.astype(float))
    e[e.index.isin(exclude)] = np.nan
    pair = pd.concat([e.shift(1), e], axis=1).dropna().values
    phi = float(np.dot(pair[:, 0], pair[:, 1]) / np.dot(pair[:, 0], pair[:, 0]))
    sig = float(np.std(pair[:, 1] - phi * pair[:, 0], ddof=1))
    yrs = np.arange(base[0], target[1] + 1)
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, sig, (B, len(yrs) + 100))
    z = np.zeros_like(eps)
    for i in range(1, eps.shape[1]):
        z[:, i] = phi * z[:, i - 1] + eps[:, i]
    z = z[:, 100:]
    dd = z[:, yrs >= target[0]].mean(axis=1) - z[:, (yrs >= base[0]) & (yrs <= base[1])].mean(axis=1)
    crit = float(np.quantile(dd, 0.95))
    return {"phi": phi, "trend": b[0], "critical_5pct": crit, "null_mean": float(dd.mean()),
            **{f"power_{k}": float(np.mean(dd + k > crit)) for k in deltas}}
